"""Qwen3-ASR streaming adapter for the local Gufo HIP worker."""

from __future__ import annotations

import itertools
import logging
import socket
import struct
import subprocess
import threading
from types import SimpleNamespace

import numpy as np

RATE = 16000


def _floats(samples):
    x = np.asarray(samples)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("expected finite mono samples")
    if x.dtype == np.int16:
        return x.astype(np.float32) / 32768
    return np.ascontiguousarray(x, dtype="<f4")


class Worker:
    """One lifetime-bounded HIP subprocess, serialized socket pair, no port."""

    def __init__(self, binary, weights):
        self.lock = threading.Lock()
        self.command = [str(binary), str(weights)]
        self.closed = False
        self._start()

    def _start(self):
        self.sock, child = socket.socketpair()
        try:
            with child:
                self.proc = subprocess.Popen(
                    self.command, stdin=child, stdout=child
                )
            self.sock.settimeout(30)
            status, self.device = self._response()
            if status != "READY" or not self.device.startswith("gfx1151"):
                raise RuntimeError("Gufo GPU startup not verified")
        except BaseException:
            self._stop()
            raise

    def close(self):
        with self.lock:
            self.closed = True
            self._stop()

    def _stop(self):
        self.sock.close()
        if hasattr(self, "proc"):
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=5)

    def _read(self, size):
        data = bytearray()
        while len(data) < size:
            chunk = self.sock.recv(size - len(data))
            if not chunk:
                raise EOFError("Gufo worker disconnected")
            data.extend(chunk)
        return bytes(data)

    def _response(self):
        lang_len, size = struct.unpack("<II", self._read(8))
        if lang_len > 64 or size > 1024 * 1024:
            raise ValueError("invalid Gufo response lengths")
        lang = self._read(lang_len).decode("utf8")
        text = self._read(size).decode("utf8")
        if lang == "ERROR":
            raise RuntimeError(text)
        return lang, text

    def infer(self, sid, audio, language, context, limit, rollback=0xffffffff):
        lang = (language or "").encode("utf8")
        ctx = (context or "").encode("utf8")
        if not 0 < len(audio) <= RATE * 180 or len(lang) > 64 or len(ctx) > 8192:
            raise ValueError("invalid Gufo request lengths")
        header = struct.pack("<6I", sid, len(audio), len(lang), len(ctx), limit, rollback)
        with self.lock:
            if self.closed:
                raise RuntimeError("Gufo worker closed")
            if self.sock.fileno() < 0 or self.proc.poll() is not None:
                # Each request contains the complete segment, so a new worker
                # can reconstruct its draft without replaying the microphone.
                self._stop()
                logging.getLogger(__name__).warning("Restarting Gufo HIP worker")
                self._start()
            try:
                self.sock.sendall(header + lang + ctx)
                self.sock.sendall(memoryview(audio).cast("B"))
                return self._response()
            except BaseException:
                self._stop()
                raise


class GufoASR:
    """Expose revisable hypotheses, including a short tail, to VoxBridge."""

    def __init__(self, worker, processor, *, prefix=False):
        self.prefix = prefix
        self.worker = worker
        self.processor = processor
        self.ids = itertools.count(1)
        self.sampling_params = SimpleNamespace(temperature=0, max_tokens=32)

    def init_streaming_state(self, *, context="", language=None, chunk_size_sec=.6,
                             unfixed_chunk_num=4, unfixed_token_num=5):
        samples = round(chunk_size_sec * RATE)
        if samples < 201:
            raise ValueError("audio chunk too short for Gufo STFT")
        return SimpleNamespace(
            sid=next(self.ids), force_language=language, context=context,
            unfixed_chunk_num=unfixed_chunk_num, unfixed_token_num=unfixed_token_num,
            language=language or "", text="", chunk_id=0, chunk_size_samples=samples,
            buffer=np.empty(0, np.float32), audio_accum=np.empty(0, np.float32),
        )

    def _step(self, state, size):
        audio = np.concatenate((state.audio_accum, state.buffer[:size]))
        if len(audio) > 200:
            # Only the suffix counts against Qwen's per-step generation budget.
            rollback = 0xffffffff
            if self.prefix and state.chunk_id >= state.unfixed_chunk_num:
                rollback = state.unfixed_token_num
            lang, text = self.worker.infer(
                state.sid, audio, state.force_language, state.context,
                self.sampling_params.max_tokens if self.prefix else 512, rollback
            )
            state.language, state.text = lang or state.force_language or "", text
            state.chunk_id += 1
        state.audio_accum = audio
        state.buffer = state.buffer[size:]

    def streaming_transcribe(self, pcm16k, state):
        state.buffer = np.concatenate((state.buffer, _floats(pcm16k)))
        while len(state.buffer) >= state.chunk_size_samples:
            self._step(state, state.chunk_size_samples)
        return state

    def finish_streaming_transcribe(self, state):
        if len(state.buffer):
            self._step(state, len(state.buffer))
        return state

    def transcribe(self, *, audio, context="", language=None):
        results = []
        for samples, sr in audio:
            if sr != RATE:
                raise ValueError("Gufo expects 16 kHz audio")
            pcm = _floats(samples)
            if len(pcm) <= 200:
                results.append(SimpleNamespace(language=language or "", text=""))
                continue
            lang, text = self.worker.infer(
                0, pcm, language, context, self.sampling_params.max_tokens
            )
            results.append(SimpleNamespace(language=lang or language or "", text=text))
        return results
