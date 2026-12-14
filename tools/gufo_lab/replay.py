"""In-process VoxBridge replay. Run from the isolated Gufo benchmark directory."""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from queue import Queue

import numpy as np
import psutil
from fastapi.testclient import TestClient

from adapter import GufoASR, Worker

clock = time.monotonic
GPU = Path("/sys/class/drm/card1/device")
CASES = ["en-news", "en-talk", "zh-sermon"]


def monitor(done, path):
    proc = psutil.Process()
    with path.open("w", buffering=1) as out:
        while not done.is_set():
            pss = 0
            for child in [proc, *proc.children(recursive=True)]:
                try:
                    pss += child.memory_full_info().pss
                except psutil.NoSuchProcess:
                    pass
            print(clock(), int((GPU / "mem_info_gtt_used").read_text()),
                  int((GPU / "gpu_busy_percent").read_text()), pss,
                  psutil.virtual_memory().available, file=out)
            done.wait(0.2)


class Probe:
    def __init__(self, engine):
        self.engine = engine
        self.calls = []
        self._last_check = None
        self._last_step = None

    def __getattr__(self, key):
        return getattr(self.engine, key)

    def _call(self, method, *args, **kw):
        start = clock()
        result = getattr(self.engine, method)(*args, **kw)
        end = clock()
        if method == "transcribe":
            state = result[0]
            size = len(kw["audio"][0][0])
        else:
            state = kw.get("state", args[-1] if args else None)
            size = len(state.audio_accum)
        self.calls.append(dict(at=end, duration=end-start, method=method,
                               samples=size, text=state.text))
        if method == "transcribe" and hasattr(state, "decision"):
            self.calls[-1].update(decision=state.decision, raw_review=state.raw_review)
        if hasattr(state, "unaligned"):
            step = state.sid, state.chunk_id
            if step != self._last_step and state.unaligned != state.text:
                self.calls[-1].update(unaligned=state.unaligned, adjustment=(
                    "case" if state.unaligned.casefold() == state.text.casefold() else "term"
                ))
            self._last_step = step
        check = getattr(state, "term_check", None)
        if check and check is not self._last_check:
            self.calls[-1]["term_check"] = self._last_check = check
        return result

    def streaming_transcribe(self, *args, **kw):
        return self._call("streaming_transcribe", *args, **kw)

    def finish_streaming_transcribe(self, *args, **kw):
        return self._call("finish_streaming_transcribe", *args, **kw)

    def transcribe(self, **kw):
        return self._call("transcribe", **kw)


def replay(client, name, probe, seconds=None):
    audio = np.fromfile(name + ".pcm", np.float32)
    if seconds:
        audio = audio[:round(seconds * 16000)]
    pcm = np.rint(audio * 32768).clip(-32768, 32767).astype("<i2").tobytes()
    en = name.startswith("en")
    events, pending = [], Queue()
    probe.calls.clear()
    with client.websocket_connect("/ws") as sock:
        def read():
            try:
                while True:
                    row = sock.receive_json()
                    events.append((clock(), row))
                    pending.put(row)
                    if row["type"] in ("error", "final"):
                        return
            except Exception as error:
                pending.put({"type": "error", "message": str(error)})

        def wait(kind):
            deadline = clock() + 45
            while True:
                row = pending.get(timeout=max(0.001, deadline-clock()))
                if row["type"] == "error":
                    raise RuntimeError(row)
                if row["type"] == kind:
                    return row

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        wait("ready")
        sock.send_json(dict(type="start", asr_engine="qwen3-asr", tts_enabled=False,
                            translation_direction="en2zh" if en else "zh2en",
                            language="English" if en else "Chinese"))
        started = wait("started")
        if started.get("asr_engine") != "qwen3-asr":
            raise RuntimeError(started)
        late = 0
        t0 = clock()
        for offset in range(0, len(pcm), 3200):
            end = min(offset + 3200, len(pcm))
            due = t0 + end / 32000
            time.sleep(max(0, due-clock()))
            sock.send_bytes(pcm[offset:end])
            late = max(late, clock()-due)
        stop = clock()
        sock.send_json({"type": "finish", "mode": "stop"})
        wait("final")
        reader.join(timeout=1)
    return dict(name=name, t0=t0, stop=stop-t0, late=late,
                events=[dict(at=t-t0, data=d) for t, d in events],
                calls=[dict(c, at=c["at"]-t0) for c in probe.calls])


def main():
    arm, folder, weights = sys.argv[1:]
    out = Path(folder).resolve()
    if arm not in ("gufo", "prefix", "guarded", "vllm", "mock"):
        raise ValueError(arm)
    manifest = out / "cases.json"
    cases = json.loads(manifest.read_text()) if manifest.exists() else CASES
    if not cases or any(not name.startswith(("en-", "zh-")) or not Path(name+".pcm").is_file()
                        for name in cases):
        raise ValueError("invalid or missing PCM fixture")
    if (out/f"{arm}.mem").exists():
        raise FileExistsError("use a fresh output directory")
    done = threading.Event()
    sampler = threading.Thread(target=monitor, args=(done, out/f"{arm}.mem"), daemon=True)
    sampler.start()
    worker = None
    try:
        from voxbridge.cli import demo_streaming_ws as ws
        sys.argv = [sys.argv[0], *json.loads((out/"args.json").read_text())]
        args = ws.parse_args()
        args.auth_enabled = args.enable_tts = False
        args.disable_debug_file = args.subtitle_trace_log = True
        args.subtitle_trace_log_partial_every = 1
        args.subtitle_trace_log_file = str(out/f"{arm}.trace")
        args.tts_hls_root_dir = str(out/f"{arm}.hls")
        if args.asr_model_path != "Qwen/Qwen3-ASR-0.6B" or args.backend != "vllm":
            raise ValueError("expected Qwen3-ASR-0.6B and vLLM-compatible settings")
        if arm == "vllm":
            from qwen_asr import Qwen3ASRModel
            asr = Qwen3ASRModel.LLM(model=weights, **ws._vllm_model_kwargs(args))
        else:
            from qwen_asr.inference.qwen3_asr import Qwen3ASRProcessor
            processor = Qwen3ASRProcessor.from_pretrained(weights, fix_mistral_regex=True)
            if arm == "mock":
                class MockWorker:
                    def infer(self, *args):
                        return "English", "Probe received."
                asr = GufoASR(MockWorker(), processor)
            else:
                worker = Worker("lab/build/gufo-draft", weights)
                print("HIP:", worker.device)
                if arm == "guarded":
                    from guarded import GuardedASR, configure
                    configure(args)
                    asr = GuardedASR(worker, processor, overlap_sec=args.segment_overlap_sec,
                                     hard_cut_sec=args.segment_hard_cut_sec)
                else:
                    asr = GufoASR(worker, processor, prefix=arm=="prefix")
                asr.sampling_params.max_tokens = args.max_new_tokens
        translator = None
        if arm == "mock":
            args.enable_translation = False
        else:
            translator = ws.OpenAIAPITranslator(
                base_url="http://127.0.0.1:8001", model=args.translation_api_model,
                source_language=args.translation_source_language,
                target_language=args.translation_target_language,
                max_new_tokens=args.translation_max_new_tokens,
                timeout_sec=args.translation_api_timeout_sec, api_key="")
        probe = Probe(asr)
        with TestClient(ws._create_app(args, probe, translator=translator)) as client:
            warm = replay(client, "en-warm", probe, seconds=2 if arm=="mock" else None)
            (out/f"{arm}-warm.json").write_text(json.dumps(warm, ensure_ascii=False))
            if not warm["calls"] or not any(c["text"] for c in warm["calls"]):
                raise RuntimeError("warmup did not receive any text")
            print("Warm:", warm["calls"][-1]["text"][:100])
            if arm == "mock":
                return
            for rnd, playlist in enumerate((cases, cases[::-1]), 1):
                for name in playlist:
                    print("Replay", rnd, name, flush=True)
                    result = replay(client, name, probe)
                    path = out/f"{arm}-{rnd}-{name}.json"
                    path.write_text(json.dumps(result, ensure_ascii=False))
                    print(path.name, "events", len(result["events"]), "calls",
                          len(result["calls"]), "max late", round(result["late"], 4))
    finally:
        if worker:
            worker.close()
        done.set()
        sampler.join(timeout=2)


if __name__ == "__main__":
    main()
