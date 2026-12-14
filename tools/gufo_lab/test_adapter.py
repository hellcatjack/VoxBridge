"""CPU-only unit tests for the transport and state, not for ASR inference."""

import socket
import struct
import unittest

import numpy as np

from adapter import GufoASR, Worker
from summarize import analyze


class Recorder:
    def __init__(self):
        self.calls = []

    def infer(self, sid, samples, lang, ctx, limit, rollback=None):
        self.calls.append((sid, samples.copy(), lang, ctx, limit, rollback))
        return lang, str(len(samples))


class StateTests(unittest.TestCase):
    def setUp(self):
        self.worker = Recorder()
        self.model = GufoASR(self.worker, None, prefix=True)

    def test_partial_tail_consumed_once(self):
        state = self.model.init_streaming_state(language="English")
        x = np.arange(20017, dtype=np.int16)
        for batch in np.array_split(x, 7):
            self.model.streaming_transcribe(batch, state)
        self.assertEqual(state.text, "19200")
        self.model.finish_streaming_transcribe(state)
        self.model.finish_streaming_transcribe(state)
        self.assertEqual(state.text, "20017")
        self.assertEqual(state.chunk_id, 3)
        np.testing.assert_array_equal(self.worker.calls[-1][1], x / 32768)
        self.assertEqual(len(state.buffer), 0)

    def test_new_state_and_independent_redecode(self):
        a = self.model.init_streaming_state(language="Chinese", context="term")
        b = self.model.init_streaming_state(language="English")
        x = np.zeros(9600, np.float32)
        self.model.streaming_transcribe(x, a)
        self.model.sampling_params.max_tokens = 256
        self.model.transcribe(audio=[(x, 16000)], language="Chinese")
        self.model.sampling_params.max_tokens = 32
        self.model.streaming_transcribe(x, b)
        self.assertEqual([c[0] for c in self.worker.calls], [a.sid, 0, b.sid])
        self.assertNotEqual(a.sid, b.sid)
        self.assertEqual(self.worker.calls[0][2:5], ("Chinese", "term", 32))
        self.assertEqual(self.worker.calls[1][4], 256)
        self.assertEqual(self.worker.calls[-1][2:5], ("English", "", 32))
        self.assertEqual(b.text, "9600")

    def test_suffix_budget_starts_after_unfixed_chunks(self):
        state = self.model.init_streaming_state(unfixed_chunk_num=2, unfixed_token_num=7)
        self.model.streaming_transcribe(np.zeros(28800), state)
        self.assertEqual([c[-1] for c in self.worker.calls], [0xffffffff, 0xffffffff, 7])
        self.assertEqual(self.worker.calls[-1][4], 32)

    def test_invalid_audio_not_sent(self):
        state = self.model.init_streaming_state()
        for x in (np.zeros((2, 4800)), [0, float("nan")]):
            with self.assertRaises(ValueError):
                self.model.streaming_transcribe(x, state)
        with self.assertRaises(ValueError):
            self.model.transcribe(audio=[(np.zeros(800), 8000)])
        self.assertEqual(self.worker.calls, [])

    def test_transport_utf8_and_disconnect(self):
        w = Worker.__new__(Worker)
        w.sock, peer = socket.socketpair()
        with w.sock, peer:
            data = "\u4e2d\u6587".encode()
            peer.sendall(struct.pack("<II", 2, len(data)) + b"zh" + data)
            self.assertEqual(w._response(), ("zh", data.decode()))
            peer.sendall(b"\x01")
            peer.shutdown(socket.SHUT_WR)
            with self.assertRaises(EOFError):
                w._response()


class ReplayTests(unittest.TestCase):
    def test_identical_translation_after_revision_is_not_a_visual_change(self):
        def event(t, kind, rev=1, **extra):
            return dict(at=t, data=dict(type=kind, sentence_id="a", revision=rev, **extra))
        result = analyze(dict(stop=5, events=[
            event(1, "partial", text="draft"),
            event(2, "sentence_committed"),
            event(3, "sentence_translation", translation="same"),
            event(4, "sentence_updated", 2),
            event(6, "sentence_translation", 2, translation="same"),
            event(7, "final"),
        ]))
        self.assertEqual(result["first_unit_last_change"], 3)
        self.assertEqual(result["first_final_revision_mt"], 6)
        self.assertEqual(result["units"], 1)
        self.assertEqual(result["late_mt"], 1)


if __name__ == "__main__":
    unittest.main()
