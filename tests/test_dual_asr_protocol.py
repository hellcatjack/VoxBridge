from types import SimpleNamespace
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from voxbridge.asr import ASREngineRegistry
from voxbridge.cli import demo_streaming_ws as demo
from test_demo_streaming_ws_protocol import _args, _FakeASR, _receive_until_type


class IncrementalASR:
    """No Qwen tokenizer, offline transcription, or audio accumulation fields."""
    def __init__(self):
        self.states = []
        self.init_calls = []

    def init_streaming_state(self, **kwargs):
        assert not kwargs.get("context"), "XL received Qwen context"
        self.init_calls.append(kwargs)
        state = SimpleNamespace(text="", language="Chinese", force_language="Chinese",
                                finished=False, received_samples=0)
        self.states.append(state)
        return state

    def streaming_transcribe(self, wav, state):
        assert not state.finished
        state.received_samples += wav.size
        state.text = "这是原生流式识别的测试内容感谢大家"

    def finish_streaming_transcribe(self, state):
        if not state.finished:
            state.finished = True
            if state.received_samples:
                state.text = "这是原生流式识别的测试内容感谢大家聆听"


def make_client(monkeypatch, *, xl=None, factory=None, **overrides):
    monkeypatch.setattr(demo, "_should_skip_stream_decode", lambda **kwargs: False)
    args = _args()
    args.final_redecode_on_stop = True
    args.segment_final_redecode = True
    args.segment_overlap_sec = 0.4
    args.early_translation_stable_sec = 0.0
    args.early_translation_stable_hits = 2
    for name, value in overrides.items():
        setattr(args, name, value)
    qwen = _FakeASR()
    xl = xl or IncrementalASR()
    registry = ASREngineRegistry(qwen, zipformer_factory=factory or (lambda: xl))
    return TestClient(demo._create_app(args, qwen, asr_registry=registry)), qwen, xl


def start(ws, engine="zipformer-xl", **extra):
    ws.send_json({"type": "start", "asr_engine": engine,
                  "translation_direction": "zh2en", "language": "Chinese", **extra})
    return _receive_until_type(ws, "started")


def test_selected_xl_outputs_native_text_and_drains_tail_without_qwen_redecode(monkeypatch):
    client, qwen, xl = make_client(monkeypatch)
    with client.websocket_connect("/ws") as ws:
        ready = ws.receive_json()
        assert [row["id"] for row in ready["asr_engines"]] == ["qwen3-asr", "zipformer-xl"]
        started = start(ws, asr_context_terms=["尼希米记"])
        assert started["asr_engine"] == "zipformer-xl"
        assert not started["asr_context_active"]
        ws.send_bytes(np.full(9600, 3000, dtype="<i2").tobytes())
        partial = _receive_until_type(ws, "partial")
        assert "原生流式" in partial["text"]
        ws.send_json({"type": "finish", "mode": "stop"})
        final = _receive_until_type(ws, "final")
        assert "聆听" in final["text"]
        assert final["asr_engine"] == "zipformer-xl"
    assert not qwen.transcribe_calls
    assert any(s.received_samples == 9600 for s in xl.states)


@pytest.mark.parametrize("payload", [
    {"asr_engine": "wrong"},
    {"asr_engine": "zipformer-xl", "translation_direction": "en2zh", "language": "Chinese"},
])
def test_invalid_engine_or_direction_leaves_default_qwen_usable(monkeypatch, payload):
    client, _, xl = make_client(monkeypatch)
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        ws.send_json({"type": "start", **payload})
        error = _receive_until_type(ws, "error")
        assert error["message"]
        assert not xl.states
        assert start(ws, "qwen3-asr")["asr_engine"] == "qwen3-asr"


def test_capture_engine_is_private_and_cannot_switch_while_active(monkeypatch):
    client, _, _ = make_client(monkeypatch)
    with client.websocket_connect("/ws") as one, client.websocket_connect("/ws") as two:
        one.receive_json()
        two.receive_json()
        start(one, "qwen3-asr")
        start(two)
        one.send_json({"type": "start", "asr_engine": "zipformer-xl"})
        assert "stop" in _receive_until_type(one, "error")["message"].lower()
        raw = np.full(4800, 3000, dtype="<i2").tobytes()
        one.send_bytes(raw)
        two.send_bytes(raw)
        assert "partial" in _receive_until_type(one, "partial")["text"]
        assert "原生流式" in _receive_until_type(two, "partial")["text"]


def test_stop_then_restart_can_switch_both_ways_without_service_reload(monkeypatch):
    client, _, _ = make_client(monkeypatch)
    for engine in ("qwen3-asr", "zipformer-xl", "qwen3-asr"):
        with client.websocket_connect("/ws") as ws:
            ws.receive_json()
            assert start(ws, engine)["asr_engine"] == engine
            ws.send_bytes(np.full(1600, 3000, dtype="<i2").tobytes())
            _receive_until_type(ws, "partial")
            ws.send_json({"type": "finish", "mode": "stop"})
            assert _receive_until_type(ws, "final")["asr_engine"] == engine


@pytest.mark.parametrize("error_type", [RuntimeError, TypeError])
def test_xl_load_failure_is_reported_and_qwen_remains_available(monkeypatch, error_type):
    def broken():
        raise error_type("XL test load failed")

    client, _, _ = make_client(monkeypatch, factory=broken)
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        ws.send_json({"type": "start", "asr_engine": "zipformer-xl"})
        assert "XL test load failed" in _receive_until_type(ws, "error")["message"]
        assert start(ws, "qwen3-asr")["asr_engine"] == "qwen3-asr"


def test_long_unpunctuated_chinese_commits_before_vad_or_hard_cut(monkeypatch):
    class GrowingASR(IncrementalASR):
        def streaming_transcribe(self, wav, state):
            state.received_samples += wav.size
            text = "我们今天一起思想圣经中的教导并且学习在日常生活当中彼此关心互相帮助感谢上帝赐给我们平安让我们在每一天的生活中靠着主的恩典继续前进也将这份盼望分享给身边的人"
            state.text = text[:min(len(text), state.received_samples // 160)]

    client, _, _ = make_client(monkeypatch, xl=GrowingASR())
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        start(ws)
        committed = ""
        for _ in range(8):
            ws.send_bytes(np.full(1600, 3000, dtype="<i2").tobytes())
            partial = _receive_until_type(ws, "partial")
            committed = partial.get("committed_text", "")
            if committed:
                break
        assert "我们今天一起思想" in committed


def test_xl_direction_cannot_change_during_capture(monkeypatch):
    client, _, _ = make_client(monkeypatch)
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        start(ws)
        ws.send_json({"type": "set_translation_direction", "translation_direction": "en2zh"})
        assert "stop" in _receive_until_type(ws, "error")["message"].lower()


def test_xl_vad_rotates_without_replaying_audio_and_resumes(monkeypatch):
    client, qwen, xl = make_client(
        monkeypatch, vad_silence_sec=0.7, vad_force_cut_sec=0.8,
        vad_min_slice_sec=0.5, vad_min_active_sec=0.2,
    )
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        start(ws)
        raw = np.full(6400, 20000, dtype="<i2").tobytes()
        ws.send_bytes(raw)
        _receive_until_type(ws, "partial")
        time.sleep(0.55)
        ws.send_json({"type": "audio_silence", "duration_ms": 900, "capture_sample_index": 20800})
        deadline = time.monotonic() + 2
        while len(xl.states) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(xl.states) == 2
        assert xl.states[0].finished
        assert xl.states[0].received_samples == 6400
        assert xl.states[1].received_samples == 0
        ws.send_bytes(raw)
        _receive_until_type(ws, "partial")
        ws.send_json({"type": "finish", "mode": "stop"})
        final = _receive_until_type(ws, "final")
        assert "聆听" in final["text"]
    assert not qwen.transcribe_calls
