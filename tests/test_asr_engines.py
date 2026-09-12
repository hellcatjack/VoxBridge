from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest


def test_default_qwen_does_not_load_xl():
    from voxbridge.asr import ASREngineRegistry

    def forbidden():
        raise AssertionError("Qwen must not load XL")

    model = object()
    registry = ASREngineRegistry(model, zipformer_factory=forbidden)
    assert registry.get().asr is model
    assert registry.get().id == "qwen3-asr"
    assert registry.describe()[1]["load_state"] == "unloaded"


@pytest.mark.parametrize("engine,language", [("invalid", "Chinese"), ("zipformer-xl", "English")])
def test_invalid_selection_never_loads_model(engine, language):
    from voxbridge.asr import ASREngineRegistry

    def forbidden():
        raise AssertionError("invalid selection must not load XL")

    with pytest.raises(ValueError):
        ASREngineRegistry(object(), zipformer_factory=forbidden).get(engine, language)


def test_concurrent_first_use_shares_one_model_and_failure_can_retry():
    from voxbridge.asr import ASREngineRegistry

    entered, release = Event(), Event()
    calls = []
    model = object()

    def factory():
        calls.append(1)
        entered.set()
        assert release.wait(5)
        return model

    registry = ASREngineRegistry(object(), zipformer_factory=factory)
    with ThreadPoolExecutor(max_workers=4) as pool:
        first = pool.submit(registry.get, "zipformer-xl", "Chinese")
        assert entered.wait(5)
        others = [pool.submit(registry.get, "zipformer-xl", "Chinese") for _ in range(3)]
        assert registry.describe()[1]["load_state"] == "loading"
        release.set()
        results = [future.result(5) for future in [first, *others]]
    assert calls == [1]
    assert all(binding is results[0] for binding in results)
    assert results[0].asr is model
    assert results[0].infer_lock is not registry.get().infer_lock
    assert not results[0].supports_final_redecode
    assert not results[0].supports_overlap
    assert not results[0].supports_context


def test_load_failure_leaves_qwen_usable_and_explicit_retry_succeeds():
    from voxbridge.asr import ASREngineRegistry

    calls = []

    def factory():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("broken model")
        return object()

    registry = ASREngineRegistry(object(), zipformer_factory=factory)
    with pytest.raises(RuntimeError, match="broken model"):
        registry.get("zipformer-xl", "Chinese")
    assert registry.get().id == "qwen3-asr"
    assert registry.describe()[1]["load_state"] == "error"
    assert registry.get("zipformer-xl", "Chinese").id == "zipformer-xl"
    assert len(calls) == 2


def test_unconfigured_xl_reports_unavailable_without_loading():
    from voxbridge.asr import ASREngineRegistry

    registry = ASREngineRegistry(object())
    assert not registry.describe()[1]["available"]
    with pytest.raises(ValueError, match="model"):
        registry.get("zipformer-xl", "Chinese")
