"""Share model instances, never a session's decoder state."""

from __future__ import annotations

import asyncio
from concurrent.futures import Future
from dataclasses import dataclass, field
import importlib.util
import logging
from pathlib import Path
import threading
import time
from typing import Any, Callable

logger = logging.getLogger(__name__)
XL_FILES = ("encoder.int8.onnx", "decoder.onnx", "joiner.int8.onnx", "tokens.txt")


@dataclass(frozen=True)
class EngineBinding:
    id: str
    asr: Any
    streaming: bool
    supports_context: bool
    supports_final_redecode: bool
    supports_overlap: bool
    tokenizer: Any = None
    infer_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class ASREngineRegistry:
    def __init__(self, qwen_asr: Any, *, qwen_backend: str = "vllm",
                 zipformer_model_dir: str = "", zipformer_num_threads: int = 2,
                 zipformer_factory: Callable[[], Any] | None = None):
        self._qwen = EngineBinding(
            "qwen3-asr", qwen_asr, qwen_backend == "vllm", True, True, True,
            getattr(getattr(qwen_asr, "processor", None), "tokenizer", None),
        )
        self._model_dir = str(zipformer_model_dir or "")
        self._threads = int(zipformer_num_threads)
        self._factory = zipformer_factory
        self._lock = threading.Lock()
        self._attempt: Future | None = None
        self._xl: EngineBinding | None = None
        self._error = ""
        self._load_seconds = 0.0

    def _availability_error(self) -> str:
        if self._factory is not None:
            return ""
        if not self._model_dir:
            return "Zipformer XL model directory is not configured"
        missing = [name for name in XL_FILES if not (Path(self._model_dir) / name).is_file()]
        if missing:
            return "Zipformer XL model files missing: " + ", ".join(missing)
        if importlib.util.find_spec("sherpa_onnx") is None:
            return "Zipformer XL requires the optional sherpa-onnx dependency"
        return ""

    def describe(self) -> list[dict]:
        with self._lock:
            loaded, loading = self._xl is not None, self._attempt is not None
            error, seconds = self._error, self._load_seconds
        unavailable = "" if loaded else self._availability_error()
        return [
            {"id": "qwen3-asr", "name": "Qwen3-ASR", "languages": ["Chinese", "English"],
             "available": True, "load_state": "ready", "supports_context": True},
            {"id": "zipformer-xl", "name": "Zipformer XL (Chinese / CPU)",
             "languages": ["Chinese"], "available": not bool(unavailable),
             "load_state": ("ready" if loaded else "loading" if loading else
                            "error" if error else "unavailable" if unavailable else "unloaded"),
             "supports_context": False, "error": error or unavailable,
             "load_seconds": round(seconds, 3)},
        ]

    def get(self, engine_id: str = "qwen3-asr", language: str | None = None) -> EngineBinding:
        if engine_id == "qwen3-asr":
            return self._qwen
        if engine_id != "zipformer-xl":
            raise ValueError(f"Unknown ASR engine: {engine_id}")
        if language not in (None, "", "Chinese", "中文", "zh", "zh-CN"):
            raise ValueError("Zipformer XL supports Chinese only; select Qwen3-ASR for English")
        with self._lock:
            if self._xl is not None:
                return self._xl
            leader = self._attempt is None
            if leader:
                self._attempt = Future()
                self._error = ""
            attempt = self._attempt
        if not leader:
            return attempt.result()
        started = time.monotonic()
        try:
            unavailable = self._availability_error()
            if unavailable:
                raise ValueError(unavailable)
            if self._factory is not None:
                model = self._factory()
            else:
                from .zipformer import ZipformerASR
                model = ZipformerASR(self._model_dir, self._threads)
            binding = EngineBinding("zipformer-xl", model, True, False, False, False)
            with self._lock:
                self._xl = binding
                self._load_seconds = time.monotonic() - started
            attempt.set_result(binding)
            logger.info("ASR engine loaded id=zipformer-xl elapsed_sec=%.3f", self._load_seconds)
            return binding
        except Exception as exc:
            with self._lock:
                self._error = str(exc)
            attempt.set_exception(exc)
            logger.warning("ASR engine load failed id=zipformer-xl error=%s", exc)
            raise
        finally:
            with self._lock:
                self._attempt = None
