"""Connection-local, replaceable translations for the uncommitted ASR tail."""

import asyncio
from collections import deque
from dataclasses import dataclass
import logging
from pathlib import Path
import time
from typing import Awaitable, Callable, Optional


class PreviewGpuGate:
    """Shed speculative work only. Never block the audio or committed MT queues."""

    def __init__(self, target: int):
        self.target = target
        self.samples = deque(maxlen=12)
        self.paused = False

    def observe(self, busy: int) -> None:
        self.samples.append(busy)
        if len(self.samples) < 4:
            return
        mean = sum(self.samples) / len(self.samples)
        # Leave headroom for already running inference. Resume at a lower
        # threshold so bursts around the target do not toggle on every poll.
        margin = min(5, self.target / 4)
        paused = mean >= self.target - margin * (2 if self.paused else 1)
        if paused != self.paused:
            self.paused = paused
            logging.getLogger(__name__).info(
                "Translation previews %s: GPU mean=%.1f%% target=%d%%",
                "paused" if paused else "resumed", mean, self.target,
            )

    async def monitor(self, root: Path = Path("/sys/class/drm")) -> None:
        try:
            # On multi-GPU hosts do not guess which card is doing inference.
            sensor, = set(p.resolve() for p in root.glob("card[0-9]*/device/gpu_busy_percent"))
            while True:
                value = int(await asyncio.to_thread(sensor.read_text))
                if not 0 <= value <= 100:
                    raise ValueError("invalid GPU reading")
                self.observe(value)
                await asyncio.sleep(.25)
        except (OSError, ValueError):
            logging.getLogger(__name__).warning("GPU load unavailable; using fixed preview interval")
        finally:
            self.paused = False


@dataclass(frozen=True)
class Preview:
    sentence_id: str
    text: str
    language: str
    source: str
    target: str
    direction: str
    seq: int
    version: int


class TailTranslations:
    """One running request, one replaceable candidate, no history or TTS."""

    def __init__(self, *, interval: float, delta: int, busy: Callable[[], bool],
                 translate: Callable[[Preview], Awaitable[str]],
                 publish: Callable[[Preview, str], Awaitable[None]], gpu_target: int = 0):
        self.interval = max(0.0, interval)
        self.delta = max(1, delta)
        self.busy = busy
        self.translate = translate
        self.publish = publish
        self.version = 0
        self.task: Optional[asyncio.Task] = None
        self.gpu_gate = PreviewGpuGate(gpu_target) if gpu_target else None
        self.monitor_task: Optional[asyncio.Task] = None
        # The newest draft may already include the start of the next sentence.
        self.results = deque(maxlen=3)
        self.clear()

    def clear(self):
        self.latest: Optional[Preview] = None
        self.results.clear()
        self.last_start = 0.0
        self.last_size = 0

    def offer(self, sentence_id, text, language, source, target, direction, seq):
        if self.latest and (self.latest.sentence_id, self.latest.direction) != (sentence_id, direction):
            self.clear()
        if self.latest and self.latest.text == text:
            return self.latest.version
        self.version += 1
        self.latest = Preview(sentence_id, text, language, source, target, direction, seq, self.version)
        if self.gpu_gate and self.monitor_task is None:
            self.monitor_task = asyncio.create_task(self.gpu_gate.monitor())
        if self.task is None or self.task.done():
            self.task = asyncio.create_task(self._run())
        return self.version

    def exact(self, sentence_id, text, direction):
        for item, result in reversed(self.results):
            if (item.sentence_id, item.text, item.direction) == (sentence_id, text, direction):
                return result
        return ""

    async def _run(self):
        try:
            while self.latest:
                item = self.latest
                if self.gpu_gate and self.gpu_gate.paused:
                    await asyncio.sleep(.25)
                    continue
                small_change = self.last_size and abs(len(item.text) - self.last_size) < self.delta
                spacing = self.interval * (2 if small_change else 1)
                delay = self.last_start + spacing - time.monotonic()
                if delay > 0 or self.busy():
                    await asyncio.sleep(max(0.03, min(delay, 0.1)))
                    continue
                self.last_start = time.monotonic()
                self.last_size = len(item.text)
                result = await self.translate(item)
                # Even a change away and back to the same words is a new revision.
                if self.latest is not item:
                    continue
                if result:
                    self.results.append((item, result))
                    await self.publish(item, result)
                if self.latest is item:
                    return
        except Exception as exc:
            logging.getLogger(__name__).warning("Translation preview failed: %s", type(exc).__name__)

    async def close(self):
        self.clear()
        tasks = [task for task in (self.task, self.monitor_task) if task is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
