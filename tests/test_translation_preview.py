import asyncio

from voxbridge.streaming.translation_preview import PreviewGpuGate, TailTranslations


def test_gpu_gate_ignores_short_bursts_and_uses_hysteresis():
    gate = PreviewGpuGate(70)
    for sample in [20, 20, 20, 100]:
        gate.observe(sample)
    assert not gate.paused
    for _ in range(12):
        gate.observe(80)
    assert gate.paused
    for _ in range(12):
        gate.observe(62)
    assert gate.paused
    for _ in range(12):
        gate.observe(55)
    assert not gate.paused


def test_missing_or_ambiguous_gpu_reading_does_not_freeze_previews(tmp_path):
    gate = PreviewGpuGate(70)
    for card in range(3):
        if card:
            path = tmp_path / f"card{card}" / "device"
            path.mkdir(parents=True)
            (path / "gpu_busy_percent").write_text("invalid")
        gate.paused = True
        asyncio.run(gate.monitor(tmp_path))
        assert not gate.paused


def test_gpu_pressure_only_replays_latest_preview(monkeypatch):
    async def run():
        published = []
        sampled = asyncio.Event()

        async def monitor(gate):
            sampled.set()
            await asyncio.Event().wait()

        async def translate(item):
            return item.text

        async def publish(item, result):
            published.append(result)

        monkeypatch.setattr(PreviewGpuGate, "monitor", monitor)
        planner = TailTranslations(interval=0, delta=1, gpu_target=70, busy=lambda: False,
                                   translate=translate, publish=publish)
        planner.gpu_gate.paused = True
        planner.offer("s1", "old", "English", "English", "Chinese", "en2zh", 1)
        await asyncio.wait_for(sampled.wait(), 1)
        planner.offer("s1", "latest", "English", "English", "Chinese", "en2zh", 2)
        assert not published
        planner.gpu_gate.paused = False
        await asyncio.wait_for(planner.task, 1)
        assert published == ["latest"]
        await planner.close()
        assert planner.monitor_task.done()

    asyncio.run(run())


def test_fixed_intervals_keep_first_preview_immediate_without_gpu_monitor():
    async def run():
        published = []

        async def translate(item):
            return item.text

        async def publish(item, result):
            published.append(result)

        planner = TailTranslations(interval=1.2, delta=12, gpu_target=0, busy=lambda: False,
                                   translate=translate, publish=publish)
        planner.offer("s1", "first", "English", "English", "Chinese", "en2zh", 1)
        await asyncio.wait_for(planner.task, .5)
        assert planner.gpu_gate is None and planner.monitor_task is None
        planner.offer("s1", "first update", "English", "English", "Chinese", "en2zh", 2)
        await asyncio.sleep(.05)
        assert published == ["first"]
        planner.offer("s2", "second", "English", "English", "Chinese", "en2zh", 3)
        await asyncio.wait_for(planner.task, .5)
        assert published == ["first", "second"]
        await planner.close()

    asyncio.run(run())


def test_coalesce_stale_previews_and_prioritize_committed_work():
    async def run():
        entered = asyncio.Event()
        release = asyncio.Event()
        calls, sent = [], []
        busy = True

        async def translate(item):
            calls.append(item.text)
            entered.set()
            await release.wait()
            return item.text.upper()

        async def publish(item, result):
            sent.append((item.version, result))

        planner = TailTranslations(interval=0, delta=2, busy=lambda: busy,
                                   translate=translate, publish=publish)

        def offer(text):
            return planner.offer("s1", text, "English", "English", "Chinese", "en2zh", 1)

        offer("waiting")
        await asyncio.sleep(.04)
        assert not calls
        busy = False
        offer("old")
        await asyncio.wait_for(entered.wait(), 1)
        offer("superseded")
        latest = offer("new")
        release.set()
        await asyncio.wait_for(planner.task, 1)
        assert calls == ["old", "new"]
        assert sent == [(latest, "NEW")]
        assert planner.exact("s1", "new", "en2zh") == "NEW"
        assert not planner.exact("s1", "newer", "en2zh")
        assert not planner.exact("s2", "new", "en2zh")
        assert not planner.exact("s1", "new", "zh2en")
        assert offer("new") == latest
        offer("new plus continuation")
        await asyncio.wait_for(planner.task, 1)
        assert planner.exact("s1", "new", "en2zh") == "NEW"
        assert not planner.exact("s1", "old", "en2zh")
        planner.clear()
        assert not planner.exact("s1", "new", "en2zh")
        await planner.close()

    asyncio.run(run())
