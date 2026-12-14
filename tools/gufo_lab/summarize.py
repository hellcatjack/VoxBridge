"""Compare matched backend captures without embedding any language rules."""
import json
import sys
from pathlib import Path

import numpy as np


def analyze(capture):
    events = capture["events"]
    source, translations, visible = {}, {}, {}
    first, updates = None, 0
    for event in events:
        msg, at = event["data"], event["at"]
        kind = msg["type"]
        if kind == "partial" and msg.get("text") and first is None:
            first = at
        if kind in ("sentence_committed", "sentence_updated"):
            source[msg["sentence_id"]] = msg["revision"]
            updates += int(kind == "sentence_updated")
        if kind == "sentence_translation" and msg["translation"]:
            sid = msg["sentence_id"]
            translations.setdefault((sid, msg["revision"]), at)
            if source.get(sid) == msg["revision"] and visible.get(sid, (None,))[0] != msg["translation"]:
                visible[sid] = (msg["translation"], at)
    final_mt = [translations[sid, rev] for sid, rev in source.items()
                if (sid, rev) in translations]
    if events[-1]["data"]["type"] != "final" or first is None or not source:
        raise ValueError("incomplete replay")
    return {
        "first": first, "first_mt": min(translations.values(), default=None),
        "first_unit_last_change": visible.get(next(iter(source)), (None, None))[1],
        "first_final_revision_mt": min(final_mt, default=None),
        "last_final_revision_mt": max(final_mt, default=None),
        "units": len(source), "revisions": updates,
        "missing_mt": len(source) - len(final_mt),
        "late_mt": sum(at > capture["stop"] for at in final_mt),
        "stop_to_final": events[-1]["at"] - capture["stop"],
    }


def report(folder, arm):
    captures = sorted(folder.glob(f"{arm}-[12]-*.json"))
    if not captures:
        return
    timings, memory = [], np.loadtxt(folder / f"{arm}.mem", ndmin=2)
    live = np.zeros(len(memory), dtype=bool)
    for path in captures:
        capture = json.loads(path.read_text())
        print(path.stem, json.dumps(analyze(capture)))
        # Skip audio-buffer-only calls. The threshold is not a token counter.
        timings.extend(1000 * c["duration"] for c in capture["calls"]
                       if c["method"] == "streaming_transcribe" and c["duration"] > .005)
        elapsed = memory[:, 0] - capture["t0"]
        live |= (elapsed >= 0) & (elapsed <= capture["events"][-1]["at"])
    print(arm, "stream ms p50/p95/max", np.percentile(timings, [50, 95, 100]).round(2))
    print(arm, "GTT GiB baseline/startup+replay/replay; replay PSS GiB",
          np.round(np.array([memory[0, 1], memory[:, 1].max(), memory[live, 1].max(),
                             memory[live, 3].max()]) / 2**30, 3))


if __name__ == "__main__":
    for engine in ("vllm", "gufo", "prefix", "guarded"):
        report(Path(sys.argv[1]), engine)
