# Gufo HIP replay lab

This directory builds the Gufo HIP worker and provides an offline test harness.
The deployed adapter lives in voxbridge/asr/gufo.py and gufo_guarded.py.
Only the ASR object is replaced. VoxBridge owns VAD, silence skipping, tail
flush, segment re-decode, sentence revisions, reading paragraphs and translation.
The FastAPI TestClient uses /ws in process; the worker uses a private socket pair.
The replay harness does not modify the production UI, auth, TTS or services.

## Local 8024 deployment

See the [service profile](../../docs/DEPLOYMENT.md#gufo-hip-profile) and
[recorded comparison](../../docs/releases/2026-12-14-gufo-reading.md).
This is a VoxBridge-specific build based on [Gufo](https://github.com/gufo-org/gufo/tree/4c07096a292d2ae55860fab8996bac94c3f8f513),
not a wrapper around the stock CLI. Do not install the CLI as `gufo-draft`.

After building, install the matching lab/build/gufo-draft executable from the
fixture directory as ~/.local/libexec/gufo-draft (mode 0755). Keep the ROCm
SDK referenced by the binary's RUNPATH available. The runtime only accepts
the locally cached Qwen/Qwen3-ASR-0.6B and one microphone connection. It uses
the normal Qwen WebSocket protocol, with no client-side engine toggle.

The local `voxbridge-8024.service` explicitly selects `--backend gufo` with
`--stable-clause-target-latin-words 10 --stable-clause-target-cjk-chars 14`.
The defaults for other installations remain unchanged. Use the existing
systemctl --user start/stop voxbridge-8024.service commands. Do not launch a
second ASR alongside it. To roll back, stop the service, verify the child has
exited, restore the previous ExecStart arguments (including the vLLM memory
limits), run systemctl --user daemon-reload and start the same unit. Confirm
the listener on 8024 and exactly one GPU ASR process.

## Local prerequisites

Run from the Qwen3-ASR workspace with its .venv. The lab depends on the local
benchmarks/gufo-20261214 fixture, not stock Gufo: revision
4c07096a292d2ae55860fab8996bac94c3f8f513 with asr06.patch, prebuilt Rust
library, local CMakeLists.txt/build.sh and the gfx1151 ROCm SDK. The 0.6B
checkpoint is BF16. The build overlays the modified source under lab/overlay
without installing it. Rebuild worker and adapter together (binary protocol).
The fixture, SDK, prebuilt libraries, weights, recordings and raw replay
outputs are external. The checked-in build helper is **not** a bootstrap
script for a fresh clone. CPU-only adapter tests do not need this fixture.

    .venv/bin/python VoxBridge/tools/gufo_lab/test_adapter.py
    bash VoxBridge/tools/gufo_lab/build.sh

Do not run two GPU ASR engines together. Reserve an idle GPU first. This tool
does not manage systemd services. A single existing local OpenAI-compatible
translation service is required for measured runs. From the fixture directory,
use a private fresh output folder containing args.json (JSON array of VoxBridge
ASR and translation flags, no credentials, TTS disabled, port 8024). In this
file use `--backend vllm` for **all** arms: the harness expects a common
baseline and selects the implementation from `$arm`. Do not copy the
production unit's command line or credentials. Use
prepare.py to generate the local 16 kHz float32 PCM fixtures and validate model
shapes. For one already isolated arm:

    export PYTHONPATH="$PWD/../../VoxBridge" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    arm=guarded
    # Set out to the private run directory and weights to the local snapshot directory.
    ../../.venv/bin/python ../../VoxBridge/tools/gufo_lab/replay.py "$arm" "$out" "$weights"

- mock: protocol smoke test only, not an ASR result.
- vllm: unchanged Qwen3-ASR-0.6B LLM with VoxBridge runtime arguments.
- gufo: verify all previous draft tokens against the accumulated segment.
- prefix: after the initial unfixed chunks, keep a token prefix in the GPU
  prompt and verify the rollback suffix, never splitting a UTF-8 character.
  This approximates Qwen streaming, not bitwise equivalence. Segment re-decode
  is always independent. Neither mode uses Gufo's append-only live merger.
- guarded: prefix plus the endpoint and rotation tests below. Only this arm
  uses the earlier clause targets. Compare it as a package, not as a pure GPU
  speedup. No production configuration is imported or edited by this tool.

Both real engines receive 100 ms PCM16 frames at 1x, after an unscored warm-up.
For each arm the three clips are replayed in both orders. Logs contain raw text;
keep them private. Event times are seconds from the start of audio. Memory
columns are monotonic seconds, global GTT bytes, GPU busy %, process tree PSS
bytes, available system RAM bytes. GTT and PSS must not be added together.
Count unique sentence IDs at their last revision, not all emitted revisions.
Use committed_text rather than final.text, which may already be an empty
segment after a VAD cut. These are backend timings, not browser paint times.

    ../../.venv/bin/python ../../VoxBridge/tools/gufo_lab/summarize.py "$out"

The last content change of the first translated unit is measured retrospectively.
An identical translation for a later revision is not a visible change. Late MT
counts final revisions received after the simulated Stop, not missing sentences.

## Longer replay and endpoint checks

Put an optional cases.json array of PCM stems in the output directory, e.g.
["en-long", "zh-long"]. Names must begin with en- or zh-. A new run needs a
fresh arm name in that directory to avoid mixing old traces with new results.
The private long replay used 60.43 s and 63.73 s, with 4 s of extra silence.
The exact file ends include partial next/last words. Check terminal recall with
a separate complete sample, not by scoring those partials as full words.

The guarded arm:

1. Uses VoxBridge's existing punctuation targets (10 Latin words / 14 CJK
   display characters instead of 24 / 32). It does not alter VAD, the five-token
   rollback gate, translation worker count, or the client.
2. Compares up to four recent drafts against the independently decoded endpoint.
   Requires matching audio, language and context and a unique normalized bridge.
   Small early edits before that bridge can be vetoed. The last six comparison
   characters remain revisable. New insertions in the stable prefix or a
   divergent result go back to the existing backend checks. Review audit fields
   are decision and raw_review. Agreement does not prove the ASR was correct.
   A single internal nonnumeric spelling substitution without any other
   lexical change can be projected onto the live punctuation without a splice.
   User-provided terms and independently verified spellings take priority.
   This does not guarantee correct provisional names without prior evidence.
3. Checks exact PCM overlap across adjacent hard-cut states before restoring
   the case of an otherwise matching multiword suffix. It never strips words;
   normal subtitle overlap logic still runs.
4. Without user context, a previous segment can supply up to six repeated
   candidate spans. A near match in new speech can trigger one extra independent
   decode using a single hint. Only the same-length spelling at an identical
   local lexical context can be applied. No alternate transcript is appended.
   This is a heuristic, not a dictionary or a general named-entity resolver.
   The term_check audit field contains the proposal and alternate hypothesis.
   unaligned holds the raw draft if its spelling/case changed. The current
   probe records each verification once and uses adjustment for the cause.
   In older traces collapse repeated buffer-only events before counting checks.

Run CPU-only regression tests from the workspace root:

    .venv/bin/python -m pytest -q VoxBridge/tools/gufo_lab
