"""Gufo draft and endpoint protection. VoxBridge owns VAD and subtitles."""
from __future__ import annotations

from collections import deque
from difflib import SequenceMatcher
from hashlib import blake2s
from os.path import commonprefix
import re
from weakref import ref

import numpy as np
import regex

from .gufo import GufoASR, RATE, WORKER_ERRORS, _floats, logger


def load_gufo(args):
    """Start only the locally installed, GPU-backed 0.6B runtime."""
    from pathlib import Path
    from huggingface_hub import snapshot_download
    from qwen_asr.inference.qwen3_asr import Qwen3ASRProcessor
    from .gufo import Worker

    if args.asr_model_path != "Qwen/Qwen3-ASR-0.6B":
        raise ValueError("Gufo HIP requires Qwen/Qwen3-ASR-0.6B")
    if args.max_connections != 1:
        raise ValueError("Gufo requires --max-connections 1 for microphone input")
    binary = Path(args.gufo_worker).expanduser().resolve(strict=True)
    weights = snapshot_download(repo_id=args.asr_model_path, local_files_only=True)
    if not (Path(weights) / "model.safetensors").is_file():
        raise FileNotFoundError("Missing local Qwen3-ASR-0.6B weights")
    processor = Qwen3ASRProcessor.from_pretrained(weights, fix_mistral_regex=True)
    worker = Worker(binary, weights)
    try:
        asr = GuardedASR(worker, processor, overlap_sec=args.segment_overlap_sec,
                         hard_cut_sec=args.segment_hard_cut_sec,
                         recovery_buffer_sec=max(15.0, getattr(args, "backpressure_max_queue_sec", 15.0)))
        asr.sampling_params.max_tokens = args.max_new_tokens
        return asr
    except BaseException:
        worker.close()
        raise


def _index(text):
    # Map comparison positions back to raw source, including punctuation.
    offsets = [i for i, c in enumerate(text) if c.isalnum()]
    return [text[i].casefold() for i in offsets], offsets


def reconcile(history, review, verified=None):
    """Return (hypothesis, decision) without ever deleting text by word list."""
    if len(history) < 3 or not review:
        return review, "insufficient_evidence"
    live = history[-1]
    if live == review:
        return review, "unchanged"
    # A rolling suffix remains revisable even when the decoder repeats itself.
    fixed = len(commonprefix(list(history)))
    a, ia = _index(live)
    b, ib = _index(review)
    if a == b or not a or not b:
        return review, "same_or_empty"
    stable = min(sum(i < fixed for i in ia), len(a) - 6)
    if stable < 8:
        return review, "short_prefix"
    alignment = SequenceMatcher(None, a, b, autojunk=False)
    if alignment.ratio() < .85:
        return review, "divergent"
    # A local spelling repair need not move any previously observed boundary.
    # A second, contextual pass is stronger evidence than a single review.
    if len(a) == len(b):
        changed = [i for i, (old, new) in enumerate(zip(a, b)) if old != new]
        if len(changed) == 1:
            i = changed[0]
            if (0 < i < stable and ia[i+1]-ia[i-1] == 2 and ib[i+1]-ib[i-1] == 2
                    and not live[ia[i]].isdigit() and not review[ib[i]].isdigit()):
                if verified and verified in live and verified not in review:
                    return live, "verified_spelling"
                return (live[:ia[i]] + review[ib[i]] + live[ia[i]+1:],
                        "spelling_only")
    # Find a unique common bridge. Avoid splicing at a repeated passage.
    for left, right, size in reversed(alignment.get_matching_blocks()):
        end = min(stable, left + size)
        if end - left < 8:
            continue
        target = right + end - left
        anchor = a[end-8:end]
        if any(sum(seq[i:i+8] == anchor for i in range(len(seq)-7)) != 1
               for seq in (a, b)):
            continue
        # Never hide a newly recovered word in the old prefix. Keep material
        # replacements eligible for the existing VoxBridge correction checks.
        for op, i, j, k, l in alignment.get_opcodes():
            if i >= end:
                break
            if op == "insert" or (op == "replace" and (l-k > j-i or j-i > 2)):
                return review, "new_evidence"
        if live[:ia[end-1]+1] == review[:ib[target-1]+1]:
            return review, "tail_only"
        merged = live[:ia[end-1]+1] + review[ib[target-1]+1:]
        return merged, "protected_prefix"
    return review, "no_anchor"


def align_case(previous, current):
    """Restore initial case only. VoxBridge still owns overlap consumption."""
    if not previous or not current or not current[0].isupper():
        return current
    end = re.sub(r"[^\w]+$", "", previous)
    for size in range(min(len(end), len(current), 40), 7, -1):
        if size < len(end) and end[-size-1].isalnum():
            continue
        if size < len(current) and current[size].isalnum():
            continue
        suffix = end[-size:]
        if (len(suffix.split()) >= 2 and suffix[1:] == current[1:size]
                and suffix[0].casefold() == current[0].casefold()):
            return suffix[0] + current[1:]
    return current


def repeated_terms(text):
    # Unicode word boundaries avoid mining arbitrary substrings inside words.
    # The previous segment must supply three disjoint, verbatim observations.
    spans = list(regex.finditer(r"\b\w+?\b", text, regex.WORD))
    terms = {}
    for i, match in enumerate(spans):
        for last in spans[i:i+5]:
            term = text[match.start():last.end()]
            if len(term) > 18 or not term.isalpha():
                break
            if len(term) >= 3:
                positions = terms.setdefault(term, [])
                if not positions or positions[-1] <= match.start():
                    positions.append(last.end())
    return tuple(sorted((t for t, p in terms.items() if len(p) >= 3),
                        key=lambda t: (-len(t), t))[:6])


def near_term(text, terms):
    if not terms:
        return None
    boundaries = {m.start() for m in regex.finditer(r"\b", text, regex.WORD)}
    for term in terms:
        n = len(term)
        for i in range(len(text)-n+1):
            if i not in boundaries or i+n not in boundaries:
                continue
            word = text[i:i+n]
            if (word[0] != term[0] or word[-1] != term[-1] or not word.isalpha()
                    or sum(a != b for a, b in zip(word, term)) != 1):
                continue
            left = "".join(c for c in text[:i] if c.isalnum())[-3:]
            right = "".join(c for c in text[i+n:] if c.isalnum())[:2]
            if len(left) == 3 and len(right) == 2:
                return left, word, term, right
    return None


def verified_change(text, proposal, check):
    left, old, new, right = proposal
    evidence = "".join(c for c in check if c.isalnum())
    source = "".join(c for c in text if c.isalnum())
    if (source.count(left+old+right) != 1 or evidence.count(left+new+right) != 1
            or text.count(old) != 1 or left+old+right in evidence):
        return text
    return text.replace(old, new, 1)


class GuardedASR(GufoASR):
    """One live Gufo stream, with bounded evidence tied to exact input audio."""

    def __init__(self, worker, processor, *, overlap_sec, hard_cut_sec, recovery_buffer_sec=15.0):
        super().__init__(worker, processor, prefix=True, recovery_buffer_sec=recovery_buffer_sec)
        self._recent = None
        self._boundary = None
        self.overlap = round(overlap_sec * RATE)
        self.hard_cut = round(hard_cut_sec * RATE)

    def _step(self, state, size):
        previous = state.chunk_id
        if not previous:
            state.anchor = ""
            state.terms = ()
            state.checked = None
            if (self._boundary and self.overlap and len(state.audio_accum) == self.overlap
                    and state.audio_accum.any()):
                sid, language, digest, text = self._boundary
                if (sid + 1 == state.sid and state.force_language == language
                        and blake2s(state.audio_accum).digest() == digest):
                    state.anchor = text[-80:]
                    if not state.context:
                        state.terms = repeated_terms(text)
            self._boundary = None
        super()._step(state, size)
        if state.chunk_id == previous:
            return
        state.unaligned = state.text
        state.text = align_case(state.anchor, state.text)
        state.term_check = None
        if state.terms and state.checked is None:
            proposal = near_term(state.text, state.terms)
            if proposal:
                # Never carry a hint over silence or into the stream prompt.
                # At most one independent verification in a rotated state.
                try:
                    _, check = self.worker.infer(0, state.audio_accum, state.force_language,
                                                 proposal[2], 512)
                except WORKER_ERRORS as exc:
                    logger.warning("Gufo term check skipped sid=%d error=%s",
                                   state.sid, type(exc).__name__)
                    state.terms = ()
                else:
                    state.checked = proposal, check
                    state.term_check = (proposal, check)
        if state.checked:
            state.text = verified_change(state.text, *state.checked)
        if self.overlap and self.hard_cut and len(state.audio_accum) >= self.hard_cut:
            tail = state.audio_accum[-self.overlap:]
            self._boundary = (state.sid, state.force_language, blake2s(tail).digest(),
                              state.text)
        if not hasattr(state, "drafts"):
            state.drafts = deque(maxlen=4)
        state.drafts.append(state.text)
        # The backend passes a copy to transcribe(). Do not retain the audio
        # once VoxBridge releases the state, or align across a rotated segment.
        verified = None
        if state.checked and state.text != align_case(state.anchor, state.unaligned):
            verified = state.checked[0][2]
        self._recent = (ref(state.audio_accum), state.force_language,
                        state.context or "", tuple(state.drafts), verified)

    def transcribe(self, *, audio, context="", language=None):
        seen = self._recent
        results = super().transcribe(audio=audio, context=context, language=language)
        if len(results) == 1 and seen is not None:
            prior, lang, ctx, history, verified = seen
            samples = prior()
            if (samples is not None and lang == language and ctx == (context or "")
                    and np.array_equal(samples, _floats(audio[0][0]))):
                row = results[0]
                row.raw_review = row.text
                supplied = next((term for term in ctx.split()
                                 if term in history[-1] and term not in row.text), None)
                row.text, row.decision = reconcile(history, row.text, supplied or verified)
        return results
