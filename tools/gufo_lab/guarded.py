"""Benchmark aliases for the deployed Gufo adapter."""
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from voxbridge.asr.gufo_guarded import (
    GuardedASR, align_case, near_term, reconcile, repeated_terms, verified_change,
)


def configure(args):
    args.stable_clause_target_latin_words = 10
    args.stable_clause_target_cjk_chars = 14
