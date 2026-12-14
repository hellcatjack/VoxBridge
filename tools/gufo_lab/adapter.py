"""Keep standalone benchmark scripts pointed at the deployed implementation."""
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from voxbridge.asr.gufo import GufoASR, Worker

__all__ = ["GufoASR", "Worker"]
