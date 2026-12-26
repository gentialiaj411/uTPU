"""Hashes of the files a saved result was made from. tests/test_joined.py compares them, so a result cannot outlive a change unnoticed."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def made_from(*patterns: str) -> dict[str, str]:
    files = sorted({p for pattern in patterns for p in ROOT.glob(pattern)})
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in files}
