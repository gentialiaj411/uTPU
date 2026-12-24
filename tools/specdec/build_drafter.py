"""Build the PC side's two files: the 5-gram guess table of the study, and the vocabulary for the chat program.

    python tools/specdec/build_drafter.py        # writes build/engine/stories_8192.ngram and stories_8192.vocab

Same stories, counts and acceptance rates as the "5-gram, 20 MB" row of docs/SPECDEC_STUDY.md. The table keeps only what can
change an answer, and tests/test_host.py checks it against NgramTable and Calibrated in drafters.py.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.specdec.drafters import Calibrated, NgramTable, Text  # noqa: E402

BITS, CLASS_BITS, MAX_CLASSES = NgramTable.BITS, 4, 16


def table_bytes(calibrated: Calibrated, vocab: int, min_chance: dict[int, float]) -> bytes:
    """The file read by engine/src/drafter.cpp. min_chance: tokens per pass -> the limit to stop guessing at."""
    table: NgramTable = calibrated.drafter
    if len(calibrated.rate) > MAX_CLASSES or vocab > 1 << BITS:
        raise ValueError("too many chance classes or tokens for the file format")
    levels, below = [], None
    for n in range(1, table.order):
        key, token, count, total = table.levels[n]
        # The study's confidence is only ever used through its acceptance rate, so the rate's index is all that is needed.
        chance = np.searchsorted(calibrated.edges, count / (total + 1), side="right")
        answer = token << CLASS_BITS | chance
        keep = np.ones(key.size, dtype=bool)
        if n > 1:
            # What a lookup gives if this entry is missing: the answer for one token less of context.
            shorter = below[1][np.searchsorted(below[0], key & ((1 << BITS * (n - 1)) - 1))]
            used = total >= table.minimum
            keep = used & (answer != shorter)
            answer = np.where(used, answer, shorter)
        below = key, answer
        newest, older = key[keep] & ((1 << BITS) - 1), key[keep] >> BITS
        order = np.lexsort((older, newest))
        index = np.searchsorted(newest[order], np.arange(vocab + 1)).astype("<u4")
        levels.append((index, (older << BITS + CLASS_BITS | answer[keep])[order].astype("<u8")))

    counts = [entries.size for _, entries in levels] + [0] * (4 - len(levels))
    chances = np.zeros(MAX_CLASSES)
    chances[:len(calibrated.rate)] = calibrated.rate
    limits = [min_chance.get(n, 0.0) for n in range(MAX_CLASSES)]
    body = struct.pack("<6I32d", vocab, table.order, *counts, *chances, *limits)
    for index, entries in levels:
        body += index.tobytes() + bytes(-index.nbytes % 8) + entries.tobytes()
    words = np.frombuffer(body, dtype="<u8")
    running = np.cumsum(words)                          # wraps at 2^64, like the C++ side
    return b"UTPUNGR1" + struct.pack("<2Q", int(running[-1]), int(running.sum())) + body


def vocabulary_bytes(text: Text) -> bytes:
    """The file read by engine/src/vocabulary.cpp: every full-vocabulary piece, then what each reduced token prints."""
    tokenizer, reduced = text.tokenizer, text.idmap["original_to_compact"]
    kept = text.idmap["kept_original_ids"]
    parts = [b"UTPUVOC1", struct.pack("<2I", len(tokenizer.vocab), len(kept))]
    for score, piece, small in zip(tokenizer.scores, tokenizer.vocab, reduced):
        parts += [struct.pack("<fiH", score, small, len(piece)), piece]
    for token in range(len(kept)):
        piece = text.token_bytes(token)
        parts += [struct.pack("<H", len(piece)), piece]
    return b"".join(parts)


def identity_map(size: int) -> dict:
    """For a model that keeps its whole vocabulary."""
    return {"original_to_compact": list(range(size)), "kept_original_ids": list(range(size))}


def study_table() -> Calibrated:
    """The study's table: all stories except those that share an opening with one of its 400 prompts."""
    from tools.specdec import study
    text = study.load_text()
    saved = json.loads((study.RESULTS / "specdec_sequences.json").read_text(encoding="utf-8"))
    n = saved["prompt_tokens"]
    held = {tuple(row["tokens"][:n]) for part in ("development", "test") for row in saved[part]}
    stories = [t for name in ("TinyStories-train.slice.txt", "TinyStories-valid.txt")
               for t in map(text.encode_story, study.stories(study.DATA / name)) if tuple(t[:n]) not in held]
    development = [row["tokens"] for row in saved["development"]]
    return Calibrated(NgramTable(stories, 5, name="5-gram, 20 MB of stories"), development, [n] * len(development))


def study_limits(scenario: str = "board flash") -> dict[int, float]:
    """The study's limits for the board's 128-token context."""
    from tools.specdec import study
    rows = json.loads((study.RESULTS / "specdec_study.json").read_text(encoding="utf-8"))["scenarios"][scenario]["drafters"]["ngram_20mb"]
    return {int(tokens): row["threshold"] for tokens, row in rows.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", type=Path, default=ROOT / "build/engine")
    args = parser.parse_args()
    from tools.specdec import study
    began = time.time()
    args.folder.mkdir(parents=True, exist_ok=True)
    text = study.load_text()
    vocab = len(text.idmap["kept_original_ids"])
    calibrated = study_table()
    for name, data in ((f"stories_{vocab}.vocab", vocabulary_bytes(text)),
                       (f"stories_{vocab}.ngram", table_bytes(calibrated, vocab, study_limits()))):
        (args.folder / name).write_bytes(data)
        print(f"{args.folder / name}: {len(data):,} bytes")
    table = calibrated.drafter
    print(f"{table.entries:,} entries from {table.tokens:,} tokens, {time.time() - began:.0f} s")


if __name__ == "__main__":
    main()
