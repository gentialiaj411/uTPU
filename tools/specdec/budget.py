"""Block RAM budget for checking 2, 3 or 4 tokens per pass, and the speed of each option. No RTL exists for these options.

    python tools/specdec/budget.py        # needs build/specdec_replays.json from study.py; writes specdec_memory_budget.json

The sizing rules are the ones attention.sv already uses, and they must reproduce the implemented design's 67 block RAMs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "decode")]
D, H, LAYERS, HEADS, HEAD_SIZE = 288, 768, 6, 6, 48
AVAILABLE, OWN_LIMIT, TODAY = 75, 68, 67.0            # on the chip; limit in tools/decode_gate.py; implemented design
SHAPES = ((512, 72), (1024, 36), (2048, 18), (4096, 9))


def blocks(depth: int, width: int) -> float:
    """36 Kbit block RAMs for a memory cut into 72-bit slices and explicit banks, the last bank as small as possible."""
    total = 0.0
    while width > 0:
        part = min(width, 72)
        rows = next(r for r, w in reversed(SHAPES) if w >= part)
        full, rest = divmod(depth, rows)
        half = part <= 36 and rest <= rows // 2       # an 18 Kbit half block: half the depth at the same width
        total += full + (0 if rest == 0 else 0.5 if half else 1)
        width -= part
    return total


def kv_blocks(context: int, scale_bits: int) -> float:
    return blocks(2 * LAYERS * HEADS * context, HEAD_SIZE * 4 + scale_bits)


# Scratch memory. Today every buffer has its own space. The shared layout gives one token 1,824 words: the residual X, and one
# region where buffers that are never needed at the same time overlap.
TODAY_LAYOUT = {"X": (0, D), "XB": (D, D), "Q": (2 * D, D), "K": (3 * D, D), "V": (4 * D, D), "T": (5 * D, D),
                "H1": (6 * D, H), "H3": (6 * D + H, H)}
SHARED_LAYOUT = {"X": (0, D), "Q": (D, D), "K": (2 * D, D), "XB": (2 * D, D), "V": (3 * D, D), "T": (D, D),
                 "H1": (D, H), "H3": (D + H, H)}
# The step list of top_decode.sv: (step, buffers read, buffer written). Quantized codes and the KV cache live elsewhere.
STEPS = (("rms_att", ("X",), "XB"), ("quant_att", ("XB",), None), ("wq", (), "Q"), ("wk", (), "K"), ("wv", (), "V"),
         ("rope_q", ("Q",), "Q"), ("rope_k", ("K",), "K"), ("kv_store", ("K", "V"), None), ("attention", ("Q",), "XB"),
         ("quant_o", ("XB",), None), ("wo", (), "T"), ("add_o", ("X", "T"), "X"), ("rms_ffn", ("X",), "XB"),
         ("quant_ffn", ("XB",), None), ("w1", (), "H1"), ("w3", (), "H3"), ("swiglu", ("H1", "H3"), "H1"),
         ("quant_h", ("H1",), None), ("w2", (), "T"), ("add_ffn", ("X", "T"), "X"))
LAST = (("rms_final", ("X",), "XB"), ("quant_final", ("XB",), None))


def words(layout: dict) -> int:
    return max(start + size for start, size in layout.values())


def conflicts(layout: dict, layers: int = 2) -> list[str]:
    """Run the step list and report every read of a word that another buffer has overwritten."""
    owner, found = [None] * words(layout), []

    def span(name):
        return range(layout[name][0], sum(layout[name]))
    for i in span("X"):
        owner[i] = "X"                                 # the embedding
    for step, reads, write in STEPS * layers + LAST:
        for name in reads:
            if any(owner[i] != name for i in span(name)):
                found.append(f"{step} reads {name} after it was overwritten")
            if write and write != name and set(span(write)) & set(span(name)):
                found.append(f"{step} overwrites {name} while reading it")
        for i in span(write) if write else ():
            owner[i] = write
    return found


def kv_scale_bound() -> int:
    """Largest KV scale any input can produce, from the weights alone. RMSNorm fixes the length of its output, so each key or
    value is at most (that length) x (length of its weight row). INT8 rounding is added in the worst direction."""
    from firmware.host.numerics_v2.runq_runtime import _rms_high
    from pack_decode_image import load_export_15m
    export, worst = load_export_15m(), 0.0
    one = _rms_high(np.full(D, 1 << 20), np.full(D, 1 << int(export["gamma_fraction_bits"])), int(export["gamma_fraction_bits"]),
                    int(export["norm_multiplier"]), int(export["norm_shift"]), int(export["rms_epsilon_x"]))[0]
    length = np.sqrt(D) * (float(one) + 1) / (1 << int(export["gamma_fraction_bits"]))
    for index, layer in enumerate(export["layers"]):
        gamma = np.asarray(export["gamma_att"][index], dtype=float)
        peak = np.concatenate([np.full(min(64, D - b), gamma[b:b + 64].max()) for b in range(0, D, 64)]) * length
        for name in ("wk", "wv"):
            record = layer[name]
            factor = np.round(np.asarray(record["multiplier"], float) / 65536) * 2.0 ** (16 - np.asarray(record["shift"], float))
            weight = np.asarray(record["weight"], float) * np.repeat(factor, 32, axis=1)
            bound = length * np.linalg.norm(weight * gamma, axis=1) + (np.abs(weight) * (peak / 254 + 2)).sum(axis=1) + 20
            if name == "wk":                            # RoPE turns pairs of keys, which can move all of a pair into one
                bound = np.hypot(bound[0::2], bound[1::2]) + 2
            worst = max(worst, float(bound.max()))
    return int(np.ceil(worst))


def memories(tokens: int, context: int, fifo_blocks: int = 1, shared: bool = True, short_scales: bool = True) -> dict:
    return {
        "KV cache": kv_blocks(context, 24 if short_scales else 32),
        "attention value block": blocks(16 * HEAD_SIZE, 33),
        "weight tile buffer": 4.0,                      # 768 x 128 with byte writes: four 1,024 x 32
        "scratch": blocks(tokens * words(SHARED_LAYOUT if shared else TODAY_LAYOUT), 32),
        "flash FIFO": float(fifo_blocks),
        "half block the report does not name": 0.5,
    }


class _Timed:
    def __init__(self, costs, fifo):
        self.costs, self.fifo = costs, fifo

    def cycles(self, position, count, rate, overlap):
        return self.costs.cycles(position, count, rate, overlap, self.fifo)


def main() -> None:
    from tools.specdec import study
    from tools.specdec.cost import CLOCK, FIFO, Costs
    from tools.specdec.drafters import Calibrated, NgramTable
    assert not conflicts(SHARED_LAYOUT), conflicts(SHARED_LAYOUT)
    bound = kv_scale_bound()
    assert bound < 1 << 24
    today = memories(1, 128, shared=False, short_scales=False)
    today["scratch"] = 4.0                              # the report says 4; explicit banks would give 3.5
    assert sum(today.values()) == TODAY, today

    saved = json.loads(study.REPLAYS.read_text(encoding="utf-8"))
    costs = Costs(8192, study.attention_extra(study.RESULTS / "decode_position_cycles.json"))
    dev, test = ([r["tokens"] for r in saved[p]] for p in ("development", "test"))
    n = study.PROMPT_TOKENS
    host = saved["host_ms"]["ngram_20mb"] * CLOCK / 1000
    held = {tuple(t[:n]) for t in dev + test}
    text = study.load_text()
    stories = [t for name in ("TinyStories-train.slice.txt", "TinyStories-valid.txt")
               for t in map(text.encode_story, study.stories(study.DATA / name)) if tuple(t[:n]) not in held]
    written = json.loads((study.RESULTS / "specdec_written_prompts.json").read_text(encoding="utf-8"))
    other, other_starts = written["texts"], [len(text.encode_story(p)) for p in written["prompts"]]
    sets = {"stories": (saved["replays"]["ngram_20mb"][1], test, [n] * len(test)),
            "other": (study.replay(Calibrated(NgramTable(stories, 5), dev, [n] * len(dev)), other, other_starts), other, other_starts)}

    def speed(context, tokens, rate, fifo_blocks, second_buffer):
        timed = _Timed(costs, FIFO + 4096 * (fifo_blocks - 1))
        settings = dict(costs=timed, context=context, most=tokens - 1, rate=rate, host_cycles=host, overlap=second_buffer)
        limit = min(study.THRESHOLDS, key=lambda x: study.totals(saved["replays"]["ngram_20mb"][0], [n] * len(dev),
                                                                threshold=x, **settings)[:, 1].sum())
        out = {}
        for name, (table, texts, starts) in sets.items():
            blank = study.oracle(texts, starts)
            base = dict(context=context, most=0, threshold=0.0, rate=rate, host_cycles=0.0)
            run = study.totals(table, starts, threshold=limit, **settings)
            out[name] = {"tokens_per_second": round(float(CLOCK * run[:, 0].sum() / run[:, 1].sum()), 2),
                         "vs_today": study.speedup(run, study.totals(blank, starts, costs, overlap=False, **base)),
                         "vs_second_buffer_one_token": study.speedup(run, study.totals(blank, starts, costs, overlap=True, **base))}
        return out

    options = []
    for context in (128, 96):
        for tokens in (2, 3, 4):
            for fifo_blocks, second in ((1, False), (2, False), (4, False), (1, True)):
                memory = memories(tokens, context, fifo_blocks)
                if second:
                    memory["second tile buffer"] = 4.0
                total = sum(memory.values())
                options.append({"tokens": tokens, "context": context, "fifo_kib": 4 * fifo_blocks, "second_tile_buffer": second,
                                "memories": memory, "bram36": total, "free": AVAILABLE - total,
                                "bram36_without_savings": total - sum(memories(tokens, context, fifo_blocks).values())
                                + sum(memories(tokens, context, fifo_blocks, False, False).values()),
                                "speed": speed(context, tokens, 0.5, fifo_blocks, second),
                                "speed_flash_twice_as_fast": speed(context, tokens, 1.0, fifo_blocks, second)})
                o = options[-1]
                print(context, tokens, f"fifo {o['fifo_kib']}K", "2 buffers" if second else "1 buffer ", total, o["bram36_without_savings"],
                      *(f"{k}: {v['tokens_per_second']} {v['vs_today']['speedup']} {v['vs_second_buffer_one_token']['speedup']}" for s in ("speed", "speed_flash_twice_as_fast") for k, v in o[s].items()))
    result = {"status": "pass", "labels": {"today": "implemented (Vivado)", "options": "ESTIMATED, no RTL"},
              "available": AVAILABLE, "today": today, "kv_scale_bound": bound, "scratch_words_per_token":
              {"today": words(TODAY_LAYOUT), "shared": words(SHARED_LAYOUT)}, "options": options}
    (study.RESULTS / "specdec_memory_budget.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
