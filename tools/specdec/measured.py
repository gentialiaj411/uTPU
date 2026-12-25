"""Speedup of several tokens per pass, from pass times measured in RTL simulation and the study's guesses.

    python tools/specdec/measured.py      # needs build/specdec_replays.json from study.py and the saved decode2 results

The study predicted pass times with a cycle model (cost.py) before the hardware existed. Here every simulated 15M pass is compared with that model.
Then the study's replay runs again with the measured times. Pass times do not depend on the data, only on position and token count, so a time
measured once holds for every text. A pass that was not simulated gets the model's time plus the nearest measured error for that token count.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "decode")]
CONTEXT, NEW_FIFO = 128, 16384 - 2


class Measured:
    """Same interface as cost.Costs, for the second design at half a byte per cycle."""

    def __init__(self, costs, passes: dict[tuple[int, int], int]):
        self.costs, self.passes = costs, passes
        self.errors = {}
        for (position, count), cycles in sorted(passes.items()):
            self.errors.setdefault(count, []).append((position, cycles - costs.cycles(position, count, 0.5, False, NEW_FIFO)))
        self.used = [0, 0]                       # passes taken from the simulation, passes filled in

    def cycles(self, position, count, rate, overlap):
        if (position, count) in self.passes:
            self.used[0] += 1
            return self.passes[position, count]
        self.used[1] += 1
        near = self.errors.get(count) or self.errors[min(self.errors, key=lambda c: abs(c - count))]
        return self.costs.cycles(position, count, 0.5, False, NEW_FIFO) + min(near, key=lambda e: abs(e[0] - position))[1]


def measured_passes(results: Path) -> dict[tuple[int, int], int]:
    """Every simulated pass of the 15M model with 8,192 tokens of vocabulary behind the flash model: (position, tokens) -> cycles."""
    found = []
    one = json.loads((results / "decode2_step4a_cycles.json").read_text(encoding="utf-8"))["cycles_by_position"]["15m_ddr"]
    found += [(p, 1, c) for p, c in enumerate(one)]                       # step 4a. One token per pass still takes the same cycles
    full = json.loads((results / "decode2_icarus.json").read_text(encoding="utf-8"))["runs"].get("15m_tokens4")
    if full and full["status"] == "pass":
        found += [(4 * i, 4, c) for i, c in enumerate(c for c in full["cycles"] if c > 10)]     # refused requests take one cycle
    if (results / "decode2_pass_times.json").exists():
        found += [tuple(p) for p in json.loads((results / "decode2_pass_times.json").read_text(encoding="utf-8"))["passes"]]
    if (results / "decode2_check.json").exists():                          # the Verilator runs, where Windows allows them
        for rows in json.loads((results / "decode2_check.json").read_text(encoding="utf-8")).get("passes_15m", {}).values():
            found += [(p, n, c) for p, n, _, _, c in (map(int, row.split()) for row in rows)]
    passes = {}
    for position, count, cycles in found:
        assert abs(passes.setdefault((position, count), cycles) - cycles) < 300, f"the pass at {position} took different times"
    return passes


def main() -> None:
    from tools.specdec import study
    from tools.specdec.cost import CLOCK, FIFO, Costs
    from tools.specdec.drafters import Calibrated, NgramTable
    passes = measured_passes(study.RESULTS)
    costs = Costs(8192, study.attention_extra(study.RESULTS / "decode_position_cycles.json"))
    measured = Measured(costs, passes)
    errors = {count: [e / costs.cycles(p, count, 0.5, False, NEW_FIFO) for p, e in rows] for count, rows in measured.errors.items()}

    class Model:                                  # the prediction: 4 KiB FIFO is today's design, 16 KiB the second one
        def __init__(self, fifo): self.fifo = fifo
        def cycles(self, position, count, rate, overlap): return costs.cycles(position, count, rate, overlap, self.fifo)

    saved = json.loads(study.REPLAYS.read_text(encoding="utf-8"))
    dev, test = ([r["tokens"] for r in saved[p]] for p in ("development", "test"))
    n = study.PROMPT_TOKENS
    host = saved["host_ms"]["ngram_20mb"] * CLOCK / 1000
    held = {tuple(t[:n]) for t in dev + test}
    text = study.load_text()
    stories = [t for name in ("TinyStories-train.slice.txt", "TinyStories-valid.txt")
               for t in map(text.encode_story, study.stories(study.DATA / name)) if tuple(t[:n]) not in held]
    written = json.loads((study.RESULTS / "specdec_written_prompts.json").read_text(encoding="utf-8"))
    starts = [len(text.encode_story(p)) for p in written["prompts"]]
    sets = {"story openings": (saved["replays"]["ngram_20mb"][1], test, [n] * len(test)),
            "other prompts": (study.replay(Calibrated(NgramTable(stories, 5), dev, [n] * len(dev)), written["texts"], starts), written["texts"], starts)}
    out = {}
    for tokens in (2, 3, 4):
        settings = dict(context=CONTEXT, most=tokens - 1, rate=0.5, host_cycles=host, overlap=False)
        limit = min(study.THRESHOLDS, key=lambda x: study.totals(saved["replays"]["ngram_20mb"][0], [n] * len(dev), costs=Model(NEW_FIFO), threshold=x, **settings)[:, 1].sum())
        for name, (table, texts, first) in sets.items():
            blank = study.oracle(texts, first)
            one = dict(context=CONTEXT, most=0, threshold=0.0, rate=0.5, host_cycles=0.0, overlap=False)
            today = study.totals(blank, first, costs=Model(FIFO), **one)
            row = {}
            for label, timing in (("predicted", Model(NEW_FIFO)), ("measured", measured)):
                run = study.totals(table, first, costs=timing, threshold=limit, **settings)
                row[label] = study.speedup(run, today) | {"tokens_per_second": round(float(CLOCK * run[:, 0].sum() / run[:, 1].sum()), 2)}
                row["tokens_per_pass"] = round(float(run[:, 0].sum() / run[:, 2].sum()), 3)
                row[f"{label}_vs_second_design_one_token"] = study.speedup(run, study.totals(blank, first, costs=timing, **one))["speedup"]
            out[f"{tokens} tokens, {name}"] = row
            print(tokens, name, row)
    result = {"label": "Calculated from RTL simulation cycles; link and PC time included, USB delay not", "context": CONTEXT,
              "passes_simulated": [[p, n, c, round(costs.cycles(p, n, 0.5, False, NEW_FIFO))] for (p, n), c in sorted(passes.items())],
              "columns": "position, tokens, simulated cycles, cycles the study's model gives", "largest_error_of_the_model": round(max(abs(e) for rows in errors.values() for e in rows), 6),
              "mean_error_by_tokens": {c: round(float(np.mean(rows)), 6) for c, rows in sorted(errors.items())},
              "share_of_replayed_passes_simulated": round(measured.used[0] / sum(measured.used), 3), "speed": out}
    print({k: v for k, v in result.items() if k != "speed"})
    (study.RESULTS / "decode2_speed.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
