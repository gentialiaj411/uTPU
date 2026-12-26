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
sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "decode"), str(ROOT / "tools" / "ci")]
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


def measured_passes(rows: dict[str, list[str]]) -> dict[tuple[int, int], int]:
    """Every simulated pass of the 15M model with 8,192 tokens of vocabulary behind the flash model: (position, tokens) -> cycles."""
    passes = {}
    for lines in rows.values():
        for position, count, _, _, cycles in (map(int, row.split()) for row in lines):
            assert abs(passes.setdefault((position, count), cycles) - cycles) < 300, f"the pass at {position} took different times"
    return passes


class Nothing:
    """A decoder that takes no time, to count the serial line alone."""
    def cycles(self, position, count, rate, overlap): return 0.0


def main() -> None:
    from made_from import made_from
    from tools.specdec import study
    from tools.specdec.cost import CLOCK, FIFO, Costs, fast_costs, frame_cycles
    from tools.specdec.drafters import Calibrated, NgramTable
    read = lambda name: json.loads((study.RESULTS / name).read_text(encoding="utf-8"))        # noqa: E731
    extra = study.attention_extra(study.RESULTS / "decode_position_cycles.json")
    first_design = Costs(8192, extra)
    models = {"old_units": Costs(8192, extra), "fast_units": fast_costs(8192, extra, read("vec2.json")["measured"]["units_15m"])}
    simulated = {"old_units": measured_passes(read("decode2_step4b_cycles.json")["passes_15m"]), "fast_units": measured_passes(read("decode2_check.json")["passes_15m"])}
    timing = {units: Measured(models[units], simulated[units]) for units in models}
    for units, measured in timing.items():
        worst = max(abs(e) / models[units].cycles(p, c, 0.5, False, NEW_FIFO) for c, rows in measured.errors.items() for p, e in rows)
        if worst > 0.02:
            raise SystemExit(f"{units}: a simulated pass differs by {worst:.0%} from the model. Are the saved cycles from this design?")

    class Model:                                  # the prediction for the second design, or today's design with its 4 KiB FIFO
        def __init__(self, costs, fifo): self.costs, self.fifo = costs, fifo
        def cycles(self, position, count, rate, overlap): return self.costs.cycles(position, count, rate, overlap, self.fifo)

    saved = json.loads(study.REPLAYS.read_text(encoding="utf-8"))
    dev, test = ([r["tokens"] for r in saved[p]] for p in ("development", "test"))
    n = study.PROMPT_TOKENS
    host = saved["host_ms"]["ngram_20mb"] * CLOCK / 1000
    held = {tuple(t[:n]) for t in dev + test}
    text = study.load_text()
    stories = [t for name in ("TinyStories-train.slice.txt", "TinyStories-valid.txt")
               for t in map(text.encode_story, study.stories(study.DATA / name)) if tuple(t[:n]) not in held]
    written = read("specdec_written_prompts.json")
    starts = [len(text.encode_story(p)) for p in written["prompts"]]
    sets = {"story openings": (saved["replays"]["ngram_20mb"][1], test, [n] * len(test)),
            "other prompts": (study.replay(Calibrated(NgramTable(stories, 5), dev, [n] * len(dev)), written["texts"], starts), written["texts"], starts)}
    shared = dict(context=CONTEXT, rate=0.5, overlap=False)
    one = shared | dict(most=0, threshold=0.0, host_cycles=0.0)
    out = {}
    for units, measured in timing.items():
        for tokens in (2, 3, 4):
            settings = shared | dict(most=tokens - 1, host_cycles=host, link=frame_cycles)
            # the limit for guessing is chosen on the development texts, with the model's times
            limit = min(study.THRESHOLDS, key=lambda x: study.totals(saved["replays"]["ngram_20mb"][0], [n] * len(dev), costs=Model(models[units], NEW_FIFO), threshold=x, **settings)[:, 1].sum())
            for name, (table, texts, first) in sets.items():
                blank = study.oracle(texts, first)
                today = study.totals(blank, first, costs=Model(first_design, FIFO), **one)
                run = study.totals(table, first, costs=measured, threshold=limit, **settings)
                predicted = study.totals(table, first, costs=Model(models[units], NEW_FIFO), threshold=limit, **settings)
                link = study.totals(table, first, costs=Nothing(), threshold=limit, **(settings | dict(host_cycles=0.0)))[:, 1].sum()
                alone = study.totals(blank, first, costs=measured, **one, link=frame_cycles)
                small_fifo = study.totals(table, first, costs=Model(models[units], FIFO), threshold=limit, **settings)
                nothing = lambda count: 0.0                                                    # noqa: E731
                decoder = [study.totals(table, first, costs=measured, threshold=limit, **(settings | dict(host_cycles=0.0, link=nothing))),
                           study.totals(blank, first, costs=Model(first_design, FIFO), **one, link=nothing)]
                written_tokens, ms = run[:, 0].sum(), 1000 / CLOCK
                row = study.speedup(run, today) | {
                    "speedup_predicted_by_the_model": study.speedup(predicted, today)["speedup"], "speedup_with_a_4_kib_fifo_by_the_model": study.speedup(small_fifo, today)["speedup"],
                    "speedup_of_the_decoder_alone": study.speedup(*decoder)["speedup"],
                    "against_the_same_design_with_one_token_per_pass": study.speedup(run, alone)["speedup"],
                    "tokens_per_pass": round(float(written_tokens / run[:, 2].sum()), 3), "tokens_per_second": round(float(CLOCK * written_tokens / run[:, 1].sum()), 2),
                    "ms_per_token": {"all": round(float(run[:, 1].sum() / written_tokens * ms), 2), "decoder": round(float(decoder[0][:, 1].sum() / written_tokens * ms), 2),
                                     "serial_line": round(float(link / written_tokens * ms), 2), "pc": round(float(host * run[:, 2].sum() / written_tokens * ms), 4)},
                    "today_ms_per_token": {"all": round(float(today[:, 1].sum() / written_tokens * ms), 2), "decoder": round(float(decoder[1][:, 1].sum() / written_tokens * ms), 2)},
                    "guess_only_above_chance": limit}
                out.setdefault(units, {})[f"{tokens} tokens, {name}"] = row
                print(units, tokens, name, row)
        alone_rows = {name: study.speedup(study.totals(study.oracle(texts, first), first, costs=measured, **one, link=frame_cycles),
                                          study.totals(study.oracle(texts, first), first, costs=Model(first_design, FIFO), **one)) for name, (_, texts, first) in sets.items()}
        out[units]["1 token"] = alone_rows
        out[units]["1 token, 4 KiB FIFO, by the model"] = {name: study.speedup(study.totals(study.oracle(texts, first), first, costs=Model(models[units], FIFO), **one, link=frame_cycles),
                                                           study.totals(study.oracle(texts, first), first, costs=Model(first_design, FIFO), **one))["speedup"] for name, (_, texts, first) in sets.items()}
    result = {"label": "Calculated from RTL simulation cycles. Serial line and PC time included, USB delay not. Compared with the first design (rtl/decode) at one token per pass",
              "context": CONTEXT, "columns": "position, tokens, simulated cycles, cycles the model gives", "speed": out}
    for units, measured in timing.items():
        errors = {count: [e / models[units].cycles(p, count, 0.5, False, NEW_FIFO) for p, e in rows] for count, rows in measured.errors.items()}
        result[units] = {"passes_simulated": [[p, c, t, round(models[units].cycles(p, c, 0.5, False, NEW_FIFO))] for (p, c), t in sorted(simulated[units].items())],
                         "largest_error_of_the_model": round(max(abs(e) for rows in errors.values() for e in rows), 6),
                         "mean_error_by_tokens": {c: round(float(np.mean(rows)), 6) for c, rows in sorted(errors.items())},
                         "share_of_replayed_passes_simulated": round(measured.used[0] / sum(measured.used), 3)}
        print(units, {k: v for k, v in result[units].items() if k != "passes_simulated"})
    result["made_from"] = made_from("tools/specdec/measured.py", "tools/specdec/cost.py", "tools/specdec/study.py", "tools/specdec/drafters.py",
                                    *(f"bench/results/{n}.json" for n in ("vec2", "decode2_check", "decode2_step4b_cycles", "decode_position_cycles", "specdec_written_prompts")))
    (study.RESULTS / "decode2_speed.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
