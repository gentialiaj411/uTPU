"""Collect the vector unit results in bench/results/vec2.json, and calculate what they mean for a pass of the 15M model.

    python tools/vec2/summary.py          after the commands in docs/VEC2.md have written build/vec2/*.json

Kept apart: measured (RTL simulation), estimated (Yosys), calculated (the cycle model of tools/specdec/cost.py).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools" / "specdec"), str(ROOT / "tools" / "ci")]
import study  # noqa: E402
from made_from import made_from  # noqa: E402
from cost import DIM, HIDDEN, LAYERS, Costs, fast_costs  # noqa: E402

BUILD, RESULTS = ROOT / "build/vec2", ROOT / "bench/results"
FIFO = 16384 - 2                                       # the recommended flash FIFO


def load(name: str) -> dict:
    return json.loads((BUILD / name).read_text(encoding="utf-8"))


def fit(position_cycles: list[int]) -> tuple[int, int, int]:
    """fixed + per block + per position, from three positions."""
    each = position_cycles[1] - position_cycles[0]
    block = position_cycles[16] - position_cycles[15] - each
    return position_cycles[0] - block - each, block, each


def main() -> None:
    check, area = load("check.json"), load("area.json")
    runs = {name: {kind: load(f"cosim_{name}_{n}.json") for n, kind in enumerate(("original", "fast"))} for name in ("260k_kv4", "260k_kv8", "15m_kv4")}
    bad = [f"{name} {kind}" for name, pair in runs.items() for kind, r in pair.items() if r["status"] != "pass"]
    if bad:
        raise SystemExit(f"these decoder runs did not pass: {bad}")
    vec = check["cycles"]["vec_alu 15m"]
    swiglu, rope, embed = (next(r for r in vec if r["op"] == op) for op in ("swiglu", "rope", "mulshift"))
    rms = check["cycles"]["rmsnorm d288"][0]
    latency_saved = lambda row: row["original_latency"] - row["fast_latency"]     # noqa: E731
    units = {"rmsnorm": rms["original"] - rms["fast"], "swiglu": latency_saved(swiglu), "swiglu_interval": swiglu["fast_interval"],
             "rope": latency_saved(rope), "embed": latency_saved(embed)}
    other_saved = ((2 * LAYERS + 1) * units["rmsnorm"] + LAYERS * HIDDEN * units["swiglu"] + LAYERS * DIM * units["rope"] + DIM * units["embed"])

    # The same decoder with both kinds of units, ideal stream, one token per pass. What the other units do not explain is attention.
    original, fast = (runs["15m_kv4"][kind]["cycles_by_position"] for kind in ("original", "fast"))
    if len(original) != 128 or len(fast) != 128:
        raise SystemExit("the 15M runs must cover all 128 positions")
    attention_saved = [a - b - other_saved for a, b in zip(original, fast)]
    fixed, block, each = units["attention"] = fit(attention_saved)
    wrong = [p for p, value in enumerate(attention_saved) if fixed + block * (p // 16 + 1) + each * (p + 1) != value]
    if wrong:
        raise SystemExit(f"attention's saving does not follow the formula at positions {wrong}")

    extra = study.attention_extra(RESULTS / "decode_position_cycles.json")
    old, new, feeder = Costs(8192, extra), fast_costs(8192, extra, units), fast_costs(8192, extra, units, feeder=True)

    def work(costs: Costs, name: str) -> float:       # cycles per token of one step, all layers, mean over positions 0 to 127
        return LAYERS * costs.vector[name] + (sum(costs.extra[:128]) / 128 if name == "attention" else 0)

    steps = {name: {"original": round(sum(work(old, n) for n in names) + (old.final if name == "rmsnorm" else 0)),
                    "fast": round(sum(work(new, n) for n in names) + (new.final if name == "rmsnorm" else 0))}
             for name, names in (("attention", ("attention",)), ("rmsnorm", ("rms_att", "rms_ffn")), ("swiglu", ("swiglu",)), ("rope", ("rope_q", "rope_k")))}
    steps["rmsnorm"]["note"] = "includes the final RMSNorm and its quantization"
    steps["swiglu"]["fast_with_a_pipelined_feeder"] = round(work(feeder, "swiglu"))
    passes = {}
    for tokens in (1, 4):
        mean = {name: sum(costs.cycles(p, tokens, 0.5, False, FIFO) for p in range(128 - tokens + 1)) / (129 - tokens)
                for name, costs in (("original", old), ("fast", new), ("fast_with_a_pipelined_feeder", feeder))}
        passes[f"{tokens} tokens"] = {k: round(v) for k, v in mean.items()} | {"speedup": round(mean["original"] / mean["fast"], 3)}

    difference = {k: sum(area[unit]["difference"][k] for unit in ("attention 15m_kv4", "rmsnorm d288", "vec_alu 15m")) for k in ("lut", "ff", "dsp", "bram36")}
    result = {
        "status": check["status"],
        "measured": {"method": "Verilator simulation of the original and the fast unit on the same inputs, and of the whole decoder against the C++ engine",
                     "compared": check["compared"], "cycles": check["cycles"], "faults": check["faults"], "unconfirmed": check["unconfirmed"],
                     "units_15m": units,
                     "decoder": {name: {kind: {k: v for k, v in r.items() if k not in ("seconds", "pass_list")} for kind, r in pair.items()} for name, pair in runs.items()}},
        "estimated": {"method": "Yosys synth_xilinx for xc7 with identical settings for both versions. No placement, no timing. original_in_vivado is from decode_synth_ooc.json",
                      "units": area, "difference_15m": difference,
                      "decoder_after_change": {"bram36": 71 + round(difference["bram36"], 1), "lut": 22500 + difference["lut"], "dsp": 73 + difference["dsp"],
                                               "basis": "the four-token budget in docs/SPECDEC_MEMORY_BUDGET.md (71, ~22,500, 73) plus the Yosys differences",
                                               "caution": "Yosys counts 37 DSPs and 12,686 LUTs for the original 15M attention. Vivado's hierarchical report has 25 and 6,719 "
                                                          "(docs/r3_progress.md). So the savings are probably smaller than shown"}},
        "calculated": {"method": "tools/specdec/cost.py: 15M model, 8,192-token vocabulary, flash at half a byte per cycle, one tile buffer, 16 KiB FIFO, mean over positions",
                       "attention_cycles_saved_per_token": {"fixed": fixed, "per_block_of_16": block, "per_position": each,
                                                            "checked_against_simulated_positions": len(attention_saved)},
                       "cycles_per_token": steps, "cycles_per_pass": passes},
    }
    result["made_from"] = made_from("rtl/decode2/*.sv", "tools/vec2/*.py", "tools/vec2/tb/*", "tools/specdec/cost.py")
    (RESULTS / "vec2.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"estimated": result["estimated"]["decoder_after_change"], "difference": difference, "calculated": result["calculated"]}, indent=1))


if __name__ == "__main__":
    main()
