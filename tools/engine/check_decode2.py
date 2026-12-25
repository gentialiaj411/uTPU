"""Check rtl/decode2 against rtl/decode and the C++ engine, plant faults in its new logic, and compare its speed with the prediction.

    python tools/engine/check_decode2.py            # writes bench/results/decode2_check.json, about 15 minutes from nothing
    python tools/engine/check_decode2.py --fresh    # ignores the results kept in build/cosim

Needs what tools/engine/cosim.py needs. Results are kept and reused until the RTL changes. After changing the test bench, use --fresh.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "decode")]
OLD, NEW, COSIM = ROOT / "rtl/decode", ROOT / "rtl/decode2", ROOT / "build/cosim"
PRUNED = ("--model", "15m", "--vocab-keep", "tools/vocabprune/idmaps/idmap_8192.json")
SMALL = ("--model", "260k")
DDR = ("--flash", "ddr")
SLOTS = ("--parameter", "TOKENS=4", "--define", "SLOT_ROTATE")

# name: (decoder, arguments). The 260K runs cover its whole 64-token context.
RUNS = {
    "old_ideal": (OLD, SMALL),
    "old_ddr": (OLD, (*SMALL, *DDR)),
    "new_ideal": (NEW, SMALL),
    "new_ddr": (NEW, (*SMALL, *DDR)),
    "new_old_sizes_ideal": (NEW, (*SMALL, "--parameter", "FIFO_DEPTH=4096", "--parameter", "KV_SCALE_BITS=32")),
    "new_four_slots_ddr": (NEW, (*SMALL, *DDR, *SLOTS)),
    "old_15m_ddr": (OLD, (*PRUNED, *DDR, "--steps", "4")),
    "new_15m_ddr": (NEW, (*PRUNED, *DDR, "--steps", "4")),
    "new_15m_full_vocab_ideal": (NEW, ("--model", "15m", "--steps", "3")),
}
SAME_CYCLES = (("old_ideal", "new_ideal"), ("old_ideal", "new_old_sizes_ideal"), ("new_ddr", "new_four_slots_ddr"))

TOP, RAM, ATT = "top_decode.sv", "scratch_ram.sv", "attention.sv"
ONE_15M = (*PRUNED, "--steps", "1")
TWO = (*SMALL, "--steps", "2")
# name: (file, correct text, faulty text, cosim arguments)
FAULTS = {
    "fifo_write_pointer_wraps_at_4k": (TOP, "fmem[fw_ptr] <= st_data;", "fmem[FW'(fw_ptr[11:0])] <= st_data;", TWO),
    "fifo_ignores_full": (TOP, "(f_count < (FW+1)'(FIFO_DEPTH - 2))", "1'b1", TWO),
    "fifo_stops_at_4k": (TOP, "(FW+1)'(FIFO_DEPTH - 2)", "(FW+1)'(4094)", (*SMALL, *DDR, "--steps", "10")),    # right answers, too slow
    # XB over Q would be harmless: attention reads head h of Q completely before it writes head h of XB to the same words.
    "xb_placed_over_x": (TOP, "BX:      off = 0;\n            BQ, BT, BH1: off = SSZ;\n            BK, BXB: off",
                         "BX, BXB: off = 0;\n            BQ, BT, BH1: off = SSZ;\n            BK: off", TWO),
    "v_overlaps_k_by_one_word": (TOP, "BV:      off = 3 * SSZ;", "BV:      off = 2 * SSZ + KVD - 1;", TWO),
    "h3_overlaps_h1_by_one_word": (TOP, "off = SSZ + H;", "off = SSZ + H - 1;", TWO),
    "token_slots_overlap_by_one_word": (TOP, "32'(slot) * WPT + off", "32'(slot) * (WPT - 1) + off", (*TWO, *SLOTS)),
    "bank_write_select_ignored": (RAM, "if (we && (32'(waddr) >> 10) == b)", "if (we)", ONE_15M),
    "last_bank_half_size": (RAM, "(1 << $clog2(REM))", "(1 << $clog2(REM)) / 2", ONE_15M),
    "scale_field_off_by_one_bit": (ATT, "wword[W-1 -: SB] = kv_scale", "wword[W-2 -: SB] = kv_scale", TWO),
    "scale_too_large_for_field": (None, "", "", (*TWO, "--parameter", "KV_SCALE_BITS=12")),                     # must raise kv_scale_err
}


def sources() -> list[Path]:
    return sorted(NEW.glob("*.sv"))


def kept(output: Path, rtl: Path) -> dict | None:
    if "--fresh" in sys.argv or not output.exists() or output.stat().st_mtime < max(p.stat().st_mtime for p in rtl.glob("*.sv")):
        return None
    return json.loads(output.read_text(encoding="utf-8"))


def cosim(name: str, rtl: Path, arguments: tuple[str, ...]) -> dict:
    output = COSIM / f"{name}.json"
    output.unlink(missing_ok=True)
    run = subprocess.run([sys.executable, str(ROOT / "tools/engine/cosim.py"), "--rtl", str(rtl), *arguments, "--name", name,
                          "--output", str(output)], cwd=ROOT, capture_output=True, text=True)
    if not output.exists():     # a crash or a blocked program is never counted as a result
        text = run.stdout + run.stderr
        return {"status": "blocked by Windows" if "Application Control" in text else "error", "message": text[-300:]}
    result = json.loads(output.read_text(encoding="utf-8"))
    log = (COSIM / name / "run.log").read_text(encoding="utf-8")
    result["first_problem"] = next((line for line in log.splitlines() if line.startswith(("MISMATCH", "CHECK", "FLAG"))), None)
    result["flagged"], result["hung"] = "\nFLAG " in log, "never finished" in log
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def good_run(name: str) -> dict:
    rtl, arguments = RUNS[name]
    saved = kept(COSIM / f"{name}.json", rtl)
    return saved if saved and saved["status"] == "pass" else cosim(name, rtl, arguments)


def fault_run(name: str, good_cycles: list[int]) -> dict:
    file, old, new, arguments = FAULTS[name]
    output = COSIM / f"fault_{name}.json"
    result = kept(output, NEW)
    if not result or result.get("fault") != [file, old, new, *arguments]:
        result = plant(name, file, old, new, arguments)
        if "steps" not in result:
            return {"caught": False, "status": result["status"]}
        output.write_text(json.dumps(result | {"fault": [file, old, new, *arguments]}, indent=2) + "\n", encoding="utf-8")
    slower = name == "fifo_stops_at_4k" and result["cycles_by_position"] != good_cycles[:result["steps"]]
    by = [label for label, hit in (("logits", (result["mismatches"] or 0) > int(result["flagged"])), ("built-in check", result.get("checks_failed")),
                                   ("scale error flag", result["flagged"]), ("cycle count", slower), ("never finishes", result.get("hung"))) if hit]
    return {"caught": bool(by), "by": by, "first_problem": result["first_problem"]}


def plant(name: str, file: str | None, old: str, new: str, arguments: tuple[str, ...]) -> dict:
    rtl = ROOT / "build/faults" / name / "decode2"
    shutil.rmtree(rtl.parent, ignore_errors=True)
    shutil.copytree(NEW, rtl)
    if file:
        text = (rtl / file).read_text(encoding="utf-8")
        if text.count(old) != 1:
            raise SystemExit(f"{name}: the text to change occurs {text.count(old)} times in {file}")
        (rtl / file).write_text(text.replace(old, new), encoding="utf-8")
    return cosim("fault_" + name, rtl, arguments)


def prediction(positions: int) -> dict:
    """The study's cycle model (tools/specdec/cost.py): one token per pass, one tile buffer, flash at half a byte per cycle."""
    from tools.specdec import study
    from tools.specdec.cost import FIFO, Costs
    costs = Costs(8192, study.attention_extra(ROOT / "bench/results/decode_position_cycles.json"))

    def mean(span, fifo):
        return sum(costs.cycles(p, 1, 0.5, False, fifo) for p in span) / len(span)
    out = {"flash_bytes_per_token": costs.stream_bytes}
    for label, span in (("simulated_positions", range(positions)), ("whole_context", range(128)), ("last_position", range(127, 128))):
        old, new = mean(span, FIFO), mean(span, 16384 - 2)
        out[label] = {"old": round(old), "new": round(new), "speedup": round(old / new, 4),
                      "speedup_if_loading_never_stopped": round(old / (costs.stream_bytes / 0.5), 4)}
    return out


def main() -> int:
    runs = {}
    for name in RUNS:
        runs[name] = good_run(name)
        print(name, runs[name]["status"], runs[name].get("cycles_mean", ""), flush=True)
    cycles = {name: run.get("cycles_by_position", []) for name, run in runs.items()}
    same = {f"{a} = {b}": cycles[a] == cycles[b] for a, b in SAME_CYCLES if cycles[a] and cycles[b]}
    saved = json.loads((ROOT / "bench/results/decode_position_cycles.json").read_text(encoding="utf-8"))["cycles_by_position"]
    if cycles["new_15m_full_vocab_ideal"]:
        same["decode_position_cycles.json = new_15m_full_vocab_ideal"] = saved[:3] == cycles["new_15m_full_vocab_ideal"]
    print(same, flush=True)
    reference = cycles["new_ddr"] or cycles["new_four_slots_ddr"]
    faults = {}
    for name in FAULTS:
        faults[name] = fault_run(name, reference)
        print(name, faults[name], flush=True)

    def measured(old, new):
        return {"old": round(sum(old) / len(old), 1), "new": round(sum(new) / len(new), 1), "speedup": round(sum(old) / sum(new), 4)}
    speed = {"260k": measured(cycles["old_ddr"], reference), "15m": measured(cycles["old_15m_ddr"], cycles["new_15m_ddr"]),
             "15m_predicted": prediction(4)}
    print(json.dumps(speed))
    good = all(r["status"] == "pass" for r in runs.values()) and all(same.values()) and all(f["caught"] for f in faults.values())
    keep = ("status", "message", "model", "vocab", "kv_bits", "flash", "parameters", "defines", "steps", "logits_compared", "mismatches",
            "cycles_mean", "cycles_waiting_for_flash", "cycles_fifo_full", "fifo_peak")
    (ROOT / "bench/results/decode2_check.json").write_text(json.dumps({
        "status": "pass" if good else "incomplete", "label": "RTL simulation, no Vivado run and no board",
        "runs": {n: {k: r[k] for k in keep if k in r} for n, r in runs.items()}, "same_cycles": same, "faults": faults,
        "cycles_per_token": speed,
        "sha256": {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in sources()},
    }, indent=1) + "\n", encoding="utf-8")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
