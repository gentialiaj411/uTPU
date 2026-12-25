"""Check rtl/decode2 against the C++ engine with 1 to 4 tokens per pass, plant faults in it, and compute the speedup.

    python tools/engine/check_decode2.py             # writes bench/results/decode2_check.json, about 2 hours from nothing
    python tools/engine/check_decode2.py --icarus    # a shorter list with the independent bench of passes_icarus.py, writes decode2_icarus.json
    python tools/engine/check_decode2.py --small --output build/ci/decode2_check.json     # without the 15M model, for CI

Needs what tools/engine/cosim.py needs. Results in build/cosim are kept until the RTL or the test bench changes.

One program per design, not per run: every pass can choose how many tokens it uses, so the design with room for four tokens does most runs.
The faults share one program too. This script writes a copy of the RTL in which every fault is there, switched on by +fault=N, and
first checks that the copy with no fault switched on behaves exactly like the real design.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "decode")]
NEW, COSIM, FAULTY = ROOT / "rtl/decode2", ROOT / "build/cosim", ROOT / "build/faults/decode2"
RESULTS = ROOT / "bench/results"
DDR = ("--flash", "ddr")
SMALL = ("--model", "260k", *DDR)
PRUNED = ("--model", "15m", "--vocab-keep", "tools/vocabprune/idmaps/idmap_8192.json", *DDR)
ROOM4 = ("--parameter", "TOKENS=4", "--name")
A, B = (*SMALL, *ROOM4, "p4_ddr"), (*PRUNED, *ROOM4, "p4_15m")
MIXED = ("--plan", "mixed", "--fill")

# The 260K model runs its whole 64-token context, the 15M model its whole 128-token context.
RUNS = {
    # designs built for exactly this many tokens
    "room1_ideal": ("--model", "260k", "--name", "p1_ideal"),
    "room1": (*SMALL, "--name", "p1_ddr"),
    "room2_mixed": (*SMALL, "--tokens", "2", *MIXED, "--texts", "3", "--name", "p2_ddr"),
    "room3": (*SMALL, "--tokens", "3", "--name", "p3_ddr"),
    "room3_mixed": (*SMALL, "--tokens", "3", *MIXED, "--texts", "3", "--seed", "3", "--name", "p3_ddr"),
    "room4_ideal": ("--model", "260k", "--tokens", "4", "--name", "p4_ideal"),
    # one design with room for four
    **{f"tokens{n}": (*A, "--tokens", str(n)) for n in (1, 2, 3, 4)},
    **{f"tokens{n}_all_rejected": (*A, "--tokens", str(n), "--plan", "reject") for n in (2, 3, 4)},
    **{f"mixed{seed}": (*A, "--tokens", "4", *MIXED, "--texts", "4", "--seed", str(seed)) for seed in (1, 2, 3)},
    # the real model
    "15m_tokens1": (*B, "--tokens", "1", "--steps", "4"),
    "15m_tokens4": (*B, "--tokens", "4"),
    "15m_mixed": (*B, "--tokens", "4", *MIXED),
}
# Without several tokens nothing may have changed: per-position cycles of step 4a, commit ef5ca32.
SAME_AS_4A = {"room1_ideal": "260k_ideal", "room1": "260k_ddr", "tokens1": "260k_ddr", "15m_tokens1": "15m_ddr"}

TOP, RAM, ATT, RMS = "top_decode.sv", "scratch_ram.sv", "attention.sv", "rmsnorm.sv"
FULL, REJECT, MIX = ("--tokens", "4", "--steps", "12"), ("--tokens", "4", "--steps", "6", "--plan", "reject"), \
                    ("--tokens", "4", "--steps", "24", "--plan", "mixed", "--texts", "2", "--seed", "5")
SEEN = """
    logic [PW:0] fault_seen = '0;       // planted: one past the highest position ever written in this text
    always_ff @(posedge clk) if (state == IDLE && start) begin if (pos == '0) fault_seen <= '0; end
        else if (done && 32'(pos_r) + 32'(last) >= 32'(fault_seen)) fault_seen <= (PW+1)'(32'(pos_r) + 32'(last) + 1);
"""
# name: (run, [(file, kind, correct text, faulty text)]). Kind: "expr" and "stmt" put a switch around the text; "add" inserts code after it.
FAULTS = {
    # the memories of step 4a
    "fifo_write_pointer_wraps_at_4k": (FULL, [(TOP, "stmt", "fmem[fw_ptr] <= st_data;", "fmem[FW'(fw_ptr[11:0])] <= st_data;")]),
    "fifo_ignores_full": (FULL, [(TOP, "expr", "(f_count < (FW+1)'(FIFO_DEPTH - 2))", "1'b1")]),
    "fifo_stops_at_4k": (FULL, [(TOP, "expr", "(FW+1)'(FIFO_DEPTH - 2)", "(FW+1)'(4094)")]),                        # right answers, too slow
    "xb_placed_over_x": (FULL, [(TOP, "stmt", "BK, BXB: @off = 2 * SSZ;", "off = (b == BXB) ? 0 : 2 * SSZ;")]),      # blocked by Windows in 4a
    "v_overlaps_k_by_one_word": (FULL, [(TOP, "stmt", "off = 3 * SSZ;", "off = 2 * SSZ + KVD - 1;")]),
    "h3_overlaps_h1_by_one_word": (FULL, [(TOP, "stmt", "off = SSZ + H;", "off = SSZ + H - 1;")]),
    "token_slots_overlap_by_one_word": (FULL, [(TOP, "expr", "32'(slot) * WPT + off", "32'(slot) * (WPT - 1) + off")]),
    "bank_write_select_ignored": (FULL, [(RAM, "expr", "((32'(waddr) >> 10) == b)", "1'b1")]),
    "last_bank_half_size": (FULL, [(RAM, "expr", "DAW'(raddr)", "(DAW'(raddr) & DAW'(b == NF ? DB / 2 - 1 : DB - 1))"),
                                   (RAM, "expr", "DAW'(waddr)", "(DAW'(waddr) & DAW'(b == NF ? DB / 2 - 1 : DB - 1))")]),
    "scale_too_large_for_field": (FULL, [(ATT, "stmt", "wword[W-1 -: SB] = kv_scale[SB-1:0];", "wword[W-1 -: SB] = SB'(kv_scale[11:0]);"),
                                         (ATT, "expr", "(64'(kv_scale) >> SB)", "(64'(kv_scale) >> 12)")]),          # must raise kv_scale_err
    "scale_field_off_by_one_bit": (FULL, [(ATT, "stmt", "wword[W-1 -: SB] = kv_scale[SB-1:0];", "wword[W-2 -: SB] = kv_scale[SB-1:0];")]),
    # order of tokens and results
    "two_guesses_swapped": (FULL, [(TOP, "stmt", "pf_toks <= tokens;", "pf_toks <= {tokens[63:48], tokens[31:16], tokens[47:32], tokens[15:0]};")]),
    "results_in_reverse_order": (FULL, [(TOP, "expr", "best_idx[slot];", "best_idx[last - slot];"), (TOP, "expr", "best_val[slot];", "best_val[last - slot];")]),
    # the KV cache
    "old_kv_entries_kept_after_a_rejection": (REJECT, [(TOP, "add", "    assign busy = (state != IDLE);\n", SEEN),
                                                       (TOP, "expr", "/*kv_we*/ 1'b1", "(32'(pos_s) >= 32'(fault_seen))")]),
    "old_values_kept_after_a_rejection": (REJECT, [(TOP, "expr", "/*kv_we*/ 1'b1", "(!kv_v || 32'(pos_s) >= 32'(fault_seen))")]),
    "token_sees_the_one_after_it": (FULL, [(TOP, "expr", "/*attention*/ pos_s", "((32'(pos_s) == MAX_SEQ - 1) ? pos_s : pos_s + 1'b1)")]),
    "token_misses_the_one_before_it": (FULL, [(TOP, "expr", "/*kv store*/ pos_s", "((slot == '0) ? pos_s : pos_s - 1'b1)")]),
    "rope_uses_the_first_position": (FULL, [(TOP, "expr", "32'(pos_s) * (HS / 2)", "32'(pos_r) * (HS / 2)")]),
    # memories and state per token
    "all_tokens_share_the_scratch": (FULL, [(TOP, "expr", "32'(slot) * WPT + off", "off")]),
    "all_tokens_share_the_input_codes": (FULL, [(TOP, "expr", "qc[32'(slot) * MAXLEN + 32'(qc_ra)];", "qc[32'(qc_ra)];")]),
    "all_tokens_share_the_input_scales": (FULL, [(TOP, "expr", "qs[32'(slot) * GMAX + 32'(kk >> 6)];", "qs[32'(kk >> 6)];")]),
    "best_logit_compared_with_the_first_token": (FULL, [(TOP, "expr", "v > best_val[slot]", "v > best_val[0]")]),
    "later_tokens_overwrite_the_norm_weights": (FULL, [(TOP, "expr", "(slot != '0), .in_ready", "1'b0, .in_ready")]),
    "tile_used_only_for_the_last_token": (FULL, [(TOP, "stmt", "slot <= '0; g_tile <= g_tile + 1'b1;", "g_tile <= g_tile + 1'b1;")]),
    "token_stays_selected_after_a_pass": (FULL, [(TOP, "stmt", "slot <= '0; refused <= !fits;", "refused <= !fits;")]),
    # requests
    "accepts_one_token_past_the_context": (FULL, [(TOP, "expr", "(32'(pos) + 32'(count) <= MAX_SEQ)", "(32'(pos) + 32'(count) <= MAX_SEQ + 1)")]),
    "second_start_restarts_the_prefetcher": (MIX, [(TOP, "expr", "(state == IDLE && start && fits)", "(start && fits)")]),
}
# A fault that only shows after a rejection must not be visible when every guess is right. This shows why the rejecting runs are needed.
INVISIBLE = {"old_kv_entries_kept_after_a_rejection": FULL, "old_values_kept_after_a_rejection": FULL}


# The same questions for Icarus, which runs about 10,000 cycles per second: mostly on tiny models cut out of the 260K one.
def tiny(seed: int, *arguments: str) -> tuple[str, ...]:
    return ("--tiny", str(seed), *arguments)


I_RUNS = {
    **{f"tiny_room{room}_fuzz{seed}": tiny(seed, "--room", str(room), "--tokens", str(room), "--plan", "fuzz", "--seed", str(seed), "--context", str(context),
                                           "--stall", str(stall), "--kv-bits", str(bits), "--passes", "30")
       for room, seed, context, stall, bits in ((1, 1, 9, 0, 4), (2, 2, 18, 35, 4), (3, 3, 13, 0, 8), (4, 4, 20, 35, 4), (4, 5, 17, 70, 8), (4, 6, 9, 0, 4))},
    "tiny_text_mixed": tiny(1, "--plan", "mixed", "--seed", "6"),
    "tiny_text_all_rejected": tiny(1, "--plan", "reject"),
    "all_rejected4": ("--plan", "reject", "--steps", "6"),
    "mixed4": ("--plan", "mixed", "--steps", "16", "--seed", "6"),
    "flash4": ("--flash", "ddr", "--steps", "7"),
    "whole_context4": ("--tokens", "4"),
    "15m_tokens4": ("--model", "15m", "--vocab-keep", "tools/vocabprune/idmaps/idmap_8192.json", "--flash", "ddr", "--steps", "12"),
    **{f"whole_context{n}": ("--tokens", str(n)) for n in (3, 2, 1)},
}
# These faults sit in memories that a tiny model does not fill, so they need the 260K one.
BIG = {"fifo_write_pointer_wraps_at_4k": (), "fifo_ignores_full": (), "fifo_stops_at_4k": ("--flash", "ddr"), "bank_write_select_ignored": (), "last_bank_half_size": ()}
I_FULL, I_REJECT, I_MIX = tiny(1, "--steps", "8"), tiny(1, "--steps", "6", "--plan", "reject"), tiny(1, "--steps", "12", "--plan", "mixed", "--seed", "2")


def digest(paths) -> str:
    total = hashlib.sha256()
    for path in paths:
        total.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return total.hexdigest()


def sources() -> list[Path]:
    return sorted(NEW.glob("*.sv"))


def bench_files(simulator: str) -> list[Path]:
    """Everything besides the RTL that a saved result depends on."""
    own = ("engine/cosim/cosim.cpp",) if simulator == "verilator" else ("tools/engine/passes_icarus.py",)
    return [ROOT / f for f in (*own, "tools/engine/cosim.py", "tools/engine/bundle.py", "tools/decode/pack_decode_image.py", "rtl/board/qspi_pad_regs.sv",
                               "tools/decode/tb/qspi_flash_model.sv", *(f"engine/src/{n}" for n in ("engine.cpp", "kernels.cpp", "model.cpp")))]


def cosim(name: str, rtl: Path, arguments: tuple[str, ...], key: str) -> dict:
    """Runs cosim.py, or returns its saved result if nothing it depends on has changed."""
    output = COSIM / f"{name}.json"
    key = hashlib.sha256((key + repr(arguments)).encode()).hexdigest()
    if output.exists():
        saved = json.loads(output.read_text(encoding="utf-8"))
        if saved.get("key") == key:
            return saved
        output.unlink()
    run = subprocess.run([sys.executable, str(ROOT / "tools/engine/cosim.py"), "--rtl", str(rtl), "--reuse", *arguments, "--output", str(output)],
                         cwd=ROOT, capture_output=True, text=True)
    if not output.exists():     # a crash or a blocked program is never counted as a result
        text = run.stdout + run.stderr
        return {"status": "blocked by Windows" if "Application Control" in text else "error", "message": text[-300:]}
    result = json.loads(output.read_text(encoding="utf-8")) | {"key": key}
    log = (COSIM / arguments[arguments.index("--name") + 1] / "run.log").read_text(encoding="utf-8")
    result["first_problem"] = next((line for line in log.splitlines() if line.startswith(("MISMATCH", "CHECK", "FLAG"))), None)
    result["flagged"], result["hung"] = "\nFLAG " in log or log.startswith("FLAG "), "never finished" in log
    result["stopped"] = "%Error" in log         # an assertion of the flash model
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def faulty_copy() -> None:
    """A copy of the design with every fault in it. decode_pkg::fault selects one; 0 selects none."""
    shutil.rmtree(FAULTY, ignore_errors=True)
    shutil.copytree(NEW, FAULTY)
    texts = {p.name: p.read_text(encoding="utf-8") for p in FAULTY.glob("*.sv")}

    def change(file, old, new, why):
        if texts[file].count(old) != 1:
            raise SystemExit(f"{why}: the text to change occurs {texts[file].count(old)} times in {file}: {old}")
        texts[file] = texts[file].replace(old, new)
    # small rewrites that change nothing but give a fault a place to go
    change(TOP, "at_kv_we <= 1'b1;", "at_kv_we <= /*kv_we*/ 1'b1;", "marker")
    change(TOP, ".kv_pos(pos_s)", ".kv_pos(/*kv store*/ pos_s)", "marker")
    change(TOP, " .pos(pos_s)", " .pos(/*attention*/ pos_s)", "marker")
    change(TOP, ".gamma_keep(slot != '0)", ".gamma_keep((slot != '0))", "marker")
    change(TOP, ".gamma_keep((slot != '0)), .in_ready", ".gamma_keep((slot != '0), .in_ready", "marker")
    change(TOP, "(32'(pos) + 32'(count) <= MAX_SEQ);", "((32'(pos) + 32'(count) <= MAX_SEQ));", "marker")
    change(TOP, "state == IDLE && start && fits)", "(state == IDLE && start && fits))", "marker")
    change(RAM, "(32'(waddr) >> 10) == b)", "((32'(waddr) >> 10) == b))", "marker")
    change("decode_pkg.sv", "package decode_pkg;", "package decode_pkg;\n    int fault = 0;", "marker")
    change(TOP, "    localparam int KVD ", "    initial if (!$value$plusargs(\"fault=%d\", fault)) $display(\"no fault\");\n    localparam int KVD ", "marker")
    for number, (name, (_, edits)) in enumerate(FAULTS.items(), 1):
        for file, kind, old, new in edits:
            before, _, old = old.rpartition("@") if "@" in old else ("", "", old)
            on = f"decode_pkg::fault == {number}"
            if kind == "add":
                change(file, old, old + new, name)
            elif kind == "stmt":
                change(file, before + old, f"{before}if ({on}) begin {new} end else begin {old} end", name)
            else:
                tail = ";" if old.endswith(";") else ", .in_ready" if old.endswith(", .in_ready") else ""
                close = ")" if tail == ", .in_ready" else ""
                change(file, before + old, f"{before}(({on}) ? ({new.removesuffix(tail)}) : ({old.removesuffix(tail)})){close}{tail}", name)
    for file, text in texts.items():
        (FAULTY / file).write_text(text, encoding="utf-8")


def faults(key: str) -> tuple[dict, dict]:
    faulty_copy()
    plain = key
    build = (*SMALL, *ROOM4, "p4_faults")
    good, out = {}, {}
    for run in (FULL, REJECT, MIX):
        good[run] = cosim(f"fault_none_{(FULL, REJECT, MIX).index(run)}", FAULTY, (*build, *run), key)
    honest = {" ".join(run): r["status"] for run, r in good.items()}
    if any(r["status"] != "pass" for r in good.values()) or not good[REJECT]["rejected_tokens"]:
        return honest, {name: {"caught": False, "status": "not run: the copy without a fault did not pass"} for name in FAULTS}
    for number, (name, (run, _)) in enumerate(FAULTS.items(), 1):
        key = plain + repr(FAULTS[name])
        r = cosim(f"fault_{name}", FAULTY, (*build, *run, "--fault", str(number)), key)
        if "steps" not in r:
            out[name] = {"caught": False, "status": r["status"]}
            continue
        slower = r["status"] == "pass" and r["pass_list"] != good[run]["pass_list"]
        by = [label for label, hit in (("results", (r["mismatches"] or 0) > int(r["flagged"])), ("built-in check", r.get("checks_failed")),
                                       ("scale error flag", r["flagged"]), ("cycle count", slower), ("never finishes", r["hung"]),
                                       ("flash model", r["stopped"])) if hit]
        out[name] = {"caught": bool(by), "by": by, "first_problem": r["first_problem"]}
        if name in INVISIBLE:
            quiet = cosim(f"fault_{name}_no_rejection", FAULTY, (*build, *INVISIBLE[name], "--fault", str(number)), key)
            out[name]["without_a_rejection"] = quiet["status"]
        print(name, out[name], flush=True)
    return honest, out


def icarus_run(name: str, rtl: Path, arguments: tuple[str, ...], key: str) -> dict:
    output = COSIM / f"icarus_{name}.json"
    key = hashlib.sha256((key + repr(arguments)).encode()).hexdigest()
    if output.exists():
        saved = json.loads(output.read_text(encoding="utf-8"))
        if saved.get("key") == key:
            return saved
        output.unlink()
    run = subprocess.run([sys.executable, str(ROOT / "tools/engine/passes_icarus.py"), "--rtl", str(rtl), "--check", *arguments, "--name", name,
                          "--output", str(output)], cwd=ROOT, capture_output=True, text=True)
    if not output.exists():
        return {"status": "error", "message": (run.stdout + run.stderr)[-300:]}
    result = json.loads(output.read_text(encoding="utf-8")) | {"key": key}
    output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return result


def icarus(only: str | None) -> int:
    key = digest([*sources(), *bench_files("icarus")])
    faulty_copy()
    out = {"status": "incomplete", "label": "RTL simulation with Icarus Verilog, no Vivado run and no board", "not_run_yet": [], "runs": {}, "faults": {}}

    def save():
        out["not_run_yet"] = [n for n in (*I_RUNS, *FAULTS) if n not in out["runs"] and n not in out["faults"]]
        fine = [r["status"] == "pass" for r in out["runs"].values()] + [f["caught"] for f in out["faults"].values()]
        out["status"] = "pass" if all(fine) and not out["not_run_yet"] else "incomplete"
        out["sha256"] = {p.relative_to(ROOT).as_posix(): digest([p]) for p in (*sources(), *bench_files("icarus"))}
        (RESULTS / "decode2_icarus.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")

    def shown(result):
        return {k: v for k, v in result.items() if k != "key"}
    if only != "faults":
        for name, arguments in I_RUNS.items():
            if only == "small" and (name.startswith("whole") or name.startswith("15m")):
                continue
            out["runs"][name] = shown(icarus_run(name, NEW, arguments, key))
            print(name, {k: out["runs"][name].get(k) for k in ("status", "passes", "logits_compared", "rejected_tokens", "overwritten_tokens", "aborted_passes",
                                                               "first_problem", "seconds")}, flush=True)
            save()
    if only != "runs":
        for number, (name, (run, edits)) in enumerate(FAULTS.items(), 1):
            short = ("--steps", "4", *BIG[name]) if name in BIG else {FULL: I_FULL, REJECT: I_REJECT, MIX: I_MIX}[run]
            honest_name = "no_fault_" + ("260k" if name in BIG else "tiny") + ("_ddr" if "ddr" in short else "") + ("_reject" if "reject" in short else "_mixed" if "mixed" in short else "")
            honest = icarus_run(honest_name, FAULTY, short, key)
            out["runs"][honest_name] = shown(honest)
            if "reject" in short and not honest.get("rejected_tokens"):
                raise SystemExit("the rejection run rejects nothing, so it proves nothing")
            result = icarus_run(f"fault_{name}", FAULTY, (*short, "--fault", str(number)), key + repr(edits))
            slower = result["status"] == "pass" and result["cycles"] != honest["cycles"]
            out["faults"][name] = {"caught": honest["status"] == "pass" and (result["status"] == "fail" or slower), "problems": result.get("problems"),
                                   "first_problem": result.get("first_problem") or ("only the cycle count differs" if slower else result.get("message"))}
            if name in INVISIBLE:                           # the same fault with every guess right
                out["faults"][name]["without_a_rejection"] = icarus_run(f"fault_{name}_no_rejection", FAULTY, (*I_FULL, "--fault", str(number)), key + repr(edits))["status"]
            print(name, out["faults"][name], flush=True)
            save()
    save()
    return int(out["status"] != "pass")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--small", action="store_true", help="leave out the 15M model")
    parser.add_argument("--output", type=Path, default=RESULTS / "decode2_check.json")
    parser.add_argument("--icarus", nargs="?", const="all", choices=("all", "small", "runs", "faults"), help="small leaves out the runs that take an hour or more")
    args = parser.parse_args()
    if args.icarus:
        return icarus(args.icarus)
    key = digest([*sources(), *bench_files("verilator")])
    runs = {}
    for name, arguments in RUNS.items():
        if args.small and "15m" in name:
            continue
        runs[name] = cosim(name, NEW, arguments, key)
        print(name, *(runs[name].get(k, "") for k in ("status", "passes", "logits_compared", "mismatches", "cycles_mean")), flush=True)
    before = json.loads((RESULTS / "decode2_step4a_cycles.json").read_text(encoding="utf-8"))["cycles_by_position"]
    same = {f"{run} = 4a {saved}": runs[run]["cycles_by_position"] == before[saved] for run, saved in SAME_AS_4A.items()
            if run in runs and runs[run]["status"] == "pass"}
    print(same, flush=True)
    honest, caught = faults(key)
    missing = [n for n, r in runs.items() if r["status"] != "pass"] + [n for n, f in caught.items() if not f["caught"]]
    keep = ("status", "message", "model", "vocab", "kv_bits", "flash", "parameters", "tokens_per_pass", "plan", "texts", "seed", "random_fill", "steps", "passes",
            "logits_compared", "mismatches", "rejected_tokens", "aborted_passes", "repeated_passes", "refused_requests", "cycles_total", "cycles_mean",
            "cycles_waiting_for_flash", "cycles_fifo_full", "fifo_peak")
    result = {"status": "pass" if not missing and all(same.values()) else "incomplete", "label": "RTL simulation, no Vivado run and no board",
              "not_confirmed": missing, "runs": {n: {k: r[k] for k in keep if k in r} for n, r in runs.items()},
              "one_token_takes_the_same_cycles_as_step_4a": same, "copy_with_no_fault_switched_on": honest, "faults": caught,
              "passes_15m": {n: runs[n]["pass_list"] for n in ("15m_tokens1", "15m_tokens4", "15m_mixed") if "pass_list" in runs.get(n, {})},
              "sha256": {p.relative_to(ROOT).as_posix(): digest([p]) for p in (*sources(), ROOT / "engine/cosim/cosim.cpp")}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print("not confirmed:", missing or "nothing")
    return int(result["status"] != "pass")


if __name__ == "__main__":
    sys.exit(main())
