"""Build and test the board side of the several-tokens protocol (rtl/board2) in simulation.

    python tools/board2/run.py                        everything, about an hour; writes build/board2/results.json
    python tools/board2/run.py --only scaled4         one build
    python tools/board2/run.py --mutants              plant each fault in turn and show which test catches it
    python tools/board2/run.py --area                 LUT and flip-flop estimates from Yosys

Needs Verilator, a C++ compiler and the engine's libraries (cmake --build build/engine). The PC's side in these tests is the
real one: board_client.cpp and speculative.cpp, unchanged, talking to the RTL bit by bit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "decode"), str(ROOT / "tools" / "ci"), str(ROOT / "tools" / "engine")]
from native_sim import find_tool, version_line  # noqa: E402

BUILD = ROOT / "build" / "board2"
RTL = [ROOT / "rtl/board2/batch_ctrl.sv", ROOT / "rtl/board2/batch_board_core.sv"]
OLD_RTL = [ROOT / "rtl/board" / name for name in ("uart_rx.sv", "uart_tx.sv", "board_ctrl.sv")]
SIM = ROOT / "tools/board2/sim"

# The engine's sources and the maker of the model file: compiled into the libraries the test links.
INPUTS = [*sorted(p for p in (ROOT / "engine/src").iterdir() if p.name not in ("known_answers.hpp", "capi.cpp")), ROOT / "engine/include/utpu/fixed.hpp",
          ROOT / "engine/tests/toy.hpp", ROOT / "tools/engine/bundle.py", ROOT / "tools/decode/pack_decode_image.py"]

SCALED = 921_600        # eight clocks per bit: a six-second timeout takes a fraction of a second to simulate
RULES = ["examples", "commands", "guesses", "errors", "quiet", "timeouts", "positions", "old_frames", "busy", "known_gaps", "texts", "scale_error"]
# name: (parameters, groups, extra arguments)
CONFIGS = {
    "scaled4": ({"CLK_HZ": SCALED, "MAX_COUNT": 4, "VOCAB": 8192}, [*RULES, "differential", "original", "clean", "faults", "in_a_row"], ["--texts", "15", "--streams", "150"]),
    "scaled1": ({"CLK_HZ": SCALED, "MAX_COUNT": 1, "VOCAB": 8192}, ["commands", "guesses", "errors", "quiet", "timeouts", "positions", "old_frames", "texts", "scale_error", "differential", "clean", "faults"], ["--texts", "4", "--streams", "20"]),
    "scaled2": ({"CLK_HZ": SCALED, "MAX_COUNT": 2, "VOCAB": 8192}, ["commands", "guesses", "errors", "quiet", "timeouts", "positions", "old_frames", "texts", "scale_error", "differential", "clean", "faults"], ["--texts", "4", "--streams", "20"]),
    "scaled3": ({"CLK_HZ": SCALED, "MAX_COUNT": 3, "VOCAB": 8192}, ["commands", "guesses", "errors", "quiet", "timeouts", "positions", "old_frames", "texts", "scale_error", "differential", "clean", "faults"], ["--texts", "4", "--streams", "20"]),
    "engine260k": ({"CLK_HZ": SCALED, "MAX_COUNT": 4, "VOCAB": 512}, ["old_frames", "engine"], ["--texts", "12"]),
    "real50mhz": ({"CLK_HZ": 50_000_000, "MAX_COUNT": 4, "VOCAB": 8192}, ["examples", "real_time"], []),
}
MUTANTS = {
    1: "CRC starts at 0000", 2: "CRC polynomial 8005", 3: "CRC result ignored", 4: "CRC leaves out the first byte", 5: "reply tag not copied",
    6: "a right guess counts after a wrong one", 7: "next is the choice after the given tokens, whatever was accepted",
    8: "next position never lowered", 9: "no discard after an unknown byte", 10: "T and S allowed during an M text",
    11: "quiet time 5 ms", 12: "quiet time not restarted by bytes", 13: "no pass limit", 14: "token bytes swapped",
    15: "03 checked before 01 and 02", 16: "given above count allowed", 17: "context check ignores count", 18: "decoder not reset after the pass limit",
    19: "next position counts rejected guesses", 20: "X does not allow T again", 21: "listens before the reply's last byte is out",
    22: "half a frame is kept forever", 23: "next position not set when a pass starts", 24: "a missing result goes unnoticed",
    25: "reply CRC low byte first", 26: "cycle count one too high", 27: "only the first token checked against the vocabulary",
    28: "error 07 sent without waiting for quiet", 29: "T sets the next position even when it repeats an older one", 30: "SPI input inverted", 31: "given 0 allowed",
    32: "a line held low counts as quiet", 33: "a frame of another text accepted", 34: "a text goes on after X or T", 35: "a KV scale that does not fit goes unreported",
}
MUTANT_GROUPS = [*RULES, "differential", "original", "clean"]       # "faults" takes minutes, so it runs only if these find nothing


def environment() -> dict[str, str]:
    env = dict(os.environ)
    if os.name == "nt":
        env.setdefault("VERILATOR_ROOT", (find_tool("UTPU_VERILATOR", "verilator_bin", "verilator").parent.parent / "share" / "verilator").as_posix())
        env["TMP"] = env["TEMP"] = tempfile.gettempdir()    # the compiler cannot use a POSIX path left by an MSYS shell
    return env


def build(name: str, parameters: dict[str, int], defines: tuple[str, ...] = ()) -> Path:
    libraries = [ROOT / "build/engine" / f"lib{lib}.a" for lib in ("utpu_host", "utpu")]
    for library in libraries:
        if not library.exists():
            raise SystemExit(f"{library} is missing: build the engine first")
    verilator = find_tool("UTPU_VERILATOR", *(("verilator_bin", "verilator") if os.name == "nt" else ("verilator", "verilator_bin")))
    parameters = {"MAX_SEQ": 128, **parameters}
    work = BUILD / name
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    flags = ["-std=gnu++20", "-DVL_TIME_CONTEXT", f"-I{(ROOT / 'engine/src').as_posix()}", f"-I{(ROOT / 'engine/include').as_posix()}",
             *[f"-DTB_{k}={v}" for k, v in parameters.items()]]
    command = [str(verilator), "--cc", "--exe", "--build", "-Wno-fatal", "-O3", "--x-assign", "fast", "--x-initial", "fast", "-j", "3", "--top-module", "board2_tb", "--Mdir", (work / "obj").as_posix(),
               "-MAKEFLAGS", "OPT_FAST=-O2 OPT_SLOW=-O1 OPT_GLOBAL=-O2", "-CFLAGS", " ".join(flags),
               "-LDFLAGS", " ".join(lib.as_posix() for lib in libraries) + (" -static" if os.name == "nt" else " -pthread"),
               *[f"-G{k}={v}" for k, v in parameters.items()], *[f"-D{d}" for d in defines],
               *[p.as_posix() for p in (*OLD_RTL, *RTL, SIM / "board2_tb.sv", SIM / "board2_test.cpp")], "-o", "board2-test" + (".exe" if os.name == "nt" else "")]
    built = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, env=environment())
    (work / "build.log").write_text(built.stdout + built.stderr, encoding="utf-8")
    if built.returncode:
        raise SystemExit(f"{name}: the build failed\n" + (built.stdout + built.stderr)[-3000:])
    return work / "obj" / ("board2-test" + (".exe" if os.name == "nt" else ""))


def bundle() -> Path:
    path = BUILD / "260k_kv8.utpu"
    if not path.exists():
        from bundle import bundle_bytes, load_export
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bundle_bytes(load_export("260k"), 8, 128))
    return path


def run(exe: Path, groups: list[str], extra: list[str], log: Path, timeout: int = 10800) -> dict:
    began = time.time()
    log.parent.mkdir(parents=True, exist_ok=True)
    try:
        with log.open("w", encoding="utf-8") as file:       # straight to the file, so that a long run can be watched
            done = subprocess.run([str(exe), ",".join(groups), *extra], cwd=ROOT, stdout=file, stderr=subprocess.STDOUT, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "groups": {}, "campaigns": [], "failures": [f"no result after {timeout} s"]}
    except OSError as problem:      # Windows Smart App Control refuses some freshly built, unsigned programs
        if getattr(problem, "winerror", None) != 4551:      # anything else is a real failure
            raise
        return {"status": "blocked", "groups": {}, "campaigns": [], "failures": [str(problem)]}
    text = log.read_text(encoding="utf-8", errors="replace")
    result: dict = {"status": "pass" if done.returncode == 0 else "fail" if done.returncode == 1 else "error", **parse(text), "seconds": round(time.time() - began, 1)}
    if result["status"] == "error":
        result["failures"].append(text[-500:])
    elif sorted(result["groups"]) != sorted(groups):
        result["status"] = "fail"
        result["failures"].append("not every group ran")
    return result


def parse(text: str) -> dict:
    return {"groups": {m[1]: {"checks": int(m[2]), "failures": int(m[3])} for m in re.finditer(r"^GROUP (\w+) checks=(\d+) failures=(\d+)", text, re.M)},
                    "campaigns": [{"name": m[1], **{k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", m[2])}} for m in re.finditer(r'^CAMPAIGN name="([^"]+)" (.*)$', text, re.M)],
                    "notes": re.findall(r"^INFO (.*)$", text, re.M), "failures": re.findall(r"^FAIL (.*)$", text, re.M)}


def run_mutants(numbers: list[int], long: bool = False) -> dict:
    exe = build("mutants", {"CLK_HZ": SCALED, "MAX_COUNT": 4, "VOCAB": 8192}, ("BATCH_MUTANTS",))
    extra = ["--texts", "4", "--streams", "15"]
    log = BUILD / "mutants"
    # Without a fault this is the same controller as in scaled4. `long` gives it the same amount of work.
    clean = run(exe, [*MUTANT_GROUPS, "faults"] if long else MUTANT_GROUPS, ["--texts", "15", "--streams", "150"] if long else extra, log / "none.log")
    if clean["status"] != "pass":
        return {"status": clean["status"], "problem": "the tests fail without a fault", "failures": clean["failures"]}
    out: dict = {"status": "pass", "without_a_fault": clean, "faults": {}}
    for n in numbers:
        caught, other, first = [], [], None
        for group in (*MUTANT_GROUPS, "faults"):     # one run per group, so a hang or a crash in one does not hide the others
            if group == "faults" and caught:
                break
            r = run(exe, [group], [*extra, f"+mutant={n}"], log / f"{n}_{group}.log", timeout=1800 if group == "faults" else 300)
            if r["status"] == "blocked":
                return {"status": "blocked", "failures": r["failures"]}
            if r["status"] in ("timeout", "error"):
                other.append(f"{group}: {r['status']}")
            elif r["status"] == "fail":     # only a failed check counts: a crash or a slow PC is not a detection
                caught.append(group)
                first = first or (r["failures"] or [r["status"]])[0]
        out["faults"][str(n)] = {"fault": MUTANTS[n], "caught_by": caught, "first_message": first, **({"no_verdict": other} if other else {})}
        if not caught:
            out["status"] = "fail"
        print(f"fault {n:2} {'caught by ' + ', '.join(caught) if caught else 'NOT CAUGHT'}: {MUTANTS[n]}", flush=True)
    return out


def area() -> dict:
    """Yosys numbers for a 7-series part. They are not Vivado's, but both controllers are measured the same way."""
    yosys = find_tool("UTPU_YOSYS", "yosys")
    out = {"tool": version_line(str(yosys), "-V"), "note": "estimate: Yosys synth_xilinx, not Vivado. Without the UART. Read with slang (part of YoWASP Yosys: set UTPU_YOSYS). State machines keep their encoding, because this Yosys crashes when it recodes them."}
    jobs = {"board_ctrl (today)": ([OLD_RTL[2]], "board_ctrl", {"VOCAB": 8192, "MAX_SEQ": 128})}
    jobs |= {f"batch_ctrl, {n} per pass": ([RTL[0]], "batch_ctrl", {"MAX_COUNT": n}) for n in (1, 2, 3, 4)}
    BUILD.mkdir(parents=True, exist_ok=True)
    for name, (sources, top, parameters) in jobs.items():
        slug = re.sub(r"[^a-z0-9]+", "_", name).strip("_")
        here = f"build/board2/area/{slug}"          # the WebAssembly build only sees the current directory
        work = ROOT / here
        work.mkdir(parents=True, exist_ok=True)
        (work / "stat.txt").unlink(missing_ok=True)
        sets = " ".join(f"-G {k}={v}" for k, v in parameters.items())
        (work / "run.ys").write_text(f"""read_slang --threads 1 --allow-use-before-declare --relax-enum-conversions {sets} --top {top} {' '.join(p.relative_to(ROOT).as_posix() for p in sources)}
proc
setattr -set fsm_encoding "none" w:*
synth_xilinx -family xc7 -top {top}
tee -o {here}/stat.txt stat -tech xilinx
""", encoding="utf-8")
        done = subprocess.run([str(yosys), "-q", "-l", f"{here}/yosys.log", "-s", f"{here}/run.ys"], cwd=ROOT, capture_output=True, text=True,
                              env=environment() | {"PYTHONDONTWRITEBYTECODE": "1"})
        if done.returncode or not (work / "stat.txt").exists():
            return {"tool": out["tool"], "problem": f"Yosys did not finish {name}: {(done.stdout + done.stderr).strip()[-300:]}"}
        cells: dict[str, int] = {}
        for line in (work / "stat.txt").read_text(encoding="utf-8").splitlines():       # the column order differs between Yosys versions
            cell, number = re.search(r"\b(LUT[1-6]|FD[RSCP]E|MUXF[78]|CARRY4|RAM\w+)\b", line), re.search(r"(?<!\S)(\d+)(?!\S)", line)
            if cell and number:
                cells[cell[1]] = cells.get(cell[1], 0) + int(number[1])
        out[name] = {"luts": sum(v for k, v in cells.items() if k.startswith("LUT")), "flip_flops": sum(v for k, v in cells.items() if k.startswith("FD")), "cells": cells}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=tuple(CONFIGS), action="append", help="run just this build (may be repeated)")
    parser.add_argument("--groups", help="with --only: run just these test groups, separated by commas")
    parser.add_argument("--texts", type=int, help="texts per kind of fault, instead of each build's own number")
    parser.add_argument("--mutants", nargs="*", type=int, metavar="N", help="plant faults: all of them, or the ones listed")
    parser.add_argument("--long", action="store_true", help="with --mutants: first run all of scaled4's tests in the same program without a fault")
    parser.add_argument("--area", action="store_true")
    parser.add_argument("--combine", nargs="+", type=Path, metavar="FILE", help="add the results of other runs of exactly these sources (from another folder)")
    parser.add_argument("--output", type=Path, default=BUILD / "results.json")
    args = parser.parse_args()
    everything = not (args.only or args.mutants is not None or args.area or args.combine)

    result: dict = {"status": "pass", "simulated": "RTL in Verilator with a stand-in decoder. No board, no Vivado.", "sources": {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in (*RTL, *OLD_RTL, SIM / "board2_tb.sv", SIM / "rtl_board.hpp", SIM / "serial_line.hpp", SIM / "board2_test.cpp", *INPUTS)}}
    try:        # results for exactly these sources are kept, so that builds can be run one by one
        saved = json.loads(args.output.read_text(encoding="utf-8"))
        if saved["sources"] == result["sources"]:
            result |= {k: saved[k] for k in ("builds", "planted_faults", "area_estimate") if k in saved}
    except (OSError, ValueError, KeyError):
        pass
    for path in args.combine or ():
        other = json.loads(path.read_text(encoding="utf-8"))
        if other["sources"] != result["sources"]:
            raise SystemExit(f"{path} belongs to other sources")
        result.setdefault("builds", {}).update(other.get("builds", {}))
        result |= {k: other[k] for k in ("planted_faults", "area_estimate") if k in other}
    result["verilator"] = version_line(str(find_tool("UTPU_VERILATOR", *(("verilator_bin", "verilator") if os.name == "nt" else ("verilator", "verilator_bin")))), "--version")
    for name in args.only or (CONFIGS if everything else ()):
        parameters, groups, extra = CONFIGS[name]
        extra = [*extra, *(["--texts", str(args.texts)] if args.texts else []), *(["--bundle", str(bundle())] if "engine" in groups else [])]
        r = run(build(name, parameters), args.groups.split(",") if args.groups else groups, extra, BUILD / name / "run.log")
        builds = result.setdefault("builds", {})
        if r["status"] != "blocked" or name not in builds:      # a refused start says nothing about these sources
            builds[name] = {"parameters": parameters, **r} | ({"shortened": True} if args.groups or args.texts else {})
        texts, wrong, stopped = (sum(c[k] for c in r["campaigns"]) for k in ("texts", "wrong", "stopped"))
        print(f"{name}: {r['status']}, {sum(g['checks'] for g in r['groups'].values())} checks, {texts} texts ({wrong} wrong, {stopped} stopped with an error), {r.get('seconds')} s", flush=True)
        for f in r["failures"]:
            print("  " + f)
    if everything or args.mutants is not None:
        planted = run_mutants(args.mutants or list(MUTANTS), args.long)
        if planted["status"] != "blocked" or "planted_faults" not in result:
            result["planted_faults"] = planted
        if planted["status"] != "pass":
            print(json.dumps(planted.get("failures", "a planted fault was not caught")))
    if args.area or (everything and shutil.which("yosys")):
        result["area_estimate"] = area()
        for k, v in result["area_estimate"].items():
            if isinstance(v, dict):
                print(f"{k}: {v['luts']} LUTs, {v['flip_flops']} flip-flops (Yosys estimate)")
    unconfirmed = [name for name, b in result.get("builds", {}).items() if b["status"] == "blocked"]
    result["unconfirmed"] = [f"Windows Smart App Control refused to start these builds: {', '.join(unconfirmed)}. planted_faults.without_a_fault is the scaled4 "
                             "controller with the fault switches built in and none selected."] if unconfirmed else []
    states = [b["status"] for b in result.get("builds", {}).values()] + [result[k]["status"] for k in ("planted_faults",) if k in result]
    result["status"] = "pass" if all(s == "pass" for s in states) else "blocked" if all(s in ("pass", "blocked") for s in states) else "fail"
    if result["status"] == "pass" and any("shortened" in b for b in result.get("builds", {}).values()):
        result["status"] = "shortened"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result["status"])
    return 0 if result["status"] in ("pass", "shortened") else 1


if __name__ == "__main__":
    sys.exit(main())
