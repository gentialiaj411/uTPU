"""Compare the fast vector units of rtl/decode2 (*_fast.sv) with the originals next to them: same results, fewer cycles.

    python tools/vec2/check.py                    random and extreme inputs, then the cycle counts
    python tools/vec2/check.py --faults           also build each planted fault and require that the comparison catches it
    python tools/vec2/check.py --unit rmsnorm --seeds 20 --output build/vec2/check.json

Both units run in one simulation, get the same operations and must return the same values in the same order.
Needs Verilator, a C++ compiler and the lookup tables (python tools/decode/gen_luts.py).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ci"))
from native_sim import find_tool  # noqa: E402

HELPERS = ("rtl/decode2/decode_pkg.sv", "rtl/decode2/seq_mul.sv", "rtl/decode2/mul_pipe.sv", "rtl/decode2/div_const_pipe.sv", "rtl/decode2/rne_pipe.sv")
# unit: {configuration: (parameters, operations per seed)}
CONFIGS = {
    "attention": {
        "260k_kv8": (dict(LAYERS=5, MAX_SEQ=64, KV_HEADS=4, HS=8, CB=8, SB=32), 400),
        "260k_kv4": (dict(LAYERS=5, MAX_SEQ=64, KV_HEADS=4, HS=8, CB=4), 400),
        "15m_kv4": (dict(LAYERS=6, MAX_SEQ=128, KV_HEADS=6, HS=48, CB=4), 250),
        "15m_kv8": (dict(LAYERS=6, MAX_SEQ=128, KV_HEADS=6, HS=48, CB=8, SB=32), 100),
        "hs32_kv4": (dict(LAYERS=3, MAX_SEQ=20, KV_HEADS=2, HS=32, CB=4, SB=32), 200),
    },
    "rmsnorm": {"d64": (dict(MAX_D=64), 400), "d288": (dict(MAX_D=288), 200)},
    "vec_alu": {
        "260k": (dict(ROPE_DEPTH=2048, ROPE_CS='"rtl/decode/luts/rope_cs_q15_h8.mem"'), 3000),
        "15m": (dict(ROPE_DEPTH=3072, ROPE_CS='"rtl/decode/luts/rope_cs_q15_h48_p128.mem"'), 3000),
    },
}
# fault: (unit, configuration, what is broken)
FAULTS = {
    "ATF_MUT_KSCALE": ("attention", "260k_kv4", "a score uses the next position's K scale"),
    "ATF_MUT_USED": ("attention", "260k_kv4", "the block peak counts magnitudes that no code has"),
    "ATF_MUT_LARGEST": ("attention", "260k_kv4", "code -8 is treated as 0"),
    "ATF_MUT_CLAMP": ("attention", "hs32_kv4", "a positive code of 128 is not clamped to 127"),
    "ATF_MUT_BANK": ("attention", "260k_kv4", "the product table has no second half, so the next position overwrites it"),
    "ATF_MUT_SCALE_SIGN": ("attention", "hs32_kv4", "the sign of the V scale is ignored"),
    "ATF_MUT_FIRST": ("attention", "260k_kv8", "the sums are not cleared for the second block"),
    "ATF_MUT_RAW": ("attention", "260k_kv8", "the result is not cleared for the next head"),
    "ATF_MUT_DRAIN": ("attention", "260k_kv8", "the peak is read before the last element arrived"),
    "ATF_MUT_RESET": ("attention", "260k_kv8", "a reset leaves work in the pipelines"),
    "ATF_MUT_OUT": ("attention", "260k_kv8", "the lowest output bit is flipped"),
    "ATF_MUT_FLAG_RESET": ("attention", "260k_kv4", "a reset clears the flag of a KV scale that did not fit"),
    "RMSF_MUT_KEEP": ("rmsnorm", "d64", "the weights are overwritten although they should be kept"),
    "RNE_MUT_TIES_UP": ("rmsnorm", "d64", "exact ties round up instead of to even"),
    "RMSF_MUT_SHIFT_SLOT": ("rmsnorm", "d64", "two rounding shifts are exchanged"),
    "RMSF_MUT_GAMMA_LAG": ("rmsnorm", "d64", "an element is multiplied with the next element's weight"),
    "RMSF_MUT_FLUSH": ("rmsnorm", "d64", "the last square is missing from the sum"),
    "RMSF_MUT_MEAN_SIGN": ("rmsnorm", "d64", "the sign of a wrapped sum is lost"),
    "RMSF_MUT_LAST": ("rmsnorm", "d64", "the unit stops one element early"),
    "VAF_MUT_MEET": ("vec_alu", "260k", "two SwiGLU elements six cycles apart use the multiplier at once"),
    "VAF_MUT_H3": ("vec_alu", "260k", "an element is multiplied with the next element's second input"),
    "VAF_MUT_LO_SIGN": ("vec_alu", "260k", "the lower half of a product is read as a signed number"),
    "VAF_MUT_WRAP": ("vec_alu", "260k", "the 64-bit result loses its top bit"),
}


class Blocked(RuntimeError):
    """Windows Smart App Control refused to start a freshly built program."""


def build(unit: str, config: str, defines: tuple[str, ...] = ()) -> Path:
    work = ROOT / "build" / "vec2" / "_".join([unit, config, *defines])
    work.mkdir(parents=True, exist_ok=True)
    names = ("verilator_bin", "verilator") if os.name == "nt" else ("verilator", "verilator_bin")
    verilator = find_tool("UTPU_VERILATOR", *names)
    if os.name == "nt":
        os.environ.setdefault("VERILATOR_ROOT", (verilator.parent.parent / "share" / "verilator").as_posix())
    sources = [*HELPERS, f"rtl/decode2/{unit}.sv", f"rtl/decode2/{unit}_fast.sv", f"tools/vec2/tb/pair_{unit}.sv", f"tools/vec2/tb/{unit}_test.cpp"]
    command = [str(verilator), "--cc", "--exe", "--build", "-Wno-fatal", "-Wno-lint", "-O3", "-j", "3", "--top-module", "pair",
               "--Mdir", (work / "obj").as_posix(), "-MAKEFLAGS", "OPT_FAST=-O1 OPT_SLOW=-O0 OPT_GLOBAL=-O1",
               "-CFLAGS", "-std=gnu++20 -DVL_TIME_CONTEXT", "-LDFLAGS", "-static" if os.name == "nt" else "-pthread",
               *[f"-G{k}={v}" for k, v in CONFIGS[unit][config][0].items()], *[f"-D{d}" for d in defines],
               *[(ROOT / s).as_posix() for s in sources]]
    done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    (work / "build.log").write_text(done.stdout + done.stderr, encoding="utf-8")
    if done.returncode:
        raise RuntimeError(f"{unit} {config} {defines} did not build:\n{(done.stdout + done.stderr)[-3000:]}")
    return work / "obj" / ("Vpair.exe" if os.name == "nt" else "Vpair")


def run(exe: Path, *arguments: object) -> str:
    try:
        done = subprocess.run([str(exe), *map(str, arguments)], cwd=ROOT, capture_output=True, text=True, timeout=1800)
    except OSError as error:
        if getattr(error, "winerror", None) != 4551:      # anything else is a real failure
            raise
        raise Blocked(f"could not start {exe}: {error}") from error
    if done.returncode not in (0, 1):
        raise RuntimeError(f"{exe} {arguments} stopped with {done.returncode}:\n{(done.stdout + done.stderr)[-2000:]}")
    return done.stdout


def compare(exe: Path, seeds: range, operations: int) -> dict:
    total = {"operations": 0, "values": 0, "mismatches": 0}
    first = []
    for seed in seeds:
        text = run(exe, seed, operations)
        found = re.search(r"SUMMARY operations=(\d+) values=(\d+) mismatches=(\d+)", text)
        if not found:
            raise RuntimeError(f"{exe}: no summary\n{text[-2000:]}")
        for key, value in zip(total, found.groups()):
            total[key] += int(value)
        first += re.findall(r"^MISMATCH .*$", text, re.M)[:3 - len(first)] if len(first) < 3 else []
    return total | ({"first": first} if first else {})


def cycles(exe: Path) -> list[dict]:
    rows = [dict(item.split("=") for item in line.split()[1:]) for line in run(exe, "cycles").splitlines() if line.startswith("CYCLES")]
    return [{k: int(v) if v.isdigit() else v for k, v in row.items()} for row in rows]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--unit", choices=tuple(CONFIGS), action="append")
    parser.add_argument("--config", action="append")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--faults", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    units = args.unit or list(CONFIGS)
    result, failed = {"compared": {}, "cycles": {}, "faults": {}, "unconfirmed": {}}, False
    for unit in units:
        for config, (_, operations) in CONFIGS[unit].items():
            if args.config and config not in args.config:
                continue
            began = time.time()
            exe = build(unit, config)
            try:
                outcome = compare(exe, range(1, args.seeds + 1), operations)
            except Blocked as error:
                result["unconfirmed"][f"{unit} {config}"] = str(error)
                print(f"{unit} {config}: NOT CONFIRMED, {error}", flush=True)
                continue
            result["compared"][f"{unit} {config}"] = outcome
            result["cycles"][f"{unit} {config}"] = cycles(exe)
            failed |= outcome["mismatches"] != 0 or outcome["values"] == 0
            print(f"{unit} {config}: {outcome} in {time.time() - began:.0f} s", flush=True)
    if args.faults:
        for fault, (unit, config, meaning) in FAULTS.items():
            if unit not in units:
                continue
            try:
                outcome = compare(build(unit, config, (fault,)), range(1, 3), CONFIGS[unit][config][1])
            except Blocked as error:
                result["unconfirmed"][fault] = str(error)
                print(f"{fault}: NOT CONFIRMED, {error}", flush=True)
                continue
            caught = outcome["mismatches"] > 0
            result["faults"][fault] = {"unit": unit, "configuration": config, "broken": meaning, "caught": caught, "mismatches": outcome["mismatches"]}
            failed |= not caught
            print(f"{fault}: {'caught' if caught else 'NOT CAUGHT'} ({outcome['mismatches']} of {outcome['operations']} operations)", flush=True)
    result["status"] = "fail" if failed else "incomplete" if result["unconfirmed"] else "pass"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(result["status"])
    return 1 if failed else 3 if result["unconfirmed"] else 0


if __name__ == "__main__":
    sys.exit(main())
