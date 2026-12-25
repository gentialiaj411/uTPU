"""Run the whole decoder with the fast vector units in lockstep with the C++ engine and compare every logit.

    python tools/vec2/cosim.py --model 260k                     original and fast decoder, every position
    python tools/vec2/cosim.py --model 15m --steps 20 --only fast

The decoder is a copy of rtl/decode/top_decode.sv, written to build/vec2, in which only the three module names are changed.
So this also shows that the sequencer can drive the fast units as they are. Needs the built C++ engine (build/engine).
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
sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "decode"), str(ROOT / "tools" / "ci"), str(ROOT / "tools" / "engine")]
from bundle import bundle_bytes, load_export  # noqa: E402
from cosim import BOARD_CONTEXT, PROMPT, SOURCES  # noqa: E402
from native_sim import find_tool  # noqa: E402
from pack_decode_image import pack  # noqa: E402

UNITS = {"rmsnorm": "rms", "vec_alu": "va", "attention": "attn"}      # module: instance name in top_decode.sv


def write_top(units: tuple[str, ...], path: Path) -> Path:
    text = (ROOT / "rtl/decode/top_decode.sv").read_text(encoding="utf-8")
    for unit in units:
        text, found = re.subn(rf"^(    {unit})( #\((?:.|\n)*?\) {UNITS[unit]} \()", r"\1_fast\2", text, flags=re.M)
        if found != 1:
            raise RuntimeError(f"expected one instance of {unit} in top_decode.sv, found {found}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def parameters_for(model: str, export: dict, kv_bits: int) -> dict:
    values = pack(export)[1] | {"MAX_SEQ": BOARD_CONTEXT[model], "KV4": int(kv_bits == 4)}
    if model == "15m":
        values |= {"ROPE_CS": '"rtl/decode/luts/rope_cs_q15_h48_p128.mem"', "ROPE_DEPTH": 3072}
    return values


def simulate(model: str, kv_bits: int, units: tuple[str, ...], steps: int, defines: tuple[str, ...] = ()) -> dict:
    export, context = load_export(model), BOARD_CONTEXT[model]
    work = ROOT / "build/vec2" / "_".join(["cosim", model, f"kv{kv_bits}", *units, *defines])
    top = write_top(units, work / "top_decode.sv")
    bundle = work / "model.utpu"
    bundle.write_bytes(bundle_bytes(export, kv_bits, context))
    verilator = find_tool("UTPU_VERILATOR", *(("verilator_bin", "verilator") if os.name == "nt" else ("verilator", "verilator_bin")))
    if os.name == "nt":
        os.environ.setdefault("VERILATOR_ROOT", (verilator.parent.parent / "share" / "verilator").as_posix())
    library = ROOT / "build/engine/libutpu.a"
    command = [str(verilator), "--cc", "--exe", "--build", "-Wno-fatal", "-Wno-lint", "-O3", "-j", "4", "--top-module", "top_decode",
               "--Mdir", (work / "obj").as_posix(), "-MAKEFLAGS", "OPT_FAST=-O2 OPT_SLOW=-O1 OPT_GLOBAL=-O2",
               "-CFLAGS", f"-std=gnu++20 -DVL_TIME_CONTEXT -I{(ROOT / 'engine/src').as_posix()} -I{(ROOT / 'engine/include').as_posix()}",
               "-LDFLAGS", f"{library.as_posix()} {'-static' if os.name == 'nt' else '-pthread'}",
               *[f"-G{k}={v}" for k, v in parameters_for(model, export, kv_bits).items()], *[f"-D{d}" for d in defines],
               *[(ROOT / "rtl/decode" / s).as_posix() for s in SOURCES if s != "top_decode.sv"],
               *[(ROOT / "rtl/vec2" / s).as_posix() for s in ("rne_pipe.sv", "rmsnorm_fast.sv", "vec_alu_fast.sv", "attention_fast.sv")],
               top.as_posix(), (ROOT / "engine/cosim/cosim.cpp").as_posix()]
    built = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    (work / "build.log").write_text(built.stdout + built.stderr, encoding="utf-8")
    if built.returncode:
        raise RuntimeError((built.stdout + built.stderr)[-3000:])
    began = time.time()
    exe = work / "obj" / ("Vtop_decode.exe" if os.name == "nt" else "Vtop_decode")
    try:
        done = subprocess.run([str(exe), str(bundle), str(steps), *map(str, PROMPT[model][:steps])], cwd=ROOT, capture_output=True, text=True)
    except OSError as error:                # Windows Smart App Control refuses some freshly built programs
        if getattr(error, "winerror", None) != 4551:
            raise
        return {"status": "blocked", "fast_units": list(units), "steps": 0, "logits_compared": 0, "mismatches": None, "cycles_by_position": [], "output": str(error)}
    (work / "run.log").write_text(done.stdout + done.stderr, encoding="utf-8")
    cycles = [int(c) for c in re.findall(r"^STEP .*cycles=(\d+)$", done.stdout, re.M)]
    summary = re.search(r"^SUMMARY steps=\d+ mismatches=(\d+)", done.stdout, re.M)
    vocab = parameters_for(model, export, kv_bits)["VOCAB"]
    passed = done.returncode == 0 and summary is not None and int(summary[1]) == 0 and len(cycles) == steps
    return {"status": "pass" if passed else "fail", "fast_units": list(units), "steps": len(cycles), "logits_compared": len(cycles) * vocab,
            "mismatches": int(summary[1]) if summary else None, "cycles_by_position": cycles, "seconds": round(time.time() - began, 1),
            **({} if passed else {"output": (done.stdout + done.stderr)[-1500:]})}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=tuple(BOARD_CONTEXT), default="260k")
    parser.add_argument("--kv-bits", type=int, choices=(4, 8), default=4)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--only", choices=("original", "fast"))
    parser.add_argument("--define", action="append", default=[])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    steps = args.steps or BOARD_CONTEXT[args.model]
    result = {"model": args.model, "kv_bits": args.kv_bits, "stream": "ideal, one byte per cycle"}
    for name, units in (("original", ()), ("fast", tuple(UNITS))):
        if args.only in (None, name):
            result[name] = simulate(args.model, args.kv_bits, units, steps, tuple(args.define) if units else ())
            shown = {k: v for k, v in result[name].items() if k != "cycles_by_position"}
            print(name, json.dumps(shown), "mean cycles", sum(result[name]["cycles_by_position"]) // max(1, result[name]["steps"]), flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result) + "\n", encoding="utf-8")
    return int(any(result[k]["status"] != "pass" for k in ("original", "fast") if k in result))


if __name__ == "__main__":
    sys.exit(main())
