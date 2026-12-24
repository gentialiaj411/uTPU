"""Simulate the RTL decoder in lockstep with the C++ engine, comparing every logit of a greedy decode.

    python tools/engine/cosim.py --model 260k --steps 64

Needs Verilator, a C++ compiler and a built engine (cmake --build build/engine).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "decode"), str(ROOT / "tools" / "ci"), str(ROOT / "tools" / "engine")]
from bundle import bundle_bytes, load_export  # noqa: E402
from native_sim import find_tool  # noqa: E402
from pack_decode_image import pack  # noqa: E402

SOURCES = ("decode_pkg.sv", "seq_mul.sv", "mul_pipe.sv", "div_const_pipe.sv", "gemv_unit.sv", "act_quant.sv",
           "rmsnorm.sv", "vec_alu.sv", "attention.sv", "top_decode.sv")
BOARD_CONTEXT = {"260k": 64, "15m": 128}
PROMPT = {"260k": [1, 403, 260], "15m": [1, 9038, 2501, 263]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=tuple(BOARD_CONTEXT), default="260k")
    parser.add_argument("--kv-bits", type=int, choices=(4, 8), default=4)
    parser.add_argument("--steps", type=int, help="tokens to run (default: the whole context window)")
    parser.add_argument("--define", action="append", default=[], help="Verilog define, e.g. GEMV_MUTATE to plant a fault")
    parser.add_argument("--engine-build", type=Path, default=ROOT / "build" / "engine")
    parser.add_argument("--output", type=Path, help="write a JSON summary here")
    args = parser.parse_args()
    context = BOARD_CONTEXT[args.model]
    steps = args.steps or context
    if not 1 <= steps <= context:
        parser.error(f"--steps must be between 1 and {context}")
    library = args.engine_build / "libutpu.a"
    if not library.exists():
        parser.error(f"{library} is missing: build the engine first")

    export = load_export(args.model)
    parameters = pack(export)[1] | {"MAX_SEQ": context, "KV4": int(args.kv_bits == 4)}
    if args.model == "15m":
        parameters |= {"ROPE_CS": '"rtl/decode/luts/rope_cs_q15_h48_p128.mem"', "ROPE_DEPTH": 3072}
    work = ROOT / "build" / "cosim" / "_".join([args.model, f"kv{args.kv_bits}", *args.define])
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    bundle = work / "model.utpu"
    bundle.write_bytes(bundle_bytes(export, args.kv_bits, context))

    names = ("verilator_bin", "verilator") if os.name == "nt" else ("verilator", "verilator_bin")
    verilator = find_tool("UTPU_VERILATOR", *names)
    if os.name == "nt":
        os.environ.setdefault("VERILATOR_ROOT", (verilator.parent.parent / "share" / "verilator").as_posix())
    static = "-static" if os.name == "nt" else "-pthread"
    command = [str(verilator), "--cc", "--exe", "--build", "-Wno-fatal", "-O3", "-j", "0", "--top-module", "top_decode",
               "--Mdir", (work / "obj").as_posix(), "-MAKEFLAGS", "OPT_FAST=-O2 OPT_SLOW=-O1 OPT_GLOBAL=-O2",
               "-CFLAGS", f"-std=gnu++20 -DVL_TIME_CONTEXT -I{(ROOT / 'engine/src').as_posix()} -I{(ROOT / 'engine/include').as_posix()}",
               "-LDFLAGS", f"{library.resolve().as_posix()} {static}",
               *[f"-G{k}={v}" for k, v in parameters.items()], *[f"-D{d}" for d in args.define],
               *[(ROOT / "rtl/decode" / s).as_posix() for s in SOURCES], (ROOT / "engine/cosim/cosim.cpp").as_posix()]
    built = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    (work / "build.log").write_text(built.stdout + built.stderr, encoding="utf-8")
    if built.returncode:
        print((built.stdout + built.stderr)[-4000:], file=sys.stderr)
        return 2

    began = time.time()
    exe = work / "obj" / ("Vtop_decode.exe" if os.name == "nt" else "Vtop_decode")
    try:
        run = subprocess.run([str(exe), str(bundle), str(steps), *map(str, PROMPT[args.model][:steps])],
                             cwd=ROOT, capture_output=True, text=True)
    except OSError as error:   # Windows Smart App Control refuses some freshly built, unsigned programs
        print(f"cosim: could not start {exe}: {error}", file=sys.stderr)
        return 2
    (work / "run.log").write_text(run.stdout + run.stderr, encoding="utf-8")
    cycles = [int(c) for c in re.findall(r"^STEP .*cycles=(\d+)$", run.stdout, re.M)]
    summary = re.search(r"^SUMMARY steps=(\d+) mismatches=(\d+)", run.stdout, re.M)
    passed = run.returncode == 0 and summary is not None and int(summary[2]) == 0 and len(cycles) == steps
    result = {"status": "pass" if passed else "fail", "model": args.model, "kv_bits": args.kv_bits, "steps": len(cycles),
              "logits_compared": len(cycles) * parameters["VOCAB"], "mismatches": int(summary[2]) if summary else None,
              "cycles_first": cycles[0] if cycles else None, "cycles_last": cycles[-1] if cycles else None,
              "cycles_mean": round(sum(cycles) / len(cycles), 1) if cycles else None, "defines": args.define,
              "seconds": round(time.time() - began, 1)}
    print("\n".join(line for line in (run.stdout + run.stderr).splitlines() if not line.startswith(("STEP", "SUMMARY"))))
    print(json.dumps(result))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
