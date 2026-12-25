"""Estimate LUTs, DSPs and block RAMs of the original and the fast vector units with Yosys, under identical settings.

    python tools/vec2/area.py --yosys PATH/TO/yowasp-yosys --output build/vec2/area.json

Synthesis only: no placement and no timing. Needs the YoWASP build of Yosys, because the plain package cannot read this
SystemVerilog. bench/results/decode_synth_ooc.json has Vivado's numbers for the originals, so the error of the estimate is known
for them. Trust differences more than totals.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HELPERS = ("rtl/decode2/decode_pkg.sv", "rtl/decode2/seq_mul.sv", "rtl/decode2/mul_pipe.sv", "rtl/decode2/div_const_pipe.sv", "rtl/decode2/rne_pipe.sv")
LUTS = {**{f"LUT{n}": 1 for n in range(1, 7)}, "RAM32M": 4, "RAM64M": 4, "RAM32X1D": 2, "RAM64X1D": 2, "RAM128X1D": 4,
        "RAM32X1S": 1, "RAM64X1S": 1, "RAM128X1S": 2, "RAM256X1S": 4, "SRL16E": 1, "SRLC32E": 1}
ATTENTION_15M = dict(LAYERS=6, MAX_SEQ=128, KV_HEADS=6, HS=48, CB=4)
# The parameters top_decode passes. The first shape of each unit is the one Vivado synthesized on its own.
SHAPES = {"attention": {"260k_kv8": {}, "15m_kv4": ATTENTION_15M}, "rmsnorm": {"d512": {}, "d288": dict(MAX_D=288)},
          "vec_alu": {"260k": {}, "15m": dict(ROPE_DEPTH=3072, ROPE_CS='"rtl/decode/luts/rope_cs_q15_h48_p128.mem"')}}


def synthesize(yosys: str, module: str, source: str, name: str, parameters: dict) -> dict:
    work = ROOT / "build/vec2/area" / f"{module}_{name}"
    work.mkdir(parents=True, exist_ok=True)
    here = work.relative_to(ROOT).as_posix()          # the WebAssembly build only sees the current directory
    chosen = " ".join(f"-G {k}={v}" for k, v in parameters.items())
    (work / "run.ys").write_text(f"""read_slang --threads 1 --allow-use-before-declare --relax-enum-conversions {chosen} --top {module} {" ".join(HELPERS)} {source}
setattr -set rom_style "logic" a:rom_style=distributed
synth_xilinx -family xc7 -top {module}
tee -o {here}/stat.txt stat -tech xilinx
""", encoding="utf-8")
    (work / "stat.txt").unlink(missing_ok=True)
    began = time.time()
    run = subprocess.run([yosys, "-q", "-l", f"{here}/yosys.log", "-s", f"{here}/run.ys"], cwd=ROOT, capture_output=True, text=True,
                         env=os.environ | {"PYTHONDONTWRITEBYTECODE": "1"})
    if run.returncode or not (work / "stat.txt").exists():
        raise SystemExit(f"yosys failed on {module} {name}: " + (run.stdout + run.stderr)[-1500:])
    cells = {cell: int(count) for count, cell in re.findall(r"^\s+(\d+)\s+([A-Z][A-Z0-9_]+)$", (work / "stat.txt").read_text(), re.M)}
    return {"lut": sum(LUTS.get(n, 0) * c for n, c in cells.items()), "ff": sum(c for n, c in cells.items() if n.startswith("FD")),
            "dsp": cells.get("DSP48E1", 0), "bram36": cells.get("RAMB36E1", 0) + cells.get("RAMB18E1", 0) / 2,
            "seconds": round(time.time() - began)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--yosys", default="yowasp-yosys")
    parser.add_argument("--unit", choices=tuple(SHAPES), action="append")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    vivado = json.loads((ROOT / "bench/results/decode_synth_ooc.json").read_text(encoding="utf-8"))
    result = {}
    for unit in args.unit or SHAPES:
        for index, (name, parameters) in enumerate(SHAPES[unit].items()):
            row = {"original": synthesize(args.yosys, unit, f"rtl/decode2/{unit}.sv", name, parameters),
                   "fast": synthesize(args.yosys, f"{unit}_fast", f"rtl/decode2/{unit}_fast.sv", name, parameters)}
            row["difference"] = {k: row["fast"][k] - row["original"][k] for k in ("lut", "ff", "dsp", "bram36")}
            if index == 0:
                saved = vivado[unit]
                row["original_in_vivado"] = {"lut": saved["lut"], "ff": saved["ff"], "dsp": saved["dsp"], "bram36": saved["bram36_equiv"]}
            result[f"{unit} {name}"] = row
            print(unit, name, json.dumps(row), flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
