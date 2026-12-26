"""Rough resource count of the decoder with Yosys, for when Vivado is not available. Synthesis only: no placement, no timing.

    pip install yowasp-yosys        # in its own environment; the plain Yosys package cannot read this SystemVerilog
    python tools/engine/yosys_count.py --yosys path/to/yowasp-yosys --model 15m --rtl rtl/decode2
    python tools/engine/yosys_count.py --yosys path/to/yowasp-yosys --joined                       # with the board link and the flash reader

Trust the differences between two runs more than the numbers: docs/DECODE2.md compares Yosys with Vivado on rtl/decode.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from cosim import BOARD_CONTEXT, EXTRA, ROOT, SOURCES, rtl_parameters
from bundle import load_export

sys.path.insert(0, str(ROOT / "tools" / "ci"))
from made_from import made_from  # noqa: E402

LUTS = {**{f"LUT{n}": 1 for n in range(1, 7)}, "RAM32M": 4, "RAM64M": 4, "RAM32X1D": 2, "RAM64X1D": 2, "RAM128X1D": 4,
        "RAM32X1S": 1, "RAM64X1S": 1, "RAM128X1S": 2, "RAM256X1S": 4, "SRL16E": 1, "SRLC32E": 1}


def count(yosys: str, here: str, read: str, top: str, more: str = "") -> dict:
    """Yosys has no "distributed" style for ROMs, so those are marked as logic. "more" is an extra command before synthesis."""
    work = ROOT / here
    (work / "run.ys").write_text(f"""read_slang --threads 1 --allow-use-before-declare --relax-enum-conversions {read}
setattr -set rom_style "logic" a:rom_style=distributed
{more}
synth_xilinx -family xc7 -top {top}
tee -o {here}/stat.txt stat -tech xilinx
""", encoding="utf-8")
    began = time.time()
    (work / "stat.txt").unlink(missing_ok=True)
    run = subprocess.run([yosys, "-q", "-l", f"{here}/yosys.log", "-s", f"{here}/run.ys"], cwd=ROOT, capture_output=True, text=True)
    if run.returncode or not (work / "stat.txt").exists():
        raise SystemExit("yosys failed: " + (run.stdout + run.stderr)[-600:])
    # With several modules the total comes last.
    cells = {name: int(number) for number, name in re.findall(r"^\s+(\d+)\s+([A-Z][A-Z0-9_]+)$", (work / "stat.txt").read_text(), re.M)}
    return {"lut": sum(LUTS.get(n, 0) * c for n, c in cells.items()), "ff": sum(c for n, c in cells.items() if n.startswith("FD")),
            "dsp": cells.get("DSP48E1", 0), "bram36": cells.get("RAMB36E1", 0) + cells.get("RAMB18E1", 0) / 2, "seconds": round(time.time() - began)}


MADE_FROM = ("rtl/decode2/*.sv", "rtl/board2/*.sv", "rtl/board/uart_*.sv", "rtl/board/qspi_pad_regs.sv")


def report(row: dict, save: Path | None) -> None:
    """Prints a count, and with --save adds it to a file. Counts of other sources in that file are thrown away."""
    print(json.dumps(row))
    if save is None:
        return
    row = {k: v for k, v in row.items() if k != "seconds"}
    old = json.loads(save.read_text(encoding="utf-8")) if save.exists() else {}
    same = lambda r: all(r.get(k) == row.get(k) for k in ("rtl", "model", "parameters", "defines"))       # noqa: E731
    now = made_from(*MADE_FROM)
    rows = [r for r in old.get("rows", []) if not same(r)] if old.get("made_from") == now else []
    save.write_text(json.dumps({"label": LABEL, "chip": {"lut": 32600, "dsp": 120, "bram36": 75}, "rows": [*rows, row], "made_from": now}, indent=1) + "\n", encoding="utf-8")


LABEL = ("Yosys, synthesis only, tools/engine/yosys_count.py. Not Vivado: LUTs can be 20% off, DSPs and flip-flops more. "
         "joined = rtl/board2/joined_core.sv, without clock and pads")


def joined(args) -> None:
    work = ROOT / "build/yosys" / "_".join(["joined", *(item.replace("=", "") for item in args.parameter)])
    work.mkdir(parents=True, exist_ok=True)
    sources = [*(f"rtl/decode2/{n}" for n in (SOURCES[0], *EXTRA, *SOURCES[1:], "qspi_reader.sv")), *(f"rtl/board/{n}.sv" for n in ("uart_rx", "uart_tx", "qspi_pad_regs")),
               *(f"rtl/board2/{n}.sv" for n in ("batch_ctrl", "batch_board_core", "joined_core"))]
    sets = "".join(f"-G {item} " for item in args.parameter)
    # Yosys 0.72 stops with an internal error when it recodes the state machines of the joined design, so they stay as written.
    cells = count(args.yosys, work.relative_to(ROOT).as_posix(), f"{sets}--top joined_core {' '.join(sources)}", "joined_core", 'setattr -set fsm_encoding "none" w:*')
    report({"rtl": "joined", "parameters": args.parameter, **cells}, args.save)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--yosys", default="yowasp-yosys")
    parser.add_argument("--model", choices=tuple(BOARD_CONTEXT), default="15m")
    parser.add_argument("--rtl", type=Path, default=ROOT / "rtl/decode")
    parser.add_argument("--parameter", action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--define", action="append", default=[],
                        help="Verilog define")
    parser.add_argument("--joined", action="store_true", help="count the whole design without clock and pads, rtl/board2/joined_core.sv, with its own parameters")
    parser.add_argument("--save", type=Path, help="add the count to this file, for example bench/results/joined_size.json")
    args = parser.parse_args()
    if args.joined:
        return joined(args)
    values = rtl_parameters(load_export(args.model), args.model, 4)[1] | dict(item.split("=", 1) for item in args.parameter)
    names = set(re.findall(r"\b([A-Z][A-Z0-9_]*)\s*=", (args.rtl / "top_decode.sv").read_text(encoding="utf-8").split(") (")[0]))
    rtl = args.rtl.resolve().relative_to(ROOT).as_posix()      # Yosys runs in the repository: the WebAssembly build sees only that
    sources = [f"{rtl}/{name}" for name in (SOURCES[0], *EXTRA, *SOURCES[1:]) if (args.rtl / name).exists()]
    work = ROOT / "build/yosys" / "_".join([args.rtl.name, args.model, *(item.replace("=", "") for item in args.parameter), *args.define])
    work.mkdir(parents=True, exist_ok=True)
    here = work.relative_to(ROOT).as_posix()
    several = "scratch_ram.sv" in " ".join(sources)      # rtl/decode2: several tokens per pass, one result for each
    width = 16 * int(values.get("TOKENS", 1))
    ports = "clk, rst, start, st_valid, input logic [2:0] count, input logic [%d:0] tokens, input logic [%d:0] pos, input logic [7:0] st_data" % (
        width - 1, BOARD_CONTEXT[args.model].bit_length() - 2)
    extra = ".count, .tokens, .res_valid, .res_token, .res_logit, .logit_slot, .kv_scale_err" if several else ".token(tokens), .token_out(res_token)"
    (work / "top.sv").write_text(f"""module count_top (input logic {ports}, output logic seek_req, st_ready, busy, done, res_valid, logit_valid, kv_scale_err,
    output logic [31:0] seek_addr, output logic [15:0] res_token, logit_idx, output logic [1:0] logit_slot, output logic signed [31:0] res_logit, logit_val);
  top_decode #({", ".join(f".{k}({v})" for k, v in values.items() if k in names)}) dut (.clk, .rst, .start, .pos, .seek_req, .seek_addr,
    .st_valid, .st_data, .st_ready, .busy, .done, .logit_valid, .logit_idx, .logit_val, {extra});
endmodule
""", encoding="utf-8")
    defines = "".join(f"-D {d} " for d in args.define)
    cells = count(args.yosys, here, f"{defines}--top count_top {' '.join(sources)} {here}/top.sv", "count_top")
    report({"rtl": args.rtl.name, "model": args.model, "parameters": args.parameter, "defines": args.define, **cells}, args.save)


if __name__ == "__main__":
    main()
