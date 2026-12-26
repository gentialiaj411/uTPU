"""The joined design (rtl/board2/joined_core.sv): its defaults, the Vivado script's order of steps, the whole system in simulation, saved results."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "board2")]
SCRIPT = ROOT / "tools/board2/vivado_build.tcl"
CORE = ROOT / "rtl/board2/joined_core.sv"
SAVED = ROOT / "bench/results/system_sim.json"
REQUIRED = os.environ.get("UTPU_REQUIRE_SIMULATION") == "1"
needs_simulator = pytest.mark.skipif(
    not REQUIRED and (not (os.environ.get("UTPU_VERILATOR") or shutil.which("verilator_bin") or shutil.which("verilator")) or not (ROOT / "build/engine/libutpu_host.a").exists()
                      or not (ROOT / "rtl/decode/luts/exp_q15.mem").exists() or not (ROOT / "models/llama2c/stories260K/stories260K.bin").exists()),
    reason="needs Verilator, the built engine, the lookup tables and the 260K model")


def defaults(text):
    return dict(re.findall(r"\b([A-Z][A-Z0-9_]*)\s*=\s*([^,\s)]+)", text.split("module joined_core #(")[1].split(") (")[0]))


def test_defaults_are_the_packed_model():
    """A wrong constant here would only show as a wrong text on the board: the simulations set every parameter themselves."""
    pytest.importorskip("numpy")
    try:
        import system
        _, wanted = system.rtl_parameters(system.load_export("15m", system.KEEP), "15m", 4)
    except FileNotFoundError as error:
        pytest.skip(f"needs the 15M model: {error}")
    have = defaults(CORE.read_text(encoding="utf-8"))
    assert {k: have.get(k) for k in wanted} == {k: str(v) for k, v in wanted.items()}


# Stand-ins for Vivado's commands. What each variant does is set by `fate`: name -> place, setup or good.
MOCK = r"""
set log {}
set round 0
proc note {args} { lappend ::log $args }
foreach c {read_verilog read_xdc opt_design phys_opt_design route_design write_checkpoint report_utilization report_timing_summary report_timing
           check_timing report_methodology report_cdc report_drc write_cfgmem set_property create_project close_project} { proc $c {args} "note $c {*}\$args" }
proc synth_design {args} { incr ::round; note synth_design {*}$args; if {[fate] eq "rtl"} { error "module not found" } }
proc fate {} { return [lindex $::fates [expr {$::round - 1}]] }
proc place_design {} { if {[fate] eq "place"} { error "Placer could not fit the design\nmore text" } }
proc get_ports {x} { return $x }
proc get_timing_paths {args} { return p }
proc get_property {what of} { return [expr {[fate] eq "setup" ? -0.4 : 0.3}] }
proc get_drc_violations {args} { return [expr {[fate] eq "drc" ? "NSTD-1" : ""}] }
proc current_design {} { return d }
proc write_bitstream {args} { note write_bitstream {*}$args; close [open [lindex $args end] w] }
rename file real_file
proc file {what args} { if {$what eq "exists"} { return 1 }; if {$what eq "size" && [string match *image.bin [lindex $args 0]]} { return 6981696 }; return [real_file $what {*}$args] }
"""


@pytest.mark.parametrize("fates,first,built,count", [
    ("good", "", "t4_fifo16k", 1), ("place good", "", "t4_fifo4k", 2), ("place setup drc good", "", "t2_fifo4k", 4), ("place place place place place", "", None, 5), ("good", "3", "t3_fifo4k", 1)])
def test_vivado_script_falls_back_in_order(tmp_path, fates, first, built, count):
    """Vivado has never run this script. This only shows that the script itself is valid Tcl and takes the steps in the intended order."""
    tclsh = shutil.which("tclsh") or shutil.which("tclsh8.6")
    if not tclsh:
        pytest.skip("needs tclsh")
    run = tmp_path / "run.tcl"
    run.write_text(MOCK + f"set fates {{{fates}}}\nset argv {{{first}}}\nset code [catch {{source {{{SCRIPT.as_posix()}}}}} message]\nputs \"RESULT $code $message\"\nforeach l $log {{ puts \"LOG $l\" }}\n", encoding="utf-8")
    out = subprocess.run([tclsh, str(run)], cwd=tmp_path, capture_output=True, text=True).stdout
    assert out.count("LOG synth_design") == count, out
    assert (tmp_path / "build/joined" / str(built) / "joined.bit").exists() == bool(built), out
    assert ("RESULT 1 no variant" in out) == (built is None), out
    if built:
        tokens, fifo = re.match(r"t(\d)_fifo(\d+)k", built).groups()
        assert f"TOKENS={tokens} -generic FIFO_DEPTH={int(fifo) * 1024}" in out.split("LOG synth_design")[-1]


def test_vivado_script_stops_at_an_error_no_smaller_design_can_cure(tmp_path):
    tclsh = shutil.which("tclsh") or shutil.which("tclsh8.6")
    if not tclsh:
        pytest.skip("needs tclsh")
    for change, message in (("set fates {rtl good}", "module not found"), ('rename file f2; proc file {what args} { if {[string match *exp_q15.mem [lindex $args 0]]} { return 0 }; return [f2 $what {*}$args] }', "exp_q15.mem is missing")):
        run = tmp_path / "run.tcl"
        run.write_text(MOCK + f"set argv {{}}\nset fates {{good}}\n{change}\ncatch {{source {{{SCRIPT.as_posix()}}}}} message\nputs \"RESULT $message\"\nputs \"ROUNDS $round\"\n", encoding="utf-8")
        out = subprocess.run([tclsh, str(run)], cwd=tmp_path, capture_output=True, text=True).stdout
        assert message in out and "ROUNDS 2" not in out, out


def test_flash_setup_knows_this_build():
    done = subprocess.run([sys.executable, str(ROOT / "tools/board2/board_host.py"), "selftest"], capture_output=True, text=True)
    assert done.returncode == 0 and "selftest ok" in done.stdout, done.stdout + done.stderr


def test_vivado_script_reads_the_simulated_files():
    listed = set(re.findall(r"rtl/\S+\.sv", SCRIPT.read_text(encoding="utf-8").split("set sources {")[1].split("}")[0]))
    import system
    simulated = {p.relative_to(ROOT).as_posix() for p in system.RTL}
    assert listed == simulated | {"rtl/board/qspi_pads.sv", "rtl/board2/boolean_batch_top.sv"}       # pads and clock are not simulated
    assert all((ROOT / f).exists() for f in listed)


# The ports of the Xilinx cells the board top uses, so that a tool without them can check it.
STUBS = """
module MMCME2_BASE #(parameter BANDWIDTH = "", real CLKIN1_PERIOD = 0, int DIVCLK_DIVIDE = 1, real CLKFBOUT_MULT_F = 5, real CLKOUT0_DIVIDE_F = 1, parameter STARTUP_WAIT = "")
  (input CLKIN1, CLKFBIN, PWRDWN, RST, output CLKFBOUT, CLKFBOUTB, CLKOUT0, CLKOUT0B, CLKOUT1, CLKOUT1B, CLKOUT2, CLKOUT2B, CLKOUT3, CLKOUT3B, CLKOUT4, CLKOUT5, CLKOUT6, LOCKED); endmodule
module BUFG (input I, output O); endmodule
module IOBUF (output O, inout IO, input I, T); endmodule
module OBUF (input I, output O); endmodule
module STARTUPE2 #(parameter PROG_USR = "", real SIM_CCLK_FREQ = 0)
  (output CFGCLK, CFGMCLK, EOS, PREQ, input CLK, GSR, GTS, KEYCLEARB, PACK, USRCCLKO, USRCCLKTS, USRDONEO, USRDONETS); endmodule
"""


@needs_simulator
@pytest.mark.parametrize("tokens,fifo", [(4, 16384), (4, 4096), (3, 4096), (2, 4096), (1, 4096)])
def test_every_vivado_variant_elaborates(tmp_path, tokens, fifo):
    """No Vivado here, so at least another tool must accept the board top, with every wire connected and of the right width."""
    import system
    stubs = tmp_path / "stubs.sv"
    stubs.write_text(STUBS, encoding="utf-8")
    listed = re.findall(r"rtl/\S+\.sv", SCRIPT.read_text(encoding="utf-8").split("set sources {")[1].split("}")[0])
    verilator = system.find_tool("UTPU_VERILATOR", *(("verilator_bin", "verilator") if os.name == "nt" else ("verilator", "verilator_bin")))
    done = subprocess.run([str(verilator), "--lint-only", "--timing", "-Wno-fatal", "-Wno-lint", "-Wwarn-PINMISSING", "-Wwarn-IMPLICIT", "--top-module", "boolean_batch_top", f"-GTOKENS={tokens}", f"-GFIFO_DEPTH={fifo}",
                           stubs.as_posix(), *listed], cwd=ROOT, capture_output=True, text=True, env=system.environment())
    assert done.returncode == 0, done.stderr[-2000:]
    assert "PINMISSING" not in done.stderr and "IMPLICIT" not in done.stderr, done.stderr[-2000:]


def test_every_connection_fault_is_listed():
    import system
    numbers = {int(n) for n in re.findall(r"`JOIN\((\d+)", CORE.read_text(encoding="utf-8"))}
    assert numbers == set(system.FAULTS)


@needs_simulator
def test_client_writes_right_texts_through_the_whole_system(tmp_path):
    output = tmp_path / "system.json"
    done = subprocess.run([sys.executable, str(ROOT / "tools/board2/system.py"), "--only", "fast_260k", "--texts", "1", "--output", str(output)], cwd=ROOT, capture_output=True, text=True)
    assert output.exists(), done.stdout[-2000:] + done.stderr[-2000:]
    build = json.loads(output.read_text(encoding="utf-8"))["builds"]["fast_260k"]
    if build["status"] == "blocked":
        assert not REQUIRED, build
        pytest.skip("Windows refused to start the freshly built simulation (Smart App Control). Unconfirmed, not passed")
    assert build["status"] == "pass", build
    assert sum(c["texts"] for c in build["campaigns"]) > 0 and all(c["wrong"] == 0 for c in build["campaigns"])


def test_saved_results_belong_to_these_sources():
    import system
    saved = json.loads(SAVED.read_text(encoding="utf-8"))
    assert saved["status"] == "pass" and system.complete(saved)          # nothing shortened, nothing left out
    assert all(b["status"] == "pass" and b["broken_rules"] == 0 for b in saved["builds"].values())
    faults = saved["planted_faults"]["faults"]
    assert set(map(int, faults)) == set(system.FAULTS) and all(f["switched_on"] and f["caught_by"] for f in faults.values())
    now = system.hashes()
    changed = [name for name in {**now, **saved["sources"]} if now.get(name) != saved["sources"].get(name)]
    assert not changed, f"run tools/board2/system.py again: {changed}"


@pytest.mark.parametrize("name,tool", [("vec2", "tools/vec2/summary.py"), ("decode2_speed", "tools/specdec/measured.py"), ("joined_size", "tools/engine/yosys_count.py --save")])
def test_calculated_results_belong_to_these_files(name, tool):
    files = json.loads((ROOT / f"bench/results/{name}.json").read_text(encoding="utf-8"))["made_from"]
    changed = [f for f, digest in files.items() if hashlib.sha256((ROOT / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != digest]
    assert files and not changed, f"run {tool} again: {changed}"
