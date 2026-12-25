"""The fast vector units (rtl/decode2/*_fast.sv) must return exactly what the originals return, and the checks must notice planted faults."""
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools" / "vec2"), str(ROOT / "tools" / "ci")]
import check  # noqa: E402

LUTS = ROOT / "rtl/decode/luts/exp_q15.mem"
RESULT = ROOT / "bench/results/vec2.json"
HAVE_VERILATOR = bool(os.environ.get("UTPU_VERILATOR") or shutil.which("verilator_bin") or shutil.which("verilator"))
REQUIRED = os.environ.get("UTPU_REQUIRE_SIMULATION") == "1"     # set in CI: a simulation that cannot run is then a failure, not a skip
simulated = pytest.mark.skipif(not REQUIRED and (not HAVE_VERILATOR or not LUTS.exists()), reason="needs Verilator and tools/decode/gen_luts.py")


def compared(exe, seeds, operations):
    try:
        return check.compare(exe, seeds, operations)
    except check.Blocked as error:
        assert not REQUIRED, error
        pytest.skip(f"not confirmed: {error}")


@simulated
@pytest.mark.parametrize("unit,config", [(u, c) for u, configs in check.CONFIGS.items() for c in configs])
def test_same_results_in_fewer_cycles(unit, config):
    exe = check.build(unit, config)
    outcome = compared(exe, range(11, 13), check.CONFIGS[unit][config][1])
    assert outcome["values"] > 0 and outcome["mismatches"] == 0, outcome
    saved = json.loads(RESULT.read_text(encoding="utf-8"))["measured"]["cycles"].get(f"{unit} {config}")
    if saved is not None:                                  # some programs could not run on the PC that saved the results
        assert check.cycles(exe) == saved


@simulated
@pytest.mark.parametrize("fault", check.FAULTS)
def test_planted_fault_is_caught(fault):
    unit, config, meaning = check.FAULTS[fault]
    outcome = compared(check.build(unit, config, (fault,)), range(1, 3), check.CONFIGS[unit][config][1])
    assert outcome["mismatches"] > 0, f"nobody noticed that {meaning}"


def test_saved_results_are_complete():
    saved = json.loads(RESULT.read_text(encoding="utf-8"))
    measured = saved["measured"]
    assert saved["status"] == "pass" and not measured["unconfirmed"]
    assert set(measured["compared"]) == {f"{u} {c}" for u, configs in check.CONFIGS.items() for c in configs}
    assert set(measured["faults"]) == set(check.FAULTS) and all(f["caught"] for f in measured["faults"].values())
    assert all(d["status"] == "pass" and d["mismatches"] == 0 for pair in measured["decoder"].values() for d in pair.values())


def test_every_fault_in_the_rtl_is_listed():
    text = "".join(p.read_text(encoding="utf-8") for p in [*(ROOT / "rtl/decode2").glob("*_fast.sv"), ROOT / "rtl/decode2/rne_pipe.sv"])
    planted = {word for line in text.splitlines() if line.startswith(("`ifdef", "`ifndef")) for word in line.split()[1:2]}
    assert planted == set(check.FAULTS)
