"""The board side of the several-tokens protocol (rtl/board2) in simulation, and its saved results.

The simulations need Verilator and the built engine. Set UTPU_BOARD2_FULL=1 for every build and every planted fault, as in CI.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "board2")]
import run as board2  # noqa: E402

SAVED = ROOT / "bench/results/board2_sim.json"
FULL = os.environ.get("UTPU_BOARD2_FULL") == "1"
needs_simulator = pytest.mark.skipif(
    not (os.environ.get("UTPU_VERILATOR") or shutil.which("verilator_bin") or shutil.which("verilator")) or not (ROOT / "build/engine/libutpu_host.a").exists(),
    reason="needs Verilator and the built engine")


def simulate(tmp_path, *arguments):
    output = tmp_path / "board2.json"
    done = subprocess.run([sys.executable, str(ROOT / "tools/board2/run.py"), *arguments, "--output", str(output)], cwd=ROOT, capture_output=True, text=True)
    if not output.exists():
        pytest.fail(done.stdout[-2000:] + done.stderr[-2000:])
    result = json.loads(output.read_text(encoding="utf-8"))
    if "blocked" in json.dumps([result["status"], result.get("planted_faults", {}).get("status")]):
        pytest.skip("Windows refused to start the freshly built simulation (Smart App Control). Unconfirmed, not passed")
    return done, result


@needs_simulator
@pytest.mark.parametrize("name", tuple(board2.CONFIGS) if FULL else ("scaled4",))
def test_controller_in_simulation(tmp_path, name):
    if name == "engine260k" and not (ROOT / "models/llama2c/stories260K/stories260K.bin").exists():
        pytest.skip("needs the 260K model")
    done, result = simulate(tmp_path, "--only", name, *([] if FULL else ["--texts", "5"]))
    assert done.returncode == 0, done.stdout
    build = result["builds"][name]
    assert all(g["checks"] > 0 and g["failures"] == 0 for g in build["groups"].values())
    assert all(c["wrong"] == 0 for c in build["campaigns"])


@needs_simulator
@pytest.mark.skipif(not FULL, reason="set UTPU_BOARD2_FULL=1")
def test_every_planted_fault_is_caught(tmp_path):
    done, result = simulate(tmp_path, "--mutants")
    faults = result["planted_faults"]["faults"]
    assert len(faults) == len(board2.MUTANTS)
    assert not [f["fault"] for f in faults.values() if not f["caught_by"]], done.stdout


def test_fault_list_matches_the_rtl():
    import re
    planted = {int(n) for n in re.findall(r"`BUG\((\d+)\)", (ROOT / "rtl/board2/batch_ctrl.sv").read_text(encoding="utf-8"))}
    assert planted == set(board2.MUTANTS)


def test_saved_results_are_current():
    saved = json.loads(SAVED.read_text(encoding="utf-8"))
    for name, digest in saved["sources"].items():
        content = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(content).hexdigest() == digest, f"{name} changed: run tools/board2/run.py --output {SAVED.relative_to(ROOT).as_posix()}"
    assert all(c["wrong"] == 0 for b in saved["builds"].values() for c in b["campaigns"])
    assert len(saved["planted_faults"]["faults"]) == len(board2.MUTANTS) and all(f["caught_by"] for f in saved["planted_faults"]["faults"].values())
