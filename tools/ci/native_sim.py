"""Run a decode runner with the simulators installed on this machine (Linux, or Windows with MSYS2).

tools/decode/sim.py expects Icarus at C:\\iverilog and Verilator inside WSL. It is also hashed into the provenance of
every committed artifact, so editing it marks results stale that need Vivado to regenerate. This wrapper replaces the
simulator launch from outside and leaves sim.py, the testbenches and the scoreboards untouched.

    python tools/ci/native_sim.py [--sim verilator|icarus] tools/decode/run_decode_rtl.py --model 260k --output build/ci/e2e.json

Tools are found on PATH, or through UTPU_VERILATOR and UTPU_IVERILOG. The runner must be given an explicit --output:
the default would overwrite the committed evidence in bench/results.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def find_tool(env: str, *names: str) -> Path:
    """The tool named by the environment variable, else the first of `names` on PATH."""
    explicit = os.environ.get(env)
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise SystemExit(f"{env}={explicit} does not exist")
        return path
    for name in names:
        hit = shutil.which(name)
        if hit:
            return Path(hit)
    raise SystemExit(f"{names[0]} not found: put it on PATH or set {env}")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def version_line(*command: str) -> str:
    result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    text = (result.stdout or result.stderr).strip()
    if not text:
        raise SystemExit(f"{command[0]} did not report a version (exit {result.returncode})")
    return text.splitlines()[0]


def patch_verilator(sim) -> None:
    # verilator_bin is the compiler itself; plain `verilator` is a Perl launcher that Windows cannot execute directly.
    names = ("verilator_bin", "verilator") if os.name == "nt" else ("verilator", "verilator_bin")
    verilator = find_tool("UTPU_VERILATOR", *names)
    if os.name == "nt" and "VERILATOR_ROOT" not in os.environ:
        # the MSYS2 build has the POSIX path /ucrt64/share/verilator compiled in, which means nothing outside its shell
        os.environ["VERILATOR_ROOT"] = (verilator.parent.parent / "share" / "verilator").as_posix()

    def run_verilator(sources, top, tb, plusargs, defines, timeout, compile_timeout):
        tag = Path(tb).stem + ("_" + "_".join(defines) if defines else "")
        obj = sim.BUILD / f"{tag}_native_obj"
        shutil.rmtree(obj, ignore_errors=True)
        command = [str(verilator), "--binary", "--timing", "-Wno-fatal", "-j", "0", "--top-module", top,
                   "--Mdir", obj.as_posix(),
                   "-MAKEFLAGS", "OPT_FAST=-O2 OPT_SLOW=-O1 OPT_GLOBAL=-O2", *[f"-D{d}" for d in defines],
                   *[Path(s).resolve().as_posix() for s in sources], Path(tb).resolve().as_posix()]
        built = subprocess.run(command, cwd=sim.ROOT, capture_output=True, text=True, timeout=compile_timeout)
        log = built.stdout + built.stderr
        (sim.BUILD / f"{tag}_native_compile.log").write_text(log, encoding="utf-8")
        if built.returncode:
            print(log[-4000:], file=sys.stderr)
            raise subprocess.CalledProcessError(built.returncode, command, output=built.stdout, stderr=built.stderr)
        exe = obj / (f"V{top}.exe" if os.name == "nt" else f"V{top}")
        try:
            run = subprocess.run([str(exe), *map(str, plusargs)], cwd=sim.ROOT, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            return sim.TIMEOUT_RC, sim._text(exc.stdout) + f"\nTIMEOUT wall-clock {timeout}s exceeded\n"
        return run.returncode, run.stdout + run.stderr

    sim.run_verilator = run_verilator
    identity = {"name": "verilator", "version": version_line(str(verilator), "--version"),
                "executable": verilator.name, "executable_sha256": sha256(verilator), "compiler_sha256": sha256(verilator)}
    sim.simulator_identity = lambda: identity


def patch_icarus(sim) -> None:
    iverilog = find_tool("UTPU_IVERILOG", "iverilog")
    vvp = iverilog.with_name("vvp.exe" if os.name == "nt" else "vvp")
    if not vvp.is_file():
        raise SystemExit(f"vvp not found next to {iverilog}")
    sim.IVERILOG, sim.VVP = iverilog, vvp
    identity = {"name": "icarus", "version": version_line(str(vvp), "-V"), "executable": vvp.name,
                "executable_sha256": sha256(vvp), "compiler_sha256": sha256(iverilog)}
    sim.simulator_identity = lambda: identity


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sim", choices=("verilator", "icarus"), default="verilator")
    parser.add_argument("runner", help="decode runner to execute, for example tools/decode/run_decode_rtl.py")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="arguments for the runner, including --output")
    options = parser.parse_args()

    runner = Path(options.runner).resolve()
    if not runner.is_file():
        parser.error(f"runner does not exist: {options.runner}")
    output = next((a.split("=", 1)[1] if "=" in a else options.args[i + 1:i + 2] for i, a in enumerate(options.args)
                   if a == "--output" or a.startswith("--output=")), None)
    if not output:
        parser.error("pass --output to the runner, so committed evidence in bench/results is not overwritten")
    target = Path(output if isinstance(output, str) else output[0]).resolve()
    if (ROOT / "bench" / "results") in target.parents:
        parser.error("--output must be outside bench/results")

    # sim.py reads UTPU_SIM and sys.argv when imported, so both are set first.
    os.environ["UTPU_SIM"] = options.sim
    sys.argv = [str(runner), *options.args]
    sys.path.insert(0, str(ROOT / "tools" / "decode"))
    import sim
    sim.BUILD.mkdir(parents=True, exist_ok=True)    # runners write their memory images here before sim.py creates it
    (patch_verilator if options.sim == "verilator" else patch_icarus)(sim)
    import provenance           # imported after the patch: it binds simulator_identity by name
    if options.sim == "icarus":
        provenance.IVERILOG = sim.IVERILOG
    runpy.run_path(str(runner), run_name="__main__")


if __name__ == "__main__":
    main()
