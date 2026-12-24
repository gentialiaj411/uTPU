"""Benchmark the C++ engine on the 15M board model, with the NumPy reference as the baseline.

    python tools/engine/bench.py --output build/engine/bench.json

On a laptop, plug it in and select a performance power mode first: battery saving can cut the results several times over.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "decode"), str(ROOT / "tools" / "engine")]
from bundle import bundle_bytes, load_export  # noqa: E402

CONTEXT = 128


def cpu_name() -> str:
    if sys.platform == "linux":
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor()


def power_state() -> str:
    if sys.platform != "win32":
        return "not recorded"
    import ctypes
    status = (ctypes.c_ubyte * 12)()
    ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status))
    source = {0: "battery", 1: "plugged in"}.get(status[0], "unknown power source")
    scheme = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True).stdout
    return f"{source}, {scheme.split('(', 1)[-1].split(')')[0]} plan"


def numpy_rate(export: dict, tokens: int) -> float:
    from firmware.host.numerics_v2.runq_runtime import RunQIntegerLlama
    runtime = RunQIntegerLlama(export, ROOT / "firmware/host/numerics_v2/luts", kv_bits=4)
    token, began = 1, time.perf_counter()
    for position in range(tokens):
        token = int(runtime.forward(token, position).argmax())
    return tokens / (time.perf_counter() - began)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--numpy-tokens", type=int, default=CONTEXT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    exe = ROOT / "build" / "engine" / ("utpu-bench.exe" if os.name == "nt" else "utpu-bench")
    export = load_export("15m")
    bundle = ROOT / "build" / "engine" / "bench_15m_kv4.utpu"
    bundle.write_bytes(bundle_bytes(export, 4, CONTEXT))

    def run(**options) -> dict | None:
        flags = [str(v) for k, value in options.items() for v in (f"--{k}", value)]
        done = subprocess.run([str(exe), str(bundle), "--repeat", str(args.repeat), *flags], capture_output=True, text=True)
        if done.returncode:
            print(f"skipped {options}: {done.stderr.strip()}", file=sys.stderr)
            return None
        row = json.loads(done.stdout)
        print(f"{row['kernels']:8} threads={row['threads']} batch={row['batch']:<2} {row['tokens_per_second_median']:8.1f} tok/s "
              f"(p99 step {row['step_us_p99']:.0f} us)")
        return row

    rows = [run(kernels=k) for k in ("scalar", "avx2", "avxvnni")]
    rows += [run(threads=t) for t in (2, 4, 8) if t <= (os.cpu_count() or 1)]
    rows += [run(batch=b) for b in (4, 16)]
    baseline = numpy_rate(export, args.numpy_tokens)
    print(f"numpy    {baseline:8.1f} tok/s")
    result = {"model": "stories15M, INT4/INT8 weights, INT4 KV cache", "context": CONTEXT, "cpu": cpu_name(), "power": power_state(),
              "numpy_tokens_per_second": round(baseline, 2), "engine": [r for r in rows if r]}
    print(f"{result['cpu']}; {result['power']}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
