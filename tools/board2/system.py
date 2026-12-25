"""The whole system in simulation: the PC's C++ code, the serial line, the joined RTL (rtl/board2/joined_core.sv) and the flash model.

    python tools/board2/system.py                      everything, some hours; writes bench/results/system_sim.json
    python tools/board2/system.py --only fast_260k     one build (may be repeated). Results for unchanged sources are kept
    python tools/board2/system.py --faults [N ...]     plant each connection fault and show that it switches on and is caught

Needs Verilator, a C++ compiler, the engine's libraries (cmake --build build/engine), and for story_15m the files of
tools/specdec/build_drafter.py in build/engine.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "decode"), str(ROOT / "tools" / "ci"), str(ROOT / "tools" / "engine"), str(ROOT / "tools" / "board2")]
from bundle import bundle_bytes, load_export  # noqa: E402
from cosim import BOARD_CONTEXT, EXTRA, SOURCES, rtl_parameters  # noqa: E402
from native_sim import find_tool, version_line  # noqa: E402
from run import environment  # noqa: E402

BUILD, SIM = ROOT / "build" / "system", ROOT / "tools/board2/sim"
SCALED = 921_600        # eight clocks per serial bit. Time limits shrink with it, so a six-second timeout is 5.5 million clocks
RTL = [ROOT / "rtl/decode2" / s for s in (SOURCES[0], *EXTRA, *SOURCES[1:], "qspi_reader.sv")] + [
    *(ROOT / "rtl/board" / s for s in ("uart_rx.sv", "uart_tx.sv", "qspi_pad_regs.sv")), *(ROOT / "rtl/board2" / s for s in ("batch_ctrl.sv", "batch_board_core.sv", "joined_core.sv"))]
BENCH = [ROOT / "tools/decode/tb/qspi_flash_model.sv", SIM / "system_tb.sv"]
CPP = [SIM / "system_test.cpp", SIM / "serial_line.hpp", *(ROOT / "engine/src" / s for s in ("board_client.cpp", "speculative.cpp", "protocol.hpp"))]
KEEP = ROOT / "tools/vocabprune/idmaps/idmap_8192.json"
# name: (model, parameters, groups, arguments)
CONFIGS = {
    "fast_260k": ("260k", {}, ["clean", "in_a_row", "faults", "aborts"], ["--texts", "6"]),
    "old_units_260k": ("260k", {"FAST_UNITS": 0}, ["clean", "in_a_row"], ["--texts", "2"]),
    "one_token_260k": ("260k", {"TOKENS": 1}, ["clean", "in_a_row", "faults"], ["--texts", "2"]),
    "two_tokens_260k": ("260k", {"TOKENS": 2}, ["clean", "in_a_row", "faults"], ["--texts", "2"]),
    "three_tokens_260k": ("260k", {"TOKENS": 3}, ["clean", "in_a_row", "faults"], ["--texts", "2"]),
    "small_fifo_260k": ("260k", {"FIFO_DEPTH": 4096}, ["clean", "aborts"], ["--texts", "2"]),
    "narrow_scales_260k": ("260k", {"KV_SCALE_BITS": 14}, ["scale"], ["--texts", "6"]),
    "real_clock_260k": ("260k", {"CLK_HZ": 50_000_000}, ["clean", "in_a_row"], ["--texts", "2"]),
    "story_15m": ("15m", {"CLK_HZ": 50_000_000}, ["stories"], ["--texts", "2"]),
}
FAULTS = {
    1: "an abort does not reset the decoder", 2: "an abort also resets the flash reader", 3: "every token's logits reach the controller",
    4: "the image's place in the flash is not added", 5: "the KV scale error is not connected", 6: "the controller never gets the flash pins",
    7: "the flash's answer is read from the wrong pin", 8: "the tokens of a pass are in the wrong slots", 9: "the top bit of the position is lost",
    10: "the number of tokens is not passed on", 11: "the reset button does not reset the decoder", 12: "the flash reader is never told to wait",
    13: "results arrive one clock late",
}
FAULT_GROUPS = ["clean", "in_a_row", "aborts", "faults"]


def model_files(model: str) -> tuple[dict, bytes, Path]:
    """The RTL parameters, the flash image and the engine's bundle of the same model."""
    work = BUILD / f"model_{model}"
    export = load_export(model, KEEP if model == "15m" else None)
    image, parameters = rtl_parameters(export, model, 4)
    # joined_core's defaults are the 15M model's, and the packer leaves the 260K model's angle table to top_decode's defaults
    parameters = {"ROPE_CS": '"rtl/decode/luts/rope_cs_q15_h8.mem"', "ROPE_DEPTH": 2048} | parameters
    work.mkdir(parents=True, exist_ok=True)
    (work / "model.utpu").write_bytes(bundle_bytes(export, 4, BOARD_CONTEXT[model]))
    (work / "flash.mem").write_text("\n".join(map("{:02x}".format, image)) + "\n", encoding="ascii")
    return parameters, image, work


def build(name: str, model: str, extra: dict) -> tuple[Path, list[str]]:
    parameters, image, files = model_files(model)
    work = BUILD / name
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    libraries = [ROOT / "build/engine" / f"lib{lib}.a" for lib in ("utpu_host", "utpu")]
    for library in libraries:
        if not library.exists():
            raise SystemExit(f"{library} is missing: build the engine first")
    settings = {"CLK_HZ": SCALED, "TOKENS": 4, **extra}
    base = 0x280000 if model == "15m" else 0x040000 + 0x1234         # any address will do; a small one keeps the flash model small
    model_line = "".join(f", .{k}({v})" for k, v in parameters.items())
    (work / "model.svh").write_text(f"`define MODEL_PARAMETERS {model_line}\n", encoding="utf-8")
    flags = ["-std=gnu++20", "-DVL_TIME_CONTEXT", f"-DTB_CLK_HZ={settings['CLK_HZ']}", f"-DTB_TOKENS={settings['TOKENS']}",
             f"-I{(ROOT / 'engine/src').as_posix()}", f"-I{(ROOT / 'engine/include').as_posix()}"]
    verilator = find_tool("UTPU_VERILATOR", *(("verilator_bin", "verilator") if os.name == "nt" else ("verilator", "verilator_bin")))
    command = [str(verilator), "--cc", "--exe", "--build", "--timing", "-Wno-fatal", "-O3", "-j", "3", "--timescale", "1ns/1ps", "--top-module", "system_tb",
               "--Mdir", (work / "obj").as_posix(), "-MAKEFLAGS", "OPT_FAST=-O2 OPT_SLOW=-O1 OPT_GLOBAL=-O2", "-CFLAGS", " ".join(flags),
               "-LDFLAGS", " ".join(p.as_posix() for p in libraries) + (" -static" if os.name == "nt" else " -pthread"),
               "-DJOIN_TEST", "-DDECODE_CHECK", *[f"-G{k}={v}" for k, v in settings.items()], f"-GFLASH_BASE={base}", f"-GFLASH_SIZE={base + len(image)}",
               f'-GIMG="{(files / "flash.mem").as_posix()}"',
               *[p.as_posix() for p in ((work / "model.svh"), *RTL, *BENCH, CPP[0])], "-o", "system-test" + (".exe" if os.name == "nt" else "")]
    built = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, env=environment())
    (work / "build.log").write_text(built.stdout + built.stderr, encoding="utf-8")
    if built.returncode:
        raise SystemExit(f"{name}: the build failed\n" + (built.stdout + built.stderr)[-3000:])
    return work / "obj" / ("system-test" + (".exe" if os.name == "nt" else "")), ["--bundle", str(files / "model.utpu")]


def run(exe: Path, groups: list[str], arguments: list[str], log: Path, timeout: int = 14400) -> dict:
    log.parent.mkdir(parents=True, exist_ok=True)
    state = None
    try:
        with log.open("w", encoding="utf-8") as file:
            state = subprocess.run([str(exe), ",".join(groups), *arguments], cwd=ROOT, stdout=file, stderr=subprocess.STDOUT, timeout=timeout).returncode
    except subprocess.TimeoutExpired:
        pass
    except OSError as problem:          # Windows Smart App Control refuses some freshly built, unsigned programs
        if getattr(problem, "winerror", None) != 4551:
            raise
        return {"status": "blocked", "failures": [str(problem)]}
    text = log.read_text(encoding="utf-8", errors="replace")
    rules = re.findall(r"^CHECK .*$", text, re.M)
    done = {m[1]: {"checks": int(m[2]), "failures": int(m[3])} for m in re.finditer(r"^GROUP (\w+) checks=(\d+) failures=(\d+)", text, re.M)}
    status = "timeout" if state is None else "pass" if state == 0 and not rules and sorted(done) == sorted(groups) else "fail" if state in (0, 1) and sorted(done) == sorted(groups) else "error"      # the flash model stops the program in the middle of a group
    return {"status": status, "groups": done,
            "campaigns": [{"name": m[1], **{k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", m[2])}} for m in re.finditer(r'^CAMPAIGN name="([^"]+)" (.*)$', text, re.M)],
            "stories": [{"prompt": m[1], **{k: float(v) if "." in v else int(v) for k, v in re.findall(r"(\w+)=([\d.]+)", m[2])}} for m in re.finditer(r'^STORY prompt="([^"]+)" (.*)$', text, re.M)],
            "million_clocks": sum(map(int, re.findall(r"^CLOCKS \w+ (\d+) million", text, re.M))), "switched_on": "SWITCHED fault" in text,
            "broken_rules": len(rules), "failures": (re.findall(r"^FAIL (.*)$", text, re.M) + rules)[:4] + ([text[-400:]] if status == "error" else [])}


def planted(numbers: list[int]) -> dict:
    """Each fault alone. It must change a signal, and a test must then fail. A crash of the flash model counts: it is the chip's rule that was broken."""
    exe, files = build("faults", "260k", {})
    narrow = None
    out: dict = {"status": "pass", "faults": {}}
    clean = run(exe, FAULT_GROUPS, [*files, "--texts", "2"], BUILD / "faults" / "none.log")
    out["without_a_fault"] = clean
    if clean["status"] != "pass":
        return out | {"status": clean["status"]}
    for n in numbers:
        program, groups = exe, FAULT_GROUPS
        if n == 5:                      # needs a scale that does not fit
            narrow = narrow or build("faults_scale", "260k", {"KV_SCALE_BITS": CONFIGS["narrow_scales_260k"][1]["KV_SCALE_BITS"]})[0]
            program, groups = narrow, ["scale"]
        switched, caught, first = False, [], None
        for group in groups:
            r = run(program, [group], [*files, "--texts", "2", f"+join={n}"], BUILD / "faults" / f"{n}_{group}.log", timeout=1800)
            if r["status"] == "blocked":
                return out | {"status": "blocked", "failures": r["failures"]}
            switched |= r["switched_on"]
            flash = r["status"] == "error" and any("FLASH" in f for f in r["failures"])
            if r["switched_on"] and (r["status"] == "fail" or flash):
                caught.append(group)
                first = next((line for f in r["failures"] for line in f.splitlines() if "FLASH" in line), None) if flash else r["failures"][0]
                break
        out["faults"][str(n)] = {"fault": FAULTS[n], "switched_on": switched, "caught_by": caught, "first_message": first}
        if not (switched and caught):
            out["status"] = "fail"
        print(f"fault {n:2} {'switched on, ' if switched else 'NEVER SWITCHED ON, '}{'caught by ' + caught[0] if caught else 'NOT CAUGHT'}: {FAULTS[n]}", flush=True)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=tuple(CONFIGS), action="append")
    parser.add_argument("--groups", help="with --only: just these test groups, separated by commas")
    parser.add_argument("--texts", type=int, help="instead of each build's own number")
    parser.add_argument("--faults", nargs="*", type=int, metavar="N")
    parser.add_argument("--output", type=Path, default=ROOT / "bench/results/system_sim.json")
    args = parser.parse_args()
    everything = not args.only and args.faults is None
    sources = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in (*RTL, *BENCH, *CPP)}
    result: dict = {"status": "pass", "simulated": "RTL in Verilator with the flash model and a simulated serial line. No board, no Vivado.", "sources": sources}
    try:
        saved = json.loads(args.output.read_text(encoding="utf-8"))
        if saved["sources"] == sources:
            result |= {k: saved[k] for k in ("builds", "planted_faults") if k in saved}
    except (OSError, ValueError, KeyError):
        pass
    result["verilator"] = version_line(str(find_tool("UTPU_VERILATOR", *(("verilator_bin", "verilator") if os.name == "nt" else ("verilator", "verilator_bin")))), "--version")
    for name in args.only or (CONFIGS if everything else ()):
        model, parameters, groups, arguments = CONFIGS[name]
        exe, files = build(name, model, parameters)
        if groups == ["stories"]:
            files += ["--vocab", str(ROOT / "build/engine/stories_8192.vocab"), "--ngram", str(ROOT / "build/engine/stories_8192.ngram")]
        r = run(exe, args.groups.split(",") if args.groups else groups, [*files, *arguments, *(["--texts", str(args.texts)] if args.texts else [])], BUILD / name / "run.log")
        r.pop("switched_on", None)
        result.setdefault("builds", {})[name] = {"model": model, "parameters": parameters, **r}
        print(f"{name}: {r['status']}, {sum(c['texts'] for c in r.get('campaigns', []))} texts, {sum(c['wrong'] for c in r.get('campaigns', []))} wrong, {r.get('million_clocks')} million clocks", flush=True)
        for f in r["failures"]:
            print("  " + f)
    if everything or args.faults is not None:
        result["planted_faults"] = planted(args.faults or list(FAULTS))
    states = [b["status"] for b in result.get("builds", {}).values()] + ([result["planted_faults"]["status"]] if "planted_faults" in result else [])
    result["status"] = "pass" if all(s == "pass" for s in states) else "blocked" if all(s in ("pass", "blocked") for s in states) else "fail"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result["status"])
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
