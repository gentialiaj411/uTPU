"""Clock cycles of single passes of the 15M model at any position, behind the flash model. Timing only: no logit is checked.

    python tools/engine/pass_time.py 124:4 0:4        # position:tokens, about an hour per pass

The decoder's steps depend on the position and the number of tokens, never on the values. So a pass can be timed at the end of the context
without running the 31 passes before it. The KV cache then holds unknown values, and so do the results, which is why they are not looked at.
tools/engine/passes_icarus.py checks the results. Adds to bench/results/decode2_pass_times.json.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time

from check_decode2 import RESULTS, ROOT, digest, sources
from cosim import DDR, READER, SOURCES, rtl_parameters
from bundle import load_export
from passes_icarus import BENCH

OUTPUT = RESULTS / "decode2_pass_times.json"


def main() -> None:
    rtl, room = ROOT / "rtl/decode2", 4
    kept = ROOT / "tools/vocabprune/idmaps/idmap_8192.json"
    image, parameters = rtl_parameters(load_export("15m", kept), "15m", 4)
    work = ROOT / "build/icarus/pass_time"
    work.mkdir(parents=True, exist_ok=True)
    (work / "flash.mem").write_text("\n".join(map("{:02x}".format, image)) + "\n", encoding="ascii")
    version = digest(sources())
    saved = json.loads(OUTPUT.read_text(encoding="utf-8")) if OUTPUT.exists() else {}
    if saved.get("rtl_sha256") != version:
        saved = {"label": "RTL simulation with Icarus Verilog behind the flash model, timing only: results were not checked", "model": "15m, 8,192 tokens of vocabulary",
                 "room": room, "rtl_sha256": version, "passes": []}
    for wanted in sys.argv[1:]:
        position, count = map(int, wanted.split(":"))
        # The first pass after a reset also waits for the flash to start up, so a request the decoder refuses goes first, and then a pause.
        (work / "plan.txt").write_text(f"0 0 0 0 0 0\n{count} {position} 0001000100010001 0 0 20000\n", encoding="ascii")
        here = {"image": (work / "flash.mem").relative_to(ROOT).as_posix(), "size": len(image)}
        (work / "bench.sv").write_text(BENCH % {"pos": 6, "tokens": 16 * room - 1, "plan": (work / "plan.txt").relative_to(ROOT).as_posix(), "stream": DDR % here,
                                                "parameters": ", ".join(f".{k}({v})" for k, v in (parameters | {"TOKENS": room}).items())}, encoding="utf-8")
        files = [rtl / n for n in (*SOURCES[:1], "scratch_ram.sv", *SOURCES[1:])] + [rtl / READER[0], *READER[1:]]
        subprocess.run(["iverilog", "-g2012", "-s", "bench", "-o", str(work / "bench.vvp"), str(work / "bench.sv"), *map(str, files)], cwd=ROOT, check=True,
                       stderr=(work / "build.log").open("w"))
        began = time.time()
        with (work / "run.log").open("w") as log:
            subprocess.run(["vvp", "-n", str(work / "bench.vvp")], cwd=ROOT, stdout=log, stderr=log)
        text = (work / "run.log").read_text()
        done = re.findall(r"^D (\d+)$", text, re.M)
        if len(done) != 2 or len(re.findall(r"^R ", text, re.M)) != count or "ERROR" in text:
            raise SystemExit(f"the pass at {position} did not finish: see {work / 'run.log'}")
        saved["passes"] = [p for p in saved["passes"] if p[:2] != [position, count]] + [[position, count, int(done[1])]]
        OUTPUT.write_text(json.dumps(saved, indent=1) + "\n", encoding="utf-8")
        print(position, count, done[1], round(time.time() - began), "s", flush=True)


if __name__ == "__main__":
    main()
