"""Fail if a fresh 260K end-to-end run disagrees with the saved result for the same configuration.

    python tools/ci/check_cycles.py build/ci/e2e_ideal.json build/ci/e2e_ddr.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "bench" / "results"
SAVED = {"ideal": "decode_e2e_rtl_kv8_p1.json", "qspi-ddr": "decode_e2e_rtl_kv8_p1_qspiddr.json"}
SAME_RUN = ("model", "kv_bits", "flash", "flash_bytes_per_cycle", "prompts", "generated_tokens_per_prompt")
MUST_MATCH = ("steps", "cycles_per_token_mean", "cycles_per_token_max", "golden_tokens")


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    failed = False
    for name in sys.argv[1:]:
        fresh = json.loads(Path(name).read_text(encoding="utf-8"))
        saved = json.loads((RESULTS / SAVED[fresh["flash"]]).read_text(encoding="utf-8"))
        problems = [f"different configuration: {k}" for k in SAME_RUN if fresh[k] != saved[k]]
        problems += [f"{k}: {fresh[k]} != saved {saved[k]}" for k in MUST_MATCH if fresh[k] != saved[k]]
        if fresh["status"] != "pass":
            problems.append(f"status is {fresh['status']}")
        print(f"{name}: " + ("; ".join(problems) or f"matches at {fresh['cycles_per_token_mean']:,} cycles/token"))
        failed |= bool(problems)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
