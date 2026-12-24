"""Run the C++ PC side with a simulated board on the study's prompts, and compare it with the study.

    python tools/specdec/check_host.py           # needs build_drafter.py first; writes bench/results/specdec_host.json

Every text is written twice, one token at a time and through guesses, serial messages and simulated board. They must be equal.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "engine")]
from bench import cpu_name, power_state  # noqa: E402

RESULTS, BUILD = ROOT / "bench/results", ROOT / "build/engine"


def run_check(model: Path, table: Path, prompts: list[tuple[int, list[int]]], *options) -> dict:
    """prompts: (length to stop at, prompt tokens). Returns what utpu-check printed."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "prompts.txt"
        path.write_text("".join(f"{limit} {' '.join(map(str, tokens))}\n" for limit, tokens in prompts), encoding="ascii")
        exe = BUILD / ("utpu-check.exe" if sys.platform == "win32" else "utpu-check")
        done = subprocess.run([str(exe), str(model), str(table), str(path), *map(str, options)], capture_output=True, text=True)
    if not done.stdout:
        raise RuntimeError(done.stderr.strip() or f"utpu-check ended with code {done.returncode}")
    return json.loads(done.stdout)


def per_pass(rows) -> float:
    return round(sum(r["written"] for r in rows) / sum(r["writing_passes"] for r in rows), 3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=RESULTS / "specdec_host.json")
    args = parser.parse_args()
    from tools.specdec import study
    from tools.specdec.written_prompts import PROMPTS

    saved, chosen, written = (json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))
                              for name in ("specdec_sequences", "specdec_study", "specdec_written_prompts"))
    text, start = study.load_text(), saved["prompt_tokens"]
    model, table = study.target_bundle(), BUILD / "stories_8192.ngram"
    test = [(row["tokens"], start) for row in saved["test"]]
    own = [(tokens, len(text.encode_story(prompt))) for prompt, tokens in zip(PROMPTS, written["texts"])]
    everything = [(row["tokens"], start) for row in saved["development"]] + test + own

    # The study's counts: each text runs to its known end, and the last prompt token has a pass of its own.
    comparison = []
    for name, context in (("board flash", 128), ("context 96", 96)):
        study_rows = chosen["scenarios"][name]["drafters"]["ngram_20mb"]
        for label, rows, tokens, limit, expected in (
                *(("300 story openings", test, n, study_rows[str(n)]["threshold"], study_rows[str(n)]["tokens_per_pass"]) for n in (2, 3, 4)),
                ("300 story openings, never stop guessing", test, 4, 0.0, study_rows["4"]["tokens_per_pass_always_full"]),
                *(("40 other prompts", own, n, study_rows[str(n)]["threshold"],
                   written["scenarios"][name]["ngram_20mb"][str(n)]["tokens_per_pass"]) for n in (2, 3, 4))):
            prompts = [(min(len(t), context), t[:n]) for t, n in rows if min(len(t), context) > n]
            got = run_check(model, table, prompts, "--like-study", "--tokens-per-pass", tokens, "--min-chance", limit, "--threads", args.threads)
            same = all(r["same"] and not r["error"] and r["tokens"] == t[:len(r["tokens"])] for r, (t, _) in zip(got["results"], rows))
            row = {"prompts": label, "context": context, "tokens_per_pass_limit": tokens, "study": expected, "cpp": per_pass(got["results"]), "text_identical": same}
            comparison.append(row)
            print(row, flush=True)

    # As the chat program works: default settings, the model may end the story, PC time measured on one thread.
    prompts = [(128, t[:n]) for t, n in everything]
    used = run_check(model, table, prompts, "--vocab", BUILD / "stories_8192.vocab", "--threads", 1)
    same = [r["same"] and not r["error"] and r["tokens"] == t for r, (t, _) in zip(used["results"], everything)]
    bad_line = run_check(model, table, prompts, "--faults", 0.1, "--threads", args.threads)
    faults = {"chance_of_each_of_ten_faults": 0.01, "prompts": len(prompts), "wrong_texts": sum(not r["same"] for r in bad_line["results"]),
              "stopped_with_an_error": sum(bool(r["error"]) for r in bad_line["results"]), "retries": sum(r["retries"] for r in bad_line["results"]),
              "texts_sent_again": sum(r["restarts"] for r in bad_line["results"])}
    ok = all(r["study"] == r["cpp"] and r["text_identical"] for r in comparison) and all(same) and not faults["wrong_texts"]
    result = {
        "status": "pass" if ok else "fail", "model": "stories15M, 8,192-token vocabulary, INT4 KV cache",
        "board": "simulated in software: the C++ engine computes the answers. No hardware was involved",
        "compared_with_study": comparison,
        "as_used": {"prompts": len(prompts), "identical_to_one_token_at_a_time": sum(same), "tokens_per_pass": per_pass(used["results"]),
                    "tokens_written": sum(r["written"] for r in used["results"])},
        "bad_line": faults,
        "pc_time_per_pass_us": {**used["pc_us"], "passes": used["passes_timed"], "includes": "guessing, building and checking messages, tokens to text",
                                "excludes": "simulated board, waiting, printing, the operating system's serial driver"},
        "engine_as_board_us": used["engine_as_board_us"], "table": {"entries": used["table_entries"], "bytes": table.stat().st_size, "load_ms": used["table_load_ms"]},
        "cpu": cpu_name(), "power": power_state(),
    }
    args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "compared_with_study"}, indent=1))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
