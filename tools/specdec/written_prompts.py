"""Does the speedup hold for prompts that are not TinyStories openings? Uses the settings specdec_study.json already chose.

    python tools/specdec/written_prompts.py        # after study.py; writes bench/results/specdec_written_prompts.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.specdec import study  # noqa: E402
from tools.specdec.cost import CLOCK, Costs  # noqa: E402
from tools.specdec.drafters import Calibrated, NgramTable  # noqa: E402

PROMPTS = """The robot wanted to learn how to paint
Deep under the sea, an old crab was
My grandmother told me a secret about
It was raining when the bus stopped
Two astronauts landed on the moon and
Nobody believed the baker when he said
The king was angry because his crown
"Where is my hat?" asked the wizard
Every night the lighthouse keeper would
A tiny dragon lived inside the teapot
The train was late, so Maria decided
After school, Omar and his sister built
The snowman was afraid of the summer
In the middle of the desert there stood
The library had one book that nobody
When the lights went out, the children
Ella's kite got stuck on the roof
The pirate could not find his map
A mouse and an elephant went to
The doctor smiled and gave the boy
On Monday the farmer lost his best cow
The clock on the wall began to talk
Ben did not want to eat his soup
The bridge was broken, so the goats
Grandpa opened the dusty box and found
The spider made a web across the door
Someone had eaten all of the cookies
The queen invited every animal to dinner
A strange noise came from the garden
The little boat sailed far away from
Sara counted the stars until she
The cat looked in the mirror and saw
There was a hole in the fence, and
The teacher asked the class to draw
At the top of the hill lived a giant
The painter ran out of blue paint
Leo's shoes were too big for him
The wind carried the letter over
Mom said the magic word was
The frog did not know how to swim""".splitlines()


def main() -> None:
    text, chosen = study.load_text(), json.loads((study.RESULTS / "specdec_study.json").read_text(encoding="utf-8"))
    saved = json.loads((study.RESULTS / "specdec_sequences.json").read_text(encoding="utf-8"))
    dev, n = [row["tokens"] for row in saved["development"]], saved["prompt_tokens"]
    held = {tuple(row["tokens"][:n]) for part in ("development", "test") for row in saved[part]}
    stories = [t for name in ("TinyStories-train.slice.txt", "TinyStories-valid.txt")
               for t in map(text.encode_story, study.stories(study.DATA / name)) if tuple(t[:n]) not in held]
    prompts = [text.encode_story(p) for p in PROMPTS]
    texts, starts = study.greedy_all(prompts, 4), [len(p) for p in prompts]
    extra = study.attention_extra(study.RESULTS / "decode_position_cycles.json")
    costs = Costs(8192, extra)
    result = {"status": "pass", "prompts": PROMPTS, "texts": texts, "scenarios": {}}
    replays = {}
    for key, drafter in (("ngram_20mb", NgramTable(stories, 5)), ("tiny", study.tiny_model(text, chosen["small_model_logit_scale"]))):
        replays[key] = study.replay(Calibrated(drafter, dev, [n] * len(dev)), texts, starts)
    for name, context in (("board flash", 128), ("context 96", 96)):
        common = dict(context=context, rate=0.5)
        blank = study.oracle(texts, starts)
        today = study.totals(blank, starts, costs, most=0, threshold=0.0, host_cycles=0.0, overlap=False, **common)
        single = study.totals(blank, starts, costs, most=0, threshold=0.0, host_cycles=0.0, **common)
        rows = {}
        for key, table in replays.items():
            for tokens in (2, 3, 4):
                threshold = chosen["scenarios"][name]["drafters"][key][str(tokens)]["threshold"]
                run = study.totals(table, starts, costs, most=tokens - 1, threshold=threshold,
                                   host_cycles=chosen["host_ms_per_pass"][key] * CLOCK / 1000, **common)
                rows.setdefault(key, {})[tokens] = {
                    "tokens_per_pass": round(float(run[:, 0].sum() / run[:, 2].sum()), 3),
                    "vs_today": study.speedup(run, today), "vs_overlapped": study.speedup(run, single)}
        result["scenarios"][name] = rows
        print(name, json.dumps(rows, indent=1))
    (study.RESULTS / "specdec_written_prompts.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
