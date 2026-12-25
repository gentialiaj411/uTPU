"""Speculation study: how much faster is the decoder if it checks several guessed tokens in one pass over the weights?

    python tools/specdec/study.py            # writes bench/results/specdec_study.json and specdec_sequences.json

Greedy decoding is deterministic, so a guess is accepted exactly when it equals the next token of the model's own greedy text.
The text is generated once with the C++ engine. Every drafter is then replayed against it. tests/test_specdec.py checks this
shortcut against real multi-token passes. Drafter settings are chosen on the development prompts and reported on the test ones.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "engine"), str(ROOT / "tools" / "decode")]
from native import Engine, library_path  # noqa: E402, F401
from tools.llama2c.tokenizer import Tokenizer  # noqa: E402
from tools.specdec.cost import CLOCK, Costs, link_cycles  # noqa: E402
from tools.specdec.drafters import STOP, Best, Calibrated, ContextCopy, NgramTable, Text, TinyModel  # noqa: E402

DATA = ROOT / "models/llama2c"
IDMAP = ROOT / "tools/vocabprune/idmaps/idmap_8192.json"
EXPORT = ROOT / "models/numerics_v2/gptq_qkv_wo_w2_int8_g32.npz"
RESULTS = ROOT / "bench/results"
SEED, CONTEXT, PROMPT_TOKENS, DEV, TEST = 0, 128, 8, 100, 300
REPLAYS = ROOT / "build/specdec_replays.json"       # everything except the cost model, so costs can be rerun in seconds
MOST = 7                                            # guesses per pass, so up to eight tokens in a pass
THRESHOLDS = (0.0, 0.03, 0.05, 0.08, 0.12, 0.16, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


def bundle(name: str, model: str, kv_bits: int, context: int, keep: Path | None = None) -> Path:
    path = ROOT / "build/engine" / name
    if not path.exists():
        from bundle import bundle_bytes, load_export
        path.write_bytes(bundle_bytes(load_export(model, keep), kv_bits, context))
    return path


def target_bundle() -> Path:
    return bundle("specdec_15m_8192_kv4_ctx128.utpu", "15m", 4, CONTEXT, IDMAP)


def load_text() -> Text:
    return Text(Tokenizer(DATA / "tokenizer.bin", 32000), json.loads(IDMAP.read_text(encoding="utf-8")))


def tiny_model(text: Text, scale: float) -> TinyModel:
    engine = Engine(bundle("specdec_260k_kv8.utpu", "260k", 8, 512), max_batch=16)
    return TinyModel(engine, Tokenizer(DATA / "stories260K/tok512.bin", 512), text, scale)


def stories(path: Path) -> list[str]:
    return [s.strip() for s in path.read_text(encoding="utf-8").split("<|endoftext|>") if s.strip()]


def greedy(engine: Engine, prompt: list[int]) -> list[int]:
    engine.truncate(0)
    tokens = list(prompt)
    best = engine.forward(tokens)[0][-1]
    while len(tokens) < CONTEXT and int(best) not in STOP:
        tokens.append(int(best))
        if len(tokens) < CONTEXT:
            best = engine.forward([tokens[-1]])[0][-1]
    return tokens


def greedy_all(prompts, threads: int) -> list[list[int]]:
    path = target_bundle()

    def work(part):
        with Engine(path, max_batch=16) as engine:
            return [greedy(engine, p) for p in part]
    with ThreadPoolExecutor(threads) as pool:
        parts = list(pool.map(work, [prompts[i::threads] for i in range(threads)]))
    return [parts[i % threads][i // threads] for i in range(len(prompts))]


def fit_scale(text: Text, samples) -> float:
    """Softmax temperature for the 260K model's integer logits: the one that best predicts real stories."""
    tiny = tiny_model(text, 1.0)
    logits, following = [], []
    for story in samples:
        ids = [1, *tiny.tokenizer.encode(story[:300], bos=False)][:120]
        tiny.engine.truncate(0)
        for begin in range(0, len(ids) - 1, 16):
            part = ids[begin:begin + 16]
            logits.append(tiny.engine.forward(part)[1].astype(np.float64))
            following += (ids + [-1])[begin + 1:begin + 1 + len(part)]
    logits, following = np.concatenate(logits), np.asarray(following)
    logits, following = logits[following >= 0], following[following >= 0]
    logits -= logits.max(axis=1, keepdims=True)
    row = np.arange(len(logits))

    def loss(scale):
        return float(np.mean(np.log(np.exp(logits * scale).sum(axis=1)) - logits[row, following] * scale))
    scales = 2.0 ** np.arange(-20, 1, 0.25)
    tiny.engine.close()
    return float(min(scales, key=loss))


def replay(drafter, sequences, starts):
    """For every position of every text: how many guesses would be right in a row, and the chance the drafter gave each."""
    out = []
    for tokens, start in zip(sequences, starts):
        rows = [None] * start
        for position in range(start, len(tokens)):
            guesses = drafter.propose(tokens[:position], MOST) if position < len(tokens) - 1 else []
            right = 0
            while right < len(guesses) and position + right < len(tokens) and guesses[right][0] == tokens[position + right]:
                right += 1
            rows.append((right, np.cumprod([c for _, c in guesses]).tolist()))
        out.append(rows)
    return out


def oracle(sequences, starts):
    return [[None] * s + [(MOST, [1.0] * MOST) for _ in range(s, len(t))] for t, s in zip(sequences, starts)]


def totals(table, starts, costs, context, most, threshold, rate, host_cycles, overlap=True, link=link_cycles):
    """Per prompt: tokens written, cycles taken, passes. most = 0 is ordinary decoding."""
    rows = []
    for text, start in zip(table, starts):
        end, position = min(len(text), context), start
        cycles, passes = 0.0, 0
        while position < end:
            right, chance = text[position]
            count = 0
            while count < min(most, len(chance), end - 1 - position) and chance[count] >= threshold:
                count += 1
            cycles += costs.cycles(position - 1, count + 1, rate, overlap) + link(count + 1) + (host_cycles if most else 0)
            position += min(right, count) + 1
            passes += 1
        rows.append((end - start, cycles, passes))
    return np.array([r for r in rows if r[0] > 0], dtype=float)


def speedup(rows, baseline):
    """Ratio of total tokens per second, with a 95% interval from resampling prompts."""
    rng = np.random.default_rng(SEED)
    pick = rng.integers(0, len(rows), (2000, len(rows)))
    # both designs write the same tokens, so the speedup is the ratio of cycles
    ratios = baseline[pick, 1].sum(axis=1) / rows[pick, 1].sum(axis=1)
    low, high = np.quantile(ratios, (0.025, 0.975))
    return {"speedup": round(float(baseline[:, 1].sum() / rows[:, 1].sum()), 3), "ci95": [round(float(low), 3), round(float(high), 3)]}


def attention_extra(path: Path) -> list[int]:
    cycles = json.loads(path.read_text(encoding="utf-8"))["cycles_by_position"]
    if len(cycles) != CONTEXT:
        raise SystemExit(f"{path} must cover {CONTEXT} positions")
    return [c - cycles[0] for c in cycles]


def measure(threads: int) -> dict:
    """Generate the texts, build every drafter and replay it."""
    began, text = time.time(), load_text()
    # Prompts: the first eight tokens of validation stories, each opening used once.
    validation, openings, order = stories(DATA / "TinyStories-valid.txt"), {}, []
    encoded = [text.encode_story(s) for s in validation]
    for index, ids in enumerate(encoded):
        openings.setdefault(tuple(ids[:PROMPT_TOKENS]), index)
    order = sorted(openings.items(), key=lambda item: item[1])
    random.Random(SEED).shuffle(order)
    dev, test, own = order[:DEV], order[DEV:DEV + TEST], order[DEV + TEST:]
    held = {key for key, _ in dev + test}
    greedy_text = greedy_all([list(k) for k, _ in dev + test + own], threads)
    dev_text, test_text, own_text = greedy_text[:DEV], greedy_text[DEV:DEV + TEST], greedy_text[DEV + TEST:]
    starts = [PROMPT_TOKENS] * TEST
    print(f"{len(order)} openings; generated {len(greedy_text)} texts, {time.time() - began:.0f} s", flush=True)

    # Tables never see a story that shares its opening with a development or test prompt.
    train = [t for t in map(text.encode_story, stories(DATA / "TinyStories-train.slice.txt")) if tuple(t[:PROMPT_TOKENS]) not in held]
    rest = [t for t in encoded if tuple(t[:PROMPT_TOKENS]) not in held]
    big = train + rest
    scale = fit_scale(text, stories(DATA / "TinyStories-train.slice.txt")[-60:])
    raw = {
        "context": ContextCopy(),
        "bigram_1mb": NgramTable(train, 2, name="bigram, 1 MB of stories"),
        "trigram_1mb": NgramTable(train, 3, name="trigram, 1 MB of stories"),
        "ngram_1mb": NgramTable(train, 5, name="5-gram, 1 MB of stories"),
        "ngram_20mb": NgramTable(big, 5, name="5-gram, 20 MB of stories"),
        "ngram_own": NgramTable(own_text + big, 5, name="5-gram, 20 MB plus the model's own text"),
        "tiny": tiny_model(text, scale),
    }
    tables = {k: {"entries": d.entries, "tokens": d.tokens} for k, d in raw.items() if isinstance(d, NgramTable)}
    ready = {k: Calibrated(d, dev_text, [PROMPT_TOKENS] * DEV) for k, d in raw.items()}
    ready["tiny_ngram"] = Best([ready["tiny"], ready["ngram_20mb"], ready["context"]], "260K model + 5-gram (20 MB) + copy")
    ready["tiny_own"] = Best([ready["tiny"], ready["ngram_own"], ready["context"]], "260K model + 5-gram (with own text) + copy")

    replays, host_ms = {}, {}
    for key, drafter in ready.items():
        t = time.perf_counter()
        on_dev, on_test = replay(drafter, dev_text, [PROMPT_TOKENS] * DEV), replay(drafter, test_text, starts)
        calls = sum(len(s) - PROMPT_TOKENS for s in dev_text + test_text)
        host_ms[key] = (time.perf_counter() - t) * 1000 / calls
        replays[key] = (on_dev, on_test)
        first = np.mean([row[0] >= 1 for s in on_test for row in s[PROMPT_TOKENS:-1]])
        print(f"{key}: first guess right {first:.3f}, host {host_ms[key]:.2f} ms, {time.time() - began:.0f} s", flush=True)
    return {
        "development": [{"story": i, "tokens": t} for (_, i), t in zip(dev, dev_text)],
        "test": [{"story": i, "tokens": t} for (_, i), t in zip(test, test_text)],
        "own_text_prompts": len(own), "tables": tables, "small_model_logit_scale": scale, "host_ms": host_ms,
        "names": {k: d.name for k, d in ready.items()}, "replays": replays,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--reuse", action="store_true", help=f"rerun only the cost model, on {REPLAYS.relative_to(ROOT)}")
    parser.add_argument("--measure-only", action="store_true")
    args = parser.parse_args()
    if not args.reuse:
        REPLAYS.write_text(json.dumps(measure(args.threads)), encoding="utf-8")
    if args.measure_only:
        return
    saved = json.loads(REPLAYS.read_text(encoding="utf-8"))
    extra = attention_extra(RESULTS / "decode_position_cycles.json")
    dev_text, test_text = ([row["tokens"] for row in saved[part]] for part in ("development", "test"))
    starts, dev_starts = [PROMPT_TOKENS] * TEST, [PROMPT_TOKENS] * DEV
    replays, host_ms = saved["replays"], saved["host_ms"]
    replays["perfect"], host_ms["perfect"] = (oracle(dev_text, dev_starts), oracle(test_text, starts)), 0.0

    scenarios = {
        "board flash": dict(costs=Costs(8192, extra), rate=0.5, context=128),
        "flash twice as fast": dict(costs=Costs(8192, extra), rate=1.0, context=128),
        "context 96": dict(costs=Costs(8192, extra), rate=0.5, context=96),
        "context 96, vector units twice as fast": dict(costs=Costs(8192, extra, 2.0), rate=0.5, context=96),
        "context 96, flash twice as fast": dict(costs=Costs(8192, extra), rate=1.0, context=96),
        "full vocabulary": dict(costs=Costs(32000, extra), rate=0.5, context=128),
    }
    today_costs, out = {v: Costs(v, extra) for v in (8192, 32000)}, {}
    for name, s in scenarios.items():
        common = dict(context=s["context"], rate=s["rate"], threshold=0.0, host_cycles=0.0, most=0)
        blank = replays["perfect"][1]
        today = totals(blank, starts, today_costs[s["costs"].vocab], overlap=False, **common)
        single = totals(blank, starts, s["costs"], **common)
        rate_of = lambda rows: round(float(CLOCK * rows[:, 0].sum() / rows[:, 1].sum()), 3)  # noqa: E731
        entry = {"today_tokens_per_second": rate_of(today), "overlapped_tokens_per_second": rate_of(single),
                 "overlapped_vs_today": speedup(single, today), "drafters": {}}
        for key, (on_dev, on_test) in replays.items():
            host, rows = host_ms[key] * CLOCK / 1000, {}
            for tokens in (2, 3, 4, 6, 8):
                settings = dict(costs=s["costs"], context=s["context"], most=tokens - 1, rate=s["rate"], host_cycles=host)
                best = min(THRESHOLDS, key=lambda x: totals(on_dev, dev_starts, threshold=x, **settings)[:, 1].sum())
                result = totals(on_test, starts, threshold=best, **settings)
                fixed = totals(on_test, starts, threshold=0.0, **settings)
                rows[tokens] = {"threshold": best, "tokens_per_pass": round(float(result[:, 0].sum() / result[:, 2].sum()), 3),
                                "tokens_per_pass_always_full": round(float(fixed[:, 0].sum() / fixed[:, 2].sum()), 3),
                                "tokens_per_second": rate_of(result),
                                "vs_today": speedup(result, today), "vs_overlapped": speedup(result, single)}
            entry["drafters"][key] = rows
        out[name] = entry

    names = {**saved["names"], "perfect": "perfect guesses (upper limit)"}
    study = {
        "status": "pass", "model": "stories15M, 8,192-token vocabulary, INT4 KV cache", "clock_hz": CLOCK, "seed": SEED,
        "prompts": {"development": DEV, "test": TEST, "tokens": PROMPT_TOKENS, "source": "openings of TinyStories validation stories"},
        "test_tokens": int(sum(len(t) - PROMPT_TOKENS for t in test_text)),
        **{k: saved[k] for k in ("own_text_prompts", "tables", "small_model_logit_scale")},
        "drafter_names": names, "host_ms_per_pass": {k: round(v, 3) for k, v in host_ms.items()},
        "scenarios": out,
    }
    (RESULTS / "specdec_study.json").write_text(json.dumps(study, indent=1) + "\n", encoding="utf-8")
    sequences = {"status": "pass", "context": CONTEXT, "prompt_tokens": PROMPT_TOKENS, "vocabulary": 8192,
                 "development": saved["development"], "test": saved["test"]}
    (RESULTS / "specdec_sequences.json").write_text(json.dumps(sequences, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
