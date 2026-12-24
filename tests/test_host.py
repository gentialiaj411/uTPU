"""The PC side in C++: guess table and vocabulary against Python, whole texts through a simulated board, and the chat program."""
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "decode"), str(ROOT / "tools" / "engine")]
import native  # noqa: E402
from tools.specdec import study  # noqa: E402
from tools.specdec.build_drafter import identity_map, table_bytes, vocabulary_bytes  # noqa: E402
from tools.specdec.check_host import run_check  # noqa: E402
from tools.specdec.drafters import Calibrated, NgramTable, Text  # noqa: E402

RESULTS = ROOT / "bench/results"
MODEL_260K = ROOT / "models/llama2c/stories260K/stories260K.bin"
FULL_TABLE = ROOT / "build/engine/stories_8192.ngram"
CHAT = ROOT / "build/engine" / ("utpu-chat.exe" if os.name == "nt" else "utpu-chat")

pytestmark = pytest.mark.skipif(not native.library_path().exists(), reason="C++ engine is not built")


@pytest.fixture(scope="module")
def saved():
    return json.loads((RESULTS / "specdec_sequences.json").read_text(encoding="utf-8"))


def same_guesses(python, cpp, contexts, count=7):
    for context in contexts:
        assert cpp.propose(context, count) == python.propose(context, count), context[-5:]      # tokens and exact chances


@pytest.mark.parametrize("order", (2, 3, 4, 5))
def test_table_makes_the_same_guesses(saved, tmp_path, order):
    dev, test = ([row["tokens"] for row in saved[part]] for part in ("development", "test"))
    python = Calibrated(NgramTable(test[:200], order), dev, [saved["prompt_tokens"]] * len(dev))
    path = tmp_path / "table"
    path.write_bytes(table_bytes(python, 8192, {2: 0.0, 4: 0.16}))
    cpp, rng = native.Drafter(path), random.Random(1)
    same_guesses(python, cpp, (text[:n] for text in test[150:250] for n in range(1, len(text))))         # seen and unseen text
    same_guesses(python, cpp, ([rng.randrange(8192) for _ in range(rng.randint(0, 6))] for _ in range(2000)))
    assert (cpp.min_chance(2), cpp.min_chance(4)) == (0.0, 0.16)


def test_table_on_a_tiny_vocabulary(tmp_path):
    """Few tokens mean many repeated contexts and ties, which real text rarely has."""
    rng = random.Random(2)
    texts = [[1, *(rng.randrange(6) for _ in range(rng.randint(3, 40)))] for _ in range(200)]
    python = Calibrated(NgramTable(texts[:150], 5), texts[150:], [2] * 50)
    path = tmp_path / "table"
    path.write_bytes(table_bytes(python, 6, {}))
    same_guesses(python, native.Drafter(path), ([rng.randrange(6) for _ in range(rng.randint(0, 7))] for _ in range(5000)))


def test_damaged_tables_are_refused(saved, tmp_path):
    dev = [row["tokens"] for row in saved["development"]]
    data = table_bytes(Calibrated(NgramTable(dev, 5), dev, [8] * len(dev)), 8192, {})
    rng, path = random.Random(3), tmp_path / "table"
    broken = [b"", data[:50], data[:-8], data + bytes(8), b"x" + data[1:]]
    for _ in range(100):
        copy = bytearray(data)
        copy[rng.randrange(len(copy))] ^= 1 << rng.randrange(8)
        broken.append(bytes(copy))
    for content in broken:
        path.write_bytes(content)
        with pytest.raises(RuntimeError, match="guess table"):
            native.Drafter(path)


@pytest.mark.skipif(not FULL_TABLE.exists() or not study.REPLAYS.exists(), reason="needs build_drafter.py and the study's replays")
def test_full_table_repeats_the_study():
    """Every guess the study's 20 MB table made on its 300 test texts: how many were right, and the chance given to each."""
    replays = json.loads(study.REPLAYS.read_text(encoding="utf-8"))
    cpp = native.Drafter(FULL_TABLE)
    texts = [row["tokens"] for row in replays["test"]]
    got = study.replay(cpp, texts, [study.PROMPT_TOKENS] * len(texts))
    assert json.loads(json.dumps(got)) == replays["replays"]["ngram_20mb"][1]


def check_vocabulary(text: Text, path: Path, samples):
    path.write_bytes(vocabulary_bytes(text))
    cpp = native.Vocabulary(path)
    for sample in samples:
        ids = text.encode_story(sample)
        assert cpp.encode(sample.encode()) == ids, sample
        assert cpp.decode(ids).decode("utf-8", errors="ignore") == text.decode(ids)
    for bad in (b"\xff", b"abc\xc3", b"\xed\xa0\x80", b"\xc0\xaf", b"\xf5\x80\x80\x80"):
        with pytest.raises(RuntimeError, match="UTF-8"):
            cpp.encode(bad)


SAMPLES = ["", " ", "a", "Once upon a time", "  two  spaces\n\nand lines ", "caf\u00e9 \u201cquoted\u201d \u2014 na\u00efve", "\U0001F409 dragon \u4f60\u597d", "<0x41> <s> </s>",
           "Zzyzx quixotic antidisestablishmentarianism 1234567890 !@#$%^&*()"]


@pytest.mark.skipif(not (study.DATA / "tokenizer.bin").exists(), reason="run tools/llama2c/download.py")
def test_vocabulary_8192(tmp_path):
    rng = random.Random(4)
    stories = [s[:rng.randint(20, 300)] for s in rng.sample(study.stories(study.DATA / "TinyStories-train.slice.txt"), 200)]
    check_vocabulary(study.load_text(), tmp_path / "vocab", SAMPLES + stories)


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """The 260K model with a 128-token context, its vocabulary, and a guess table made from its own texts."""
    if not MODEL_260K.exists():
        pytest.skip("run tools/llama2c/download.py --only stories260K/")
    from bundle import bundle_bytes, load_export
    from tools.llama2c.tokenizer import Tokenizer
    folder = tmp_path_factory.mktemp("small")
    (folder / "model").write_bytes(bundle_bytes(load_export("260k"), 4, 128))
    text = Text(Tokenizer(MODEL_260K.with_name("tok512.bin"), 512), identity_map(512))
    (folder / "vocab").write_bytes(vocabulary_bytes(text))
    rng = random.Random(5)
    prompts = [[1, *(rng.randrange(259, 512) for _ in range(rng.randint(1, 12)))] for _ in range(600)]
    with native.Engine(folder / "model") as engine:
        texts = [study.greedy(engine, p) for p in prompts[:300]]
    table = Calibrated(NgramTable(texts[:250], 5), texts[250:], [2] * 50)
    (folder / "table").write_bytes(table_bytes(table, 512, {4: 0.1}))
    return folder, text, table, prompts[300:]


def test_text_equals_one_token_at_a_time(small):
    folder, _, table, prompts = small
    with native.Engine(folder / "model") as engine:
        expected = [study.greedy(engine, p) for p in prompts]
    for tokens in (1, 2, 4):
        got = run_check(folder / "model", folder / "table", [(128, p) for p in prompts], "--tokens-per-pass", tokens, "--min-chance", 0.1)
        assert [r["tokens"] for r in got["results"]] == expected
        assert all(r["same"] and not r["error"] and not r["retries"] for r in got["results"])
    assert sum(r["written"] for r in got["results"]) > 1.3 * sum(r["writing_passes"] for r in got["results"])


def test_passes_are_counted_like_the_study(small):
    """The same number of passes as the study's own replay, prompt by prompt."""
    folder, _, table, prompts = small
    with native.Engine(folder / "model") as engine:
        texts = [t for t, p in ((study.greedy(engine, p), p) for p in prompts) if len(t) > len(p)]
        starts = [len(p) for p in prompts if len(study.greedy(engine, p)) > len(p)]

    class Free:
        """Costs do not matter here, only the number of passes."""
        def cycles(self, *_args):
            return 0.0
    replayed = study.replay(table, texts, starts)
    for limit in (0.0, 0.1, 0.4):
        want = study.totals(replayed, starts, Free(), context=128, most=3, threshold=limit, rate=1, host_cycles=0)
        got = run_check(folder / "model", folder / "table", [(len(t), t[:n]) for t, n in zip(texts, starts)], "--like-study", "--min-chance", limit)
        assert [(r["written"], r["writing_passes"]) for r in got["results"]] == [(int(w), int(p)) for w, _, p in want]


def test_bad_line_never_changes_the_text(small):
    folder, _, _, prompts = small
    got = run_check(folder / "model", folder / "table", [(128, p) for p in prompts], "--faults", 0.2)
    assert all(r["same"] for r in got["results"])                                 # right, or right up to the error
    assert sum(r["retries"] for r in got["results"]) > 1000
    assert sum(not r["error"] for r in got["results"]) > 0.9 * len(prompts)


def test_chat_program(small, tmp_path):
    folder, text, _, _ = small
    prompt = "Once upon a time, Zo\u00eb"
    files = ["--model", folder / "model", "--table", folder / "table", "--vocab", folder / "vocab"]

    def chat(*args):
        return subprocess.run([str(CHAT), *map(str, args)], capture_output=True)
    with native.Engine(folder / "model") as engine:
        tokens = study.greedy(engine, text.encode_story(prompt))
    expected = text.token_bytes(tokens[1]).removeprefix(b" ") + b"".join(map(text.token_bytes, tokens[2:])) + b"\n"
    for options in ([], ["--tokens-per-pass", 1], ["--faults", 0.05]):
        done = chat(prompt, *files, *options)
        assert done.returncode == 0, done.stderr
        assert done.stdout == expected
        assert b"tokens per pass" in done.stderr
    for args, message in (([prompt, *files, "--port", "no-such-port"], b"cannot open serial port"), ([prompt, *files, "--tokens", 3], b"leaves no room"),
                          ([], b"usage"), ([prompt, *files, "--tokens", "x"], b"not a number"), (["word " * 200, *files], b"leaves no room"),
                          ([prompt, "--table", tmp_path / "missing", *files[4:]], b"cannot open")):
        done = chat(*args)
        assert done.returncode == 1 and message in done.stderr, (args, done.stderr)


@pytest.mark.skipif(not (RESULTS / "specdec_host.json").exists(), reason="run tools/specdec/check_host.py")
def test_saved_result_matches_the_study():
    saved, chosen = (json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8")) for name in ("specdec_host", "specdec_study"))
    assert saved["status"] == "pass"
    scenario = {128: "board flash", 96: "context 96"}
    for row in saved["compared_with_study"]:
        assert row["study"] == row["cpp"] and row["text_identical"]
        if row["prompts"] == "300 story openings":
            assert row["study"] == chosen["scenarios"][scenario[row["context"]]]["drafters"]["ngram_20mb"][str(row["tokens_per_pass_limit"])]["tokens_per_pass"]
    assert saved["as_used"]["identical_to_one_token_at_a_time"] == saved["as_used"]["prompts"] >= 400
    assert saved["bad_line"]["wrong_texts"] == 0 and saved["bad_line"]["retries"] > 100
