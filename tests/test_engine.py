"""The C++ engine must reproduce the NumPy reference exactly: every logit, at every position, with every kernel."""
import math
import random
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "decode"), str(ROOT / "tools" / "engine")]
import native  # noqa: E402
from firmware.host.numerics_v2 import fixed  # noqa: E402
from firmware.host.numerics_v2.runq_runtime import RunQIntegerLlama  # noqa: E402

MODEL_260K = ROOT / "models/llama2c/stories260K/stories260K.bin"
MODEL_15M = ROOT / "models/numerics_v2/gptq_qkv_wo_w2_int8_g32.npz"
LUTS = ROOT / "firmware/host/numerics_v2/luts"
KERNELS = ("scalar", "avx2", "avxvnni")

pytestmark = pytest.mark.skipif(not native.library_path().exists(), reason="C++ engine is not built")


def open_engine(path, **options):
    try:
        return native.Engine(path, **options)
    except RuntimeError as error:
        if "not available on this machine" in str(error):
            pytest.skip(str(error))
        raise


def reference_run(export, kv_bits, prompt, steps):
    """Greedy decode after the prompt: (tokens fed, logits per step)."""
    runtime = RunQIntegerLlama(export, LUTS, kv_bits=kv_bits)
    tokens, logits = [], []
    for position in range(steps):
        tokens.append(prompt[position] if position < len(prompt) else int(np.argmax(logits[-1])))
        logits.append(runtime.forward(tokens[-1], position))
    return tokens, np.stack(logits)


def test_arithmetic_matches_fixed_py():
    lib, rng = native.load_library(), random.Random(7)
    for _ in range(20000):
        x, shift = rng.randint(-(1 << rng.randint(1, 62)), 1 << rng.randint(1, 62)), rng.randint(0, 62)
        assert lib.utpu_rshift_rne(x, shift) == int(fixed.rshift_rne(x, shift)), (x, shift)
        half = (2 * rng.randint(-1000, 1000) + 1) << shift           # an exact tie
        if abs(half) < 1 << 62:
            assert lib.utpu_rshift_rne(half, shift + 1) == int(fixed.rshift_rne(half, shift + 1)), (half, shift + 1)
        d = rng.randint(1, 1 << rng.randint(1, 40))
        assert lib.utpu_div_rne(x, d) == int(fixed.div_rne(x, d)), (x, d)
    for d in (7, 64, 127, 288):
        edges = [0, 1, d // 2, d // 2 + 1, (1 << 31) - 1, 1 << 31, (1 << 31) + 1, 288 << 32]
        for v in [s * e for e in edges for s in (1, -1)] + [rng.randint(-(1 << rng.randint(1, 45)), 1 << rng.randint(1, 45)) for _ in range(5000)]:
            assert lib.utpu_div_const(v, d) == int(fixed.div_const_rne(v, d)), (v, d)
    for _ in range(20000):
        v = rng.randint(0, 1 << rng.randint(1, 63))
        assert lib.utpu_isqrt_shifted(v, 30) == math.isqrt(v << 30), v


@pytest.fixture(scope="module")
def bundles_260k(tmp_path_factory):
    if not MODEL_260K.exists():
        pytest.skip("run tools/llama2c/download.py --only stories260K/")
    from bundle import bundle_bytes, load_export
    export, folder = load_export("260k"), tmp_path_factory.mktemp("bundles")
    result = {}
    for kv_bits in (4, 8):
        path = folder / f"260k_kv{kv_bits}.utpu"
        path.write_bytes(bundle_bytes(export, kv_bits, 512))
        result[kv_bits] = (path, *reference_run(export, kv_bits, [1, 403, 260], 150))
    return result


@pytest.mark.parametrize("kernels", KERNELS)
@pytest.mark.parametrize("kv_bits", (4, 8))
def test_260k_every_logit(bundles_260k, kernels, kv_bits):
    path, tokens, expected = bundles_260k[kv_bits]
    with open_engine(path, kernels=kernels) as engine:
        for position, token in enumerate(tokens):
            best, logits = engine.forward([token])
            np.testing.assert_array_equal(logits[0], expected[position], err_msg=f"position {position}")
            assert best[0] == np.argmax(expected[position])


@pytest.mark.parametrize("threads", (1, 4))
@pytest.mark.parametrize("kv_bits", (4, 8))
def test_260k_batches_equal_single_tokens(bundles_260k, kv_bits, threads):
    """One pass over the weights for several tokens changes nothing, across value-block boundaries included."""
    path, tokens, expected = bundles_260k[kv_bits]
    rng = random.Random(3)
    with open_engine(path, threads=threads, max_batch=33) as engine:
        for _ in range(4):
            engine.truncate(0)
            while engine.position < len(tokens):
                begin = engine.position
                chunk = tokens[begin:begin + rng.randint(1, 33)]
                np.testing.assert_array_equal(engine.forward(chunk)[1], expected[begin:begin + len(chunk)])


def test_260k_rejected_drafts_leave_no_trace(bundles_260k):
    path, tokens, expected = bundles_260k[4]
    rng = random.Random(5)
    with open_engine(path) as engine:
        for position, token in enumerate(tokens):
            wrong = [rng.randrange(engine.vocab) for _ in range(rng.randint(1, 15))]
            logits = engine.forward([token, *wrong][:min(16, engine.max_seq - position)])[1]
            np.testing.assert_array_equal(logits[0], expected[position], err_msg=f"position {position}")
            engine.truncate(position + 1)


def test_errors_are_reported(bundles_260k, tmp_path):
    path = bundles_260k[4][0]
    with open_engine(path, max_batch=4) as engine:
        for bad in ([], [engine.vocab], [-1], [1] * 5):
            with pytest.raises(RuntimeError):
                engine.forward(bad)
        assert engine.position == 0
        with pytest.raises(RuntimeError):
            engine.truncate(1)
        for _ in range(engine.max_seq):
            engine.forward([1])
        with pytest.raises(RuntimeError, match="context is full"):
            engine.forward([1])
    data = path.read_bytes()
    for name, content in {"empty": b"", "magic": b"x" * len(data), "short": data[:-1], "long": data + b"\0", "header": data[:100]}.items():
        broken = tmp_path / name
        broken.write_bytes(content)
        with pytest.raises(RuntimeError):
            native.Engine(broken)
    with pytest.raises(RuntimeError):
        native.Engine(tmp_path / "missing")


@pytest.mark.skipif(not MODEL_15M.exists(), reason="run firmware.host.numerics_v2.export_config to export the 15M model")
@pytest.mark.parametrize("vocab_keep", (None, "idmap_8192.json"))
def test_15m_every_logit(tmp_path, vocab_keep):
    from bundle import bundle_bytes, load_export
    export = load_export("15m", ROOT / "tools/vocabprune/idmaps" / vocab_keep if vocab_keep else None)
    path = tmp_path / "15m.utpu"
    path.write_bytes(bundle_bytes(export, 4, 128))
    tokens, expected = reference_run(export, 4, [1, 300, 260], 128)
    for options in ({"kernels": "avx2"}, {"kernels": "avxvnni"}, {"threads": 4}):
        with open_engine(path, **options) as engine:
            for position, token in enumerate(tokens):
                np.testing.assert_array_equal(engine.forward([token])[1][0], expected[position], err_msg=f"{options} position {position}")
            engine.truncate(0)
            for begin in range(0, 128, 16):
                np.testing.assert_array_equal(engine.forward(tokens[begin:begin + 16])[1], expected[begin:begin + 16])
