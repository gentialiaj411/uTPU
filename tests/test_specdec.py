"""Speculative decoding: rollback in the reference model, the cycle model, the drafters and the replay shortcut."""
import json

import numpy as np
import pytest

from firmware.host.numerics_v2.specdec_verify import verify_k
from tools.decode.harness import ROOT, load_runtime_260k
from tools.specdec.cost import Costs, link_cycles
from tools.specdec.drafters import Best, ContextCopy, NgramTable
from tools.specdec import study
from firmware.host.numerics_v2.runq_runtime import RunQIntegerLlama


needs_15m = pytest.mark.skipif(not (ROOT / 'models/numerics_v2/gptq_qkv_wo_w2_int8_g32.npz').exists(), reason='the 15M export is missing')
RESULTS = ROOT / 'bench/results'


def _rt15():
    pay = np.load(ROOT / 'models/numerics_v2/gptq_qkv_wo_w2_int8_g32.npz', allow_pickle=True)['payload'][0]
    pay.pop('dynamic_base_scales', None)
    return RunQIntegerLlama(pay, ROOT / 'firmware/host/numerics_v2/luts', kv_bits=4)


@needs_15m
def test_verify_k_lossless_and_rollback():
    rt = _rt15()
    prompt = [1, 9038, 2501, 263]
    for p, tok in enumerate(prompt[:-1]):
        rt.forward_argmax(tok, p, 4096)
    # At position 3, a deliberately wrong first draft exercises rollback.
    pos = len(prompt) - 1
    baseline = _rt15()
    for p, tok in enumerate(prompt[:-1]):
        baseline.forward_argmax(tok, p, 4096)
    expected = baseline.forward_argmax(prompt[-1], pos, 4096)
    before = (rt.key_code.copy(), rt.key_scale.copy(), rt.value_code.copy(), rt.value_scale.copy())
    got = verify_k(rt, pos, [expected, 0, 1, 2], token=prompt[-1])
    assert got['output'][0] == expected
    assert got['accepted'] == [expected]
    # State is after the accepted prefix, not after rejected speculative work.
    assert np.array_equal(rt.key_code, baseline.key_code)
    assert np.array_equal(rt.key_scale, baseline.key_scale)
    assert np.array_equal(rt.value_code, baseline.value_code)
    assert np.array_equal(rt.value_scale, baseline.value_scale)


@needs_15m
def test_verify_k_matches_plain_greedy_for_multiple_k():
    prompts = [[1, 9038, 2501, 263], [1, 3118], [1, 9038, 2501, 263, 931]]
    for prompt in prompts:
        pos = len(prompt) - 1
        for k in (1, 2, 3, 4):
            rt = _rt15()
            for p, tok in enumerate(prompt[:-1]):
                rt.forward_argmax(tok, p, 4096)
            # Use plain greedy successors as the draft; this is the all-match path.
            tmp = _rt15()
            for p, tok in enumerate(prompt[:-1]):
                tmp.forward_argmax(tok, p, 4096)
            drafts, prev = [], prompt[-1]
            for i in range(k):
                nxt = tmp.forward_argmax(prev, pos + i, 4096)
                drafts.append(int(nxt)); prev = int(nxt)
            got = verify_k(rt, pos, drafts, token=prompt[-1])
            assert got['accepted'] == drafts
            assert got['output'] == drafts + [got['token']]


def _extra():
    return study.attention_extra(RESULTS / 'decode_position_cycles.json')


@pytest.mark.parametrize('vocab,rate,steps,artifact', (
    (32000, 1.0, 11, 'decode_e2e_rtl_15m_kv4_p1'), (32000, 0.5, 11, 'decode_e2e_rtl_15m_kv4_p1_qspiddr'),
    (8192, 1.0, 3, 'vocab_prune_rtl'), (8192, 0.5, 3, 'vocab_prune_ddr_rtl')))
def test_cost_model_reproduces_simulated_cycles(vocab, rate, steps, artifact):
    """Only the first row was used to set constants. The other three are predictions."""
    measured = json.loads((RESULTS / f'{artifact}.json').read_text())
    costs = Costs(vocab, _extra())
    if 'stream_bytes_per_token' in measured:
        assert costs.stream_bytes == measured['stream_bytes_per_token']
    predicted = sum(costs.cycles(p, 1, rate, False) for p in range(steps)) / steps
    assert predicted == pytest.approx(measured['cycles_per_token_mean'], rel=2e-4)


def test_cost_model_reproduces_every_position():
    cycles = json.loads((RESULTS / 'decode_position_cycles.json').read_text())['cycles_by_position']
    costs = Costs(32000, _extra())
    for position, measured in enumerate(cycles):
        assert costs.cycles(position, 1, 1.0, False) == pytest.approx(measured, rel=2e-4), position


def test_cost_model_limits():
    costs = Costs(8192, _extra())
    for rate in (0.5, 1.0):
        previous = 0
        for count in range(1, 9):
            cycles = costs.cycles(20, count, rate)
            assert cycles > previous and cycles >= costs.stream_bytes / rate * 0.999      # never faster than the flash
            assert cycles < count * costs.cycles(20 + count, 1, rate) or count == 1       # one load serves every token
            previous = cycles
        assert costs.cycles(20, 1, rate) <= costs.cycles(20, 1, rate, False)
    assert link_cycles(1) == pytest.approx(17 * 10 * 50e6 / 115200)


def test_ngram_table_picks_the_most_frequent_successor_within_a_story():
    table = NgramTable([[1, 5, 6, 7], [1, 5, 6, 7], [1, 5, 6, 8], [9, 5, 6, 8], [2, 3]], 4, minimum=2)
    assert table.next([1, 5, 6])[0] == 7               # three-token match: 7 twice, 8 once
    assert table.next([9, 5, 6])[0] == 7               # seen once, so it falls back to (5, 6), where the lower id wins the tie
    assert table.next([8]) is None and table.next([7]) is None     # nothing crosses from one story into the next
    assert [t for t, _ in table.propose([1], 3)] == [5, 6, 7]


def test_context_copy_and_mixing():
    copy = ContextCopy()
    assert [t for t, _ in copy.propose([1, 4, 5, 6, 9, 4, 5], 3)] == [6, 9, 4]
    assert copy.propose([1, 2, 3], 3) == []

    class Fixed:
        def __init__(self, table):
            self.name, self.table = 'fixed', table

        def propose(self, tokens, count):
            return [(self.table[len(tokens)][0], self.table[len(tokens)][1])] if len(tokens) in self.table else []
    mixed = Best([Fixed({1: (10, 0.9), 2: (11, 0.2)}), Fixed({1: (20, 0.5), 2: (21, 0.6)})], 'mixed')
    assert mixed.propose([1], 3) == [(10, 0.9), (21, 0.6)]


@pytest.fixture(scope='module')
def saved():
    return json.loads((RESULTS / 'specdec_sequences.json').read_text())


def test_prompts_are_disjoint_and_covered(saved):
    keys = [tuple(row['tokens'][:saved['prompt_tokens']]) for row in saved['development'] + saved['test']]
    assert len(set(keys)) == len(keys) == study.DEV + study.TEST
    assert all(len(row['tokens']) <= saved['context'] for row in saved['test'])


@pytest.mark.skipif(not study.library_path().exists() or not study.EXPORT.exists(), reason='needs the C++ engine and the 15M export')
def test_replay_matches_real_multi_token_passes(saved):
    """Run the engine the way the board would: several tokens per pass, rejected ones dropped. The text must not change."""
    table = NgramTable([row['tokens'] for row in saved['development']], 4)
    rows = [row['tokens'] for row in saved['test'][:6]]
    replays, start = study.replay(table, rows, [saved['prompt_tokens']] * len(rows)), saved['prompt_tokens']
    with study.Engine(study.target_bundle(), max_batch=16) as engine:
        for tokens, replayed in zip(rows, replays):
            engine.truncate(0)
            engine.forward(tokens[:start - 1])
            text, accepted_counts = tokens[:start], []
            while len(text) < len(tokens):
                guesses = [t for t, _ in table.propose(text, min(3, len(tokens) - 1 - len(text)))]
                best = engine.forward([text[-1], *guesses])[0]
                accepted = 0
                while accepted < len(guesses) and guesses[accepted] == best[accepted]:
                    accepted += 1
                assert accepted == min(replayed[len(text)][0], len(guesses))
                engine.truncate(len(text) + accepted)
                text += [*guesses[:accepted], int(best[accepted])]
                accepted_counts.append(accepted)
            assert text == tokens
            assert sum(accepted_counts) > 0
