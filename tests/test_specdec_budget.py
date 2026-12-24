"""The memory budget must reproduce the implemented design, and the serial examples must be right."""
import json
import re

import pytest

from tools.specdec import budget
from tools.specdec.cost import LAYER, UART_CYCLES_PER_BYTE, link_cycles

ROOT = budget.ROOT


def test_sizing_rules_reproduce_the_implemented_design():
    today = budget.memories(1, 128, shared=False, short_scales=False)
    assert today['KV cache'] == 56.5                      # docs/r3_progress.md: 57.5 with the value block
    assert sum(today.values()) + 0.5 == budget.TODAY      # the report has 4 blocks of scratch, explicit banks need 3.5
    implemented = json.loads((ROOT / 'bench/results/pruned_ddr_impl.json').read_text())
    assert implemented['bram36_equiv'] == budget.TODAY and implemented['bram36_physical_limit'] == budget.AVAILABLE


def test_shared_scratch_never_loses_a_live_value():
    assert tuple(step for step, _, _ in budget.STEPS) == LAYER
    assert budget.conflicts(budget.TODAY_LAYOUT) == [] and budget.conflicts(budget.SHARED_LAYOUT) == []
    assert budget.words(budget.SHARED_LAYOUT) == 1824
    for name, clash in (('XB', 'Q'), ('K', 'Q'), ('H3', 'H1'), ('T', 'X')):      # the check must notice bad layouts
        bad = budget.SHARED_LAYOUT | {name: (budget.SHARED_LAYOUT[clash][0], budget.SHARED_LAYOUT[name][1])}
        assert budget.conflicts(bad), (name, clash)


@pytest.mark.skipif(not (ROOT / 'models/numerics_v2/gptq_qkv_wo_w2_int8_g32.npz').exists(), reason='the 15M export is missing')
def test_kv_scales_fit_in_24_bits():
    assert budget.kv_scale_bound() < 1 << 24


def test_recommended_option():
    saved = json.loads((ROOT / 'bench/results/specdec_memory_budget.json').read_text())
    option, = (o for o in saved['options'] if (o['tokens'], o['context'], o['fifo_kib'], o['second_tile_buffer']) == (4, 128, 16, False))
    assert option['bram36'] == sum(budget.memories(4, 128, 4).values()) == 71


def _crc16(data):
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = (crc << 1 ^ 0x1021 if crc & 0x8000 else crc << 1) & 0xFFFF
    return crc


def test_serial_examples():
    """engine/tests/host_test.cpp checks the C++ code against the same table. This checks the table itself."""
    page = (ROOT / 'docs/SERIAL_BATCH_PROTOCOL.md').read_text(encoding='utf-8')
    rows = re.findall(r'^\| (\w[\w ]*?)(?::[^|]*)? \| `((?:[0-9a-f]{2} )*[0-9a-f]{2})` \|$', page, re.M)
    frames = {name: bytes.fromhex(f) for name, f in rows}
    assert len(frames) == 10 and _crc16(b'123456789') == 0x29B1
    for name, frame in frames.items():
        if frame[0] not in b'Mmi':
            continue
        assert (_crc16(frame) == 0) == (name != 'Damaged frame')          # high byte first, so a whole frame gives zero
        if frame[0] == ord('M'):
            count, given = frame[1] & 15, frame[1] >> 4
            assert 1 <= given <= count and len(frame) == 6 + 2 * count
    assert frames['Guesses'][3] == frames['Guesses reply'][1]             # the tag
    assert link_cycles(4) == pytest.approx((len(frames['Guesses']) + len(frames['Guesses reply'])) * UART_CYCLES_PER_BYTE)
