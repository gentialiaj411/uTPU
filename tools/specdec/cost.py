"""Cycle model of one pass over the weights, for one or several tokens. Every constant comes from a saved RTL simulation.

A pass alternates matrix tiles and per-token vector work. Weights arrive at a fixed rate into the 4,096-byte prefetch FIFO.
  today        one tile buffer: fill it, compute it, fill the next. The FIFO keeps filling during compute.
  overlapped   two tile buffers: the next tile fills while the current one computes, or while vector work runs.
A pass over several tokens loads each tile once, computes it once per token, and repeats all vector work per token.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CLOCK = 50_000_000
FIFO = 4096 - 2
LAYERS, DIM, HIDDEN = 6, 288, 768
RESULT_IDEAL = ROOT / "bench/results/decode_e2e_rtl_15m_kv4_p1.json"
UART_CYCLES_PER_BYTE = CLOCK * 10 / 115200          # 8N1: ten bit times per byte
STEPS = 11                                           # busy_cycles_by_step covers eleven tokens, positions 0 to 10


def tile_bytes(columns: int, int4: bool) -> int:
    return -(-columns // 32) * 16 * 3 + 16 * (columns // 2 if int4 else columns)


# (name, rows, columns, INT4 codes)
ATTENTION = (("wq", DIM, DIM, False), ("wk", DIM, DIM, False), ("wv", DIM, DIM, False))
MATRICES = {name: (rows, columns, int4) for name, rows, columns, int4 in
            (*ATTENTION, ("wo", DIM, DIM, False), ("w1", HIDDEN, DIM, True), ("w3", HIDDEN, DIM, True), ("w2", DIM, HIDDEN, False))}
LAYER = ("rms_att", "quant_att", "wq", "wk", "wv", "rope_q", "rope_k", "kv_store", "attention", "quant_o", "wo", "add_o",
         "rms_ffn", "quant_ffn", "w1", "w3", "swiglu", "quant_h", "w2", "add_ffn")


class Costs:
    def __init__(self, vocab: int = 8192, attention_extra=None, vector_speedup: float = 1.0):
        """attention_extra[p]: cycles a token at position p takes beyond one at position 0, all layers together."""
        busy = json.loads(RESULT_IDEAL.read_text(encoding="utf-8"))["busy_cycles_by_step"]
        self.vocab, self.vector_speedup = vocab, vector_speedup
        self.extra = attention_extra
        self.tiles = {n: (rows + 15) // 16 for n, (rows, _, _) in MATRICES.items()}
        self.bytes = {n: tile_bytes(columns, int4) for n, (_, columns, int4) in MATRICES.items()}
        self.tiles["classifier"], self.bytes["classifier"] = vocab // 16, tile_bytes(DIM, True)
        # At one byte per cycle a tile costs its bytes plus its compute, so the compute is what is left over.
        self.compute = {n: busy[n] / STEPS / LAYERS / self.tiles[n] - self.bytes[n] for n in MATRICES}
        self.compute["classifier"] = busy["classifier"] / STEPS / (32000 // 16) - self.bytes["classifier"]
        self.vector = {n: busy[n] / STEPS / LAYERS for n in LAYER if n not in MATRICES}
        self.vector["attention"] -= sum(attention_extra[:STEPS]) / STEPS / LAYERS          # now the cost at position 0
        self.embed = busy["embed"] / STEPS
        self.final = (busy["rms_final"] + busy["quant_final"]) / STEPS
        self.gamma = 2 * DIM                                                               # RMSNorm weights, read as it runs

    @property
    def stream_bytes(self) -> int:
        layer = sum(self.tiles[n] * self.bytes[n] for n in MATRICES) + 2 * self.gamma
        return LAYERS * layer + self.gamma + self.tiles["classifier"] * self.bytes["classifier"] + DIM // 2 + 9 * 5

    def _work(self, name: str, position: int, count: int) -> float:
        cycles = self.vector[name] * count
        if name == "attention":
            cycles += sum(self.extra[position:position + count]) / LAYERS
        return cycles / self.vector_speedup

    @lru_cache(maxsize=None)
    def cycles(self, position: int, count: int = 1, rate: float = 0.5, overlap: bool = True, fifo: int = FIFO) -> float:
        """Cycles for tokens at position .. position+count-1, from start to the last logit."""
        run = _Pass(rate, overlap, fifo)
        run.vector(self.embed * count)
        for _ in range(LAYERS):
            for name in LAYER:
                if name in MATRICES:
                    run.matrix(self.tiles[name], self.bytes[name], self.compute[name] * count)
                else:
                    run.vector(self._work(name, position, count), self.gamma if name.startswith("rms") else 0)
        run.vector(self.final * count / self.vector_speedup, self.gamma)
        run.matrix(self.tiles["classifier"], self.bytes["classifier"], self.compute["classifier"] * count)
        return run.now


class _Pass:
    """now is when the arithmetic is next free; loader is when the loader is next free. The FIFO level is known at loader."""

    def __init__(self, rate: float, overlap: bool, fifo: int):
        self.rate, self.overlap, self.fifo = rate, overlap, fifo
        self.now = self.loader = self.level = 0.0
        self.free = [0.0, 0.0]            # when each tile buffer can be refilled

    def _load(self, start: float, size: float) -> float:
        """Move size bytes out of the FIFO from start, at most one per cycle. Returns when the last one leaves."""
        start = max(start, self.loader)
        self.level = min(self.fifo, self.level + self.rate * (start - self.loader))
        drain = size * (1 - self.rate)
        if self.level >= drain:
            self.level, end = self.level - drain, start + size
        else:
            self.level, end = 0.0, start + (size - self.level) / self.rate
        self.loader = end
        return end

    def vector(self, cycles: float, streamed: float = 0) -> None:
        end = self.now + cycles
        if streamed:                       # RMSNorm reads its weights a few at a time, far slower than they arrive
            self._load(self.now, 0)
            self.level = max(0.0, self.level - streamed)
        self.now = end

    def matrix(self, tiles: int, size: int, compute: float) -> None:
        for _ in range(tiles):
            if self.overlap:
                loaded = self._load(self.free[0], size)
                self.now = max(self.now, loaded) + compute
                self.free = [self.free[1], self.now]
            else:
                self.now = self._load(self.now, size) + compute


def fast_costs(vocab: int, extra: list[int], units: dict, feeder: bool = False) -> Costs:
    """The same model with the fast vector units. `units` is vec2.json["measured"]["units_15m"]: cycles saved, from RTL simulation. RMSNorm: per
    call. RoPE, SwiGLU and embedding: per number. Attention: per token and all layers, a fixed part, one per block of 16 positions, one per position.
    feeder: as if the sequencer kept the SwiGLU unit busy, which it does not."""
    fixed, block, each = units["attention"]
    saved = [fixed + block * (p // 16 + 1) + each * (p + 1) for p in range(len(extra))]
    costs = Costs(vocab, extra)
    costs.extra = [e - (s - saved[0]) for e, s in zip(extra, saved)]
    costs.vector["attention"] -= saved[0] / LAYERS
    for name in ("rms_att", "rms_ffn"):
        costs.vector[name] -= units["rmsnorm"]
    for name in ("rope_q", "rope_k"):
        costs.vector[name] -= DIM // 2 * units["rope"]
    costs.vector["swiglu"] = HIDDEN * units["swiglu_interval"] + 20 if feeder else costs.vector["swiglu"] - HIDDEN * units["swiglu"]
    costs.final -= units["rmsnorm"]
    costs.embed -= DIM * units["embed"]
    return costs


def frame_cycles(count: int) -> float:
    """The link with the new controller: M and m frames also for a single token, because the client uses nothing else on it."""
    return UART_CYCLES_PER_BYTE * (7 + 2 * count + 15)


def link_cycles(count: int) -> float:
    """Serial link for one pass, both ways. Today: T frame 6 bytes, R reply 11. Several tokens: the M and m frames of
    docs/SERIAL_BATCH_PROTOCOL.md, 7 bytes plus two per token out and 15 back."""
    return UART_CYCLES_PER_BYTE * (17 if count == 1 else 7 + 2 * count + 15)
