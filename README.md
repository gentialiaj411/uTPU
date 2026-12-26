# uTPU: an LLM decoder for a small FPGA, checked bit for bit

[![Decoder](https://github.com/gentialiaj411/uTPU/actions/workflows/decoder.yml/badge.svg)](https://github.com/gentialiaj411/uTPU/actions/workflows/decoder.yml)

uTPU runs Karpathy's 15M-parameter [stories15M](https://github.com/karpathy/llama2.c) (Llama architecture: RMSNorm, RoPE,
multi-head attention, SwiGLU) on a Spartan-7 xc7s50, an FPGA with 337 KB of block RAM. The integer model is 12 MB, so the
weights stream from the board's flash chip for every token. The KV cache, activations and all arithmetic stay on chip.

In simulation, every logit from the hardware design matches an integer reference model exactly.

**Status:** simulated and placed-and-routed. It has not run on the physical board yet.

```text
 S25FL128S flash (16 MB)                     xc7s50 @ 50 MHz
 weights --DDR quad SPI, 25 MB/s--> qspi_reader -> 4 KiB FIFO -> top_decode (fixed-function sequencer)
                                                                  |- gemv_unit: 16 lanes, INT4/INT8 weights
                                                                  |- rmsnorm, act_quant, vec_alu (RoPE, SwiGLU, residual)
                                                                  |- attention: on-chip INT4 KV cache, integer softmax
 host PC <------------- UART ------------- board_ctrl <---------- classifier + argmax -> token
```

## Speed

Cycle counts are measured in RTL simulation; tok/s is 50 MHz divided by cycles.

| stories15M configuration | steps simulated | cycles/token | tok/s |
|---|---:|---:|---:|
| Full vocabulary, flash model | 11 | 21,744,985 | 2.30 |
| **8,192-token vocabulary, flash model** | 3 | **13,559,450** | **3.69** |
| Full vocabulary, ideal 1 byte/cycle weight stream | 11 | 12,338,619 | 4.05 |
| 8,192-token vocabulary, ideal 1 byte/cycle weight stream | 3 | 7,734,699 | 6.46 |

These runs cover the first few positions of a story. Attention cost grows with position, so later tokens are slower.

### Where the time goes

**The design is limited by weight bandwidth.** Each token streams 10,684,413 bytes at half a byte per cycle, which accounts for
98% of the full-vocabulary run. In the classifier, a tile of weights takes about 5,470 cycles to arrive and 288 to use, so the
multipliers are busy about 5% of the time.

The ideal-stream rows are not a compute limit. The engine has one tile buffer, filled one byte per cycle, and it loads and
computes in turn. Going faster means getting more tokens out of each pass over the weights, not adding multipliers.

## Quality

Perplexity on 50,000 TinyStories validation tokens, 128-token context:

| | perplexity |
|---|---:|
| Float model | 3.043 |
| Board configuration (INT4/INT8 weights, INT4 KV cache) | 3.437 |

The board configuration is 12.9% worse than float, which misses the project's original target of 8%. The INT4 KV cache is what
lets a 128-token context fit on chip. Cutting the vocabulary to 8,192 tokens costs a further 0.36% in bits per byte.

## How it is verified

- **Unit level:** each block is bit-exact against the integer runtime, using captures from real decodes plus rounding-tie and range cases.
- **End to end:** every logit, token and argmax is compared, through both an ideal stream and a datasheet-based flash model.
- **Lockstep:** the [C++ engine](engine/README.md) matches the integer runtime exactly and runs beside the simulated hardware, comparing every logit as it appears.
- **Fault injection:** 109 deliberate RTL bugs. 99 are caught, and the other 10 have a written argument that they cannot change behavior.
- **Provenance:** each result records hashes of the sources that produced it. `tools/decode_gate.py` fails if any of them changed.
- **README numbers:** the speed and quality figures above are checked against the saved results by `firmware/host/test_claim_drift.py`.

Place-and-route at 50 MHz meets timing with 67 of 75 block RAMs, 73 of 120 DSPs and 64% of LUTs.

## Try it

Simulate the 260K-parameter version of the decoder. You need Python 3.11, a C++ compiler and Verilator 5:

```bash
pip install -r requirements-decoder.txt
python tools/llama2c/download.py --only stories260K/
python tools/decode/gen_luts.py
python tools/ci/native_sim.py tools/decode/run_decode_rtl.py --model 260k --output build/ci/e2e.json
```

A pass prints `"status": "pass"` with 0 mismatches. Add `--define GEMV_MUTATE` to break one lane and watch it fail. On Windows,
install the compiler and Verilator through MSYS2 and put `C:\msys64\ucrt64\bin` and `C:\msys64\usr\bin` on PATH.

The 15M model, synthesis and board steps are in [docs/REPRODUCE_DECODE.md](docs/REPRODUCE_DECODE.md) and
[docs/BRINGUP_BOOLEAN.md](docs/BRINGUP_BOOLEAN.md).

## Design studies

| idea | result | decision |
|---|---|---|
| [Smaller vocabulary](docs/VOCAB_PRUNE_STUDY.md) | 1.60x faster, 0.36% worse bits per byte | Adopted |
| [Speculative decoding](docs/SPECDEC_STUDY.md) | 1.91x faster with four tokens per pass and [faster vector units](docs/VEC2.md) (calculated from [simulated cycles](docs/DECODE2.md); 1.80x on unfamiliar prompts; assumes 50 MHz, which the new units have not been shown to reach) | Adopted. The [joined design](docs/JOINED.md) works in simulation with the real PC code. Never through Vivado or on a board |
| [INT4 for more weights](docs/INT4_STUDY.md) | 25% fewer bytes, 4.9% worse bits per byte | Rejected without retraining |
| [Weight compression](docs/WEIGHT_COMPRESSION_STUDY.md) | 5.7% faster at best with the small vocabulary | Rejected |
| [Faster flash clock](docs/QSPI_FASTCLK_STUDY.md) | Could double bandwidth, needs calibration on the board | Waiting for the board |

## Repository map

| path | contents |
|---|---|
| `rtl/decode/`, `rtl/board/` | The LLM decoder and its board wrapper |
| `rtl/decode2/` | [Second decoder](docs/DECODE2.md), 1 to 4 tokens per pass. Simulation only |
| `rtl/board2/`, `tools/board2/` | [The joined design](docs/JOINED.md): serial controller, second decoder and flash reader, with whole-system tests. Simulation only |
| `engine/`, `tools/engine/` | C++ engine with AVX2 and AVX-VNNI kernels, its Python binding and the hardware co-simulation. Also the [PC side of speculative decoding](engine/README.md#the-pc-side-of-the-board) |
| `firmware/host/numerics_v2/` | Integer reference model, quantization and export |
| `tools/decode/`, `tools/board/` | Verification runners, evidence gate, board programming and host client |
| `docs/` | [Microarchitecture](docs/decode_engine.md), [numerics](docs/numerics_v2.md), studies, [known issues](docs/KNOWN_ISSUES.md) |
| `bench/results/` | Saved results behind the numbers here |
| `archive/compiler_lab/` | [Phase one](archive/compiler_lab/README.md): an ML compiler and custom instruction set, not used by the decoder |
| `archive/sprint/` | Old engineering logs |
