# Faster attention, RMSNorm and SwiGLU

`rtl/vec2/` has pipelined versions of three units of the decoder. They have the ports and parameters of the originals in
`rtl/decode/` and return exactly the same numbers. Only the module names differ (`attention_fast`, `rmsnorm_fast`, `vec_alu_fast`),
so using them means changing three names in `top_decode.sv`.

**Result (calculated from simulated cycles): a pass over four tokens takes 22% less time, 1.28x as fast. A pass over one token gains
1.05x.** The weights are read once per pass, but this work is repeated for every token, so it matters most with several tokens.
These are speeds per pass, not tokens per second for a text.

## Cycles

Cycles per token for the 15M model, all six layers, mean over positions 0 to 127:

| step | original | fast | |
|---|---:|---:|---|
| Attention | 824,934 | 86,754 | 9.5x |
| RMSNorm (with the final quantization) | 238,896 | 29,531 | 8.1x |
| SwiGLU | 115,212 | 87,564 | 1.3x |
| RoPE | 36,312 | 25,944 | 1.4x |

The basis is a simulation of the whole decoder at positions 0 to 35. Attention's saving follows a fixed amount, plus one per block of 16
positions, plus one per position. That formula matches all 36 positions exactly, and positions 36 to 127 are calculated with it.

**SwiGLU could gain more, but not without changing the sequencer.** The unit can take an element every 5 cycles. `top_decode.sv` waits
for each result before it reads the next two operands, so only the shorter latency (13 cycles instead of 19) counts. A sequencer that
feeds it continuously would bring SwiGLU to about 23,000 cycles and the four-token pass to 1.30x. That sequencer does not exist.

Attention and RMSNorm need no change to get their full gain.

## How it works

- **Attention, scores.** One position enters every 6 cycles while earlier ones are still being multiplied and divided. The original
  finished each position first.
- **Attention, values.** A 4-bit code has only eight non-zero magnitudes. The division, the rounding to INT8 and the product
  with the probability depend only on the position and that magnitude. So each position needs eight results instead of 48, and eight elements
  per cycle look theirs up. With 8-bit codes the elements take the same path one at a time.
- **RMSNorm.** One pipelined multiplier replaces the 16-cycle sequential one. It also does the squares and the mean. An element comes
  back to it three times, 7 cycles apart, so a new element can start every 3 cycles.
- **Vector ALU.** The same idea with the existing multiplier, plus a small one for the sigmoid.

## Size

Estimated with Yosys, both versions with identical settings. No placement and no timing.

| unit, 15M shape | LUTs | DSPs | block RAMs |
|---|---:|---:|---:|
| Attention | -821 | -11 | -1.5 |
| RMSNorm | +204 | -4 | 0 |
| Vector ALU | -541 | +2 | 0 |
| **Together** | **-1,158** | **-13** | **-1.5** |

- **Do not read these as Vivado numbers.** For the original 15M attention Yosys counts 12,748 LUTs and 38 DSPs, while Vivado reported
  6,719 and 25. The real savings are probably smaller. For RMSNorm alone the two agree within 3% on LUTs and exactly on DSPs.
  For the 260K vector ALU they do not: 3,565 LUTs and 2 block RAMs in Yosys, 4,375 and none in Vivado.
- Attention needs fewer multipliers because one now does the work of three. One block RAM goes away because the value
  block holds 128 words instead of 768 and fits in LUT RAM. That would take the four-token budget from 71 to about 70 of 75.
- **Timing is unknown** until Vivado runs. Multiplier inputs and outputs are registered, and the long rounding shift is split over two cycles in
  attention and RMSNorm. The vector ALU keeps the original's one-cycle version.

## How it was checked

- Original and fast unit run in one simulation with the same operations, and every output must match: random and extreme values, zero and
  scales with the top bit set, shifts from 0 to 127, block edges, operations without a pause, resets in the middle, and
  inputs offered while a unit is busy. This includes inputs the model never produces, such as sums that overflow.
- The whole decoder with the three units gave the C++ engine's logits: 260K model with INT8 and with INT4
  KV cache (64 positions, 32,768 logits each), and 15M model with INT4 (36 positions, 1,152,000 logits).
- 21 planted faults, such as a table without its second half or a missing last element. Each was caught (one only in an earlier
  run, see below).
- The test found one real mistake during development: two SwiGLU elements 6 cycles apart collided in the multiplier.

**Not confirmed here.** Windows Smart App Control refuses some freshly built programs, and which ones changes from build to build:

- Attention alone in the 15M INT4 shape never ran. The 15M decoder run above and the same table path at two other sizes do cover it.
- Attention alone in the 260K INT4 shape and the `ATF_MUT_KSCALE` fault passed, but were blocked in the last run, after a change to the test
  program. So `bench/results/vec2.json` lists them as unconfirmed.

`.github/workflows/vec2.yml` runs everything except the 15M decoder on Linux. It has not run yet, because nothing was pushed.

## Rules for a caller

- `score_mult`, `score_shift`, `kv4` and the SwiGLU constants must not change while a unit is busy, and the running head's KV entries must
  not be written. `top_decode.sv` already keeps to this.
- With 4-bit codes, `HS / LANES` may be at most 8. The unit refuses to compile otherwise.

## Commands

```
python tools/vec2/check.py --faults --output build/vec2/check.json
python tools/vec2/cosim.py --model 260k        # needs the built C++ engine
python tools/vec2/area.py --yosys PATH/TO/yowasp-yosys --output build/vec2/area.json
python -m pytest tests/test_vec2.py
```

`tools/vec2/summary.py` collects the results in `bench/results/vec2.json`.
