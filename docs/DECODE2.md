# The second decoder, `rtl/decode2`

Same results as `rtl/decode`, rebuilt so that several tokens per pass can be added next. It still runs one token per pass.
`rtl/decode` stays as it was, because its Vivado results are the ones the README quotes. **`rtl/decode2` has never been through Vivado
or run on a board.** The lookup tables are shared: both read `rtl/decode/luts`.

| change | where | why |
|---|---|---|
| Declarations moved up, enum casts made explicit | `top_decode.sv`, `vec_alu.sv`, `attention.sv` | Icarus 13 and Yosys refuse the first design |
| Flash FIFO of 16 KiB instead of 4 (`FIFO_DEPTH`) | `top_decode.sv` | The flash keeps loading weights during vector work |
| Intermediate vectors share space: 1,824 words per token instead of 3,264 | `sa` in `top_decode.sv`, `scratch_ram.sv` | Saves about 2 block RAMs now, more with several tokens |
| KV scales stored in 24 bits (`KV_SCALE_BITS`) | `attention.sv` | A cache word is then 216 bits, exactly three block RAM slices. Saves 2.5 |
| `kv_scale_err` output | `attention.sv` | A scale that does not fit raises it until reset, so other weights cannot fail silently |
| `TOKENS` and `slot` | `top_decode.sv` | Size and select the per-token memories: scratch, input codes, input scales. `slot` stays 0 until step 4b |

## Checked in simulation

`tools/engine/check_decode2.py` runs all of this and writes `bench/results/decode2_check.json`. Every logit is compared with the C++
engine. "Flash model" means the real reader and pad registers in front of the timed flash chip model, about half a byte per cycle.

| run | logits compared | wrong | cycles |
|---|---:|---:|---|
| 260K, all 64 positions, ideal stream | 32,768 | 0 | same as the first design at every position |
| the same with a 4 KiB FIFO and 32-bit scales | 32,768 | 0 | same as the first design at every position |
| 260K, all 64 positions, flash model | 32,768 | 0 | 1.115x faster |
| the same with memories for four tokens, a different slot each pass | 32,768 | 0 | same as with one slot |
| 15M, 8,192-token vocabulary, 4 positions, flash model | 32,768 | 0 | 1.0255x faster |
| 15M, full vocabulary, 3 positions, ideal stream | 96,000 | 0 | same as the saved run of the first design |

The fixed copy was also compared before any other change: same logits and cycles at all 64 positions, with both streams.

**Planted faults: 10 of 11 caught.** Windows blocked the program for the last one (`xb_placed_over_x`), so it has not run and the
result file says "incomplete". Logits alone are not enough:
- A FIFO that stops at its old size gives right answers. Only the cycle count shows it.
- Token slots that overlap by one word also give right answers while one token runs at a time. A built-in check catches it.

The built-in checks (`DECODE_CHECK`, simulation only) remember which buffer of which token wrote each scratch word, and report any read
of a word that another buffer has taken, any write outside the token's own space, and any FIFO overflow or leftover weights.

## Speed against the prediction

15M model with 8,192 tokens of vocabulary, flash model, clock cycles per token:

| | first design | second design | speedup |
|---|---:|---:|---:|
| Predicted, positions 0 to 3 | 13,564,531 | 13,226,441 | 1.0256x |
| **Simulated, positions 0 to 3** | **13,564,850** | **13,227,033** | **1.0255x** |
| Predicted, whole 128-token context | 14,324,977 | 13,920,631 | 1.029x |

- **There is no real gap.** The "1.03x" in the study is an average over a whole story. The first four positions gain slightly less.
- **Early on, nothing more can be gained.** The flash needs 6,613,245 bytes / 0.5 = 13,226,490 cycles. The simulation is 543 cycles above that,
  and the FIFO never fills (peak 11,519 bytes). Only fewer bytes per token or a faster flash would help, which is why step 4b shares one pass.
- **Later positions are predicted, not simulated.** Attention then takes longer than the FIFO can cover, so the flash pauses again. Loading
  without any pause would give 1.083x over the whole context.
- The 260K model gains more (1.115x) because it does more vector work per weight byte.
- On an ideal stream of one byte per cycle there is no gain: the flash is then never the one to wait for.

## Size

Yosys, synthesis only (`tools/engine/yosys_count.py`), 15M model with a 128-token context, decoder alone:

| | LUTs | flip-flops | DSPs | block RAMs |
|---|---:|---:|---:|---:|
| First design, Vivado (placed and routed) | 20,300 | 9,221 | 73 | 67 |
| First design, Yosys | 21,163 | 13,995 | 106 | 69.5 |
| Second design, Yosys | 21,092 | 14,045 | 105 | 68.5 |
| Second design with memories for four tokens, Yosys | 22,032 | 14,219 | 105 | 74.5 |

- **Yosys is good enough for block RAMs and LUTs, not for DSPs or flip-flops.** It counts 2.5 more block RAMs on the first design. It puts the
  position (RoPE) table in block RAM (3), which Vivado builds from LUTs, and packs the old scratch half a block tighter.
- **On Vivado's scale the second design should need about 65.5 blocks:** 67, less 2.5 (KV scales), less 2 (scratch), plus 3 (FIFO). Yosys shows
  1 fewer instead of 1.5, because it already packed the old scratch into 3.5 blocks.
- **Memories for four tokens add 6 blocks in Yosys, 5.5 in the [budget](SPECDEC_MEMORY_BUDGET.md).** Yosys spends a whole block on the last scratch
  bank, where Vivado can use half. The budget's 71 still looks right, and still needs Vivado.
- The 260K design: 15,513 LUTs, 73 DSPs and 12 blocks in Vivado, about 12,500, 102 and 14 in Yosys. LUT counts can be 20% off.
