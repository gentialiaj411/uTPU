# The second decoder, `rtl/decode2`

Same results as `rtl/decode`, but one pass over the weights can serve 1 to 4 tokens. `rtl/decode` stays as it was, because its Vivado
results are the ones the README quotes. **`rtl/decode2` has never been through Vivado or run on a board.** The lookup tables are shared:
both read `rtl/decode/luts`.

## Several tokens per pass

Reading the weights from flash takes most of a pass. So the PC guesses the next tokens, the decoder checks up to four in one pass, and
the PC keeps the guesses that match ([study](SPECDEC_STUDY.md)).

- **Each weight tile is loaded once and used for every token of the pass.** Then the next tile overwrites it. The loop is `G_START` to
  `G_WRITE` in `top_decode.sv`, and `slot` is the token at work.
- **Every step finishes for all tokens before the next step starts.** All tokens store their KV entries before attention begins, so a
  token sees the ones before it. Attention reads up to the token's own position, so it never sees the ones after it.
- **Rejected tokens need no cleanup.** Only the KV cache outlives a pass. The next pass starts at the first rejected position and
  overwrites it before anything reads it.
- **RMSNorm weights come once per pass.** The first token reads them from the stream, and the others reuse the unit's copy (`gamma_keep`).
- `TOKENS` sets the most tokens per pass (1 to 4) and the memory for them. `count` chooses how many a pass uses.

| signal | meaning |
|---|---|
| `start`, `count`, `pos`, `tokens` | Request, taken while `busy` is low. Token `i` is `tokens[16*i +: 16]`, at position `pos + i` |
| `res_valid`, `res_token`, `res_logit` | One result per token, in order: the model's choice after that token, and its logit |
| `done` | Comes with the last result. A request that does not fit gets `done` without results and changes nothing |
| `logit_valid`, `logit_slot`, `logit_idx`, `logit_val` | Every logit of every token |
| `kv_scale_err` | A KV scale did not fit its 24 bits. Survives an abort, clears when a text starts at position 0 |
| `rst` | Also aborts a pass. The KV cache stays, so the pass can be repeated from the same `pos` |

**Connecting the serial controller (`rtl/board2`):** requests and results match its interface document. Two things to know:
`logit_valid` rises for every token, so connect `logit_valid && logit_slot == 0` if only the first token's logits are wanted. And an
abort should reset the decoder but not the flash reader ([known issues](KNOWN_ISSUES.md)).

## Other changes from the first design

| change | where | why |
|---|---|---|
| Declarations moved up, enum casts made explicit | `top_decode.sv`, `vec_alu.sv`, `attention.sv` | Icarus 13 and Yosys refuse the first design |
| Flash FIFO of 16 KiB instead of 4 (`FIFO_DEPTH`) | `top_decode.sv` | The flash keeps loading weights during vector work |
| Intermediate vectors share space: 1,824 words per token instead of 3,264 | `sa` in `top_decode.sv`, `scratch_ram.sv` | Saves about 2 block RAMs with one token, more with several |
| KV scales stored in 24 bits (`KV_SCALE_BITS`) | `attention.sv` | A cache word is then 216 bits, exactly three block RAM slices. Saves 2.5 |

## Checked in simulation

`tools/engine/check_decode2.py` runs all of this with Verilator and writes `bench/results/decode2_check.json`. Every logit of every token
is compared with the C++ engine, which runs one token at a time. "Flash model" means the real reader and pad registers in front of the
timed flash chip model, about half a byte per cycle.

| run | passes | tokens rejected | passes aborted | logits compared | wrong |
|---|---:|---:|---:|---:|---:|
| 260K, whole 64-token context, 1 token per pass, ideal stream | 64 | 0 | 0 | 32,768 | 0 |
| the same behind the flash model | 64 | 0 | 0 | 32,768 | 0 |
| 2 tokens per pass, flash model | 32 | 0 | 0 | 32,768 | 0 |
| 3 tokens per pass, flash model | 22 | 0 | 0 | 32,768 | 0 |
| 4 tokens per pass, flash model | 16 | 0 | 0 | 32,768 | 0 |
| 4 tokens per pass, ideal stream | 16 | 0 | 0 | 32,768 | 0 |
| 2, 3 and 4 tokens per pass, all rejected, flash model | 187 | 358 | 0 | 281,600 | 0 |
| Mixed, up to 4 tokens, 3 seeds of 4 texts, flash model | 426 | 264 | 24 | 631,840 | 0 |
| Mixed, designs built for 2 and for 3 tokens, flash model | 275 | 83 | 32 | 275,776 | 0 |
| Mixed, memories filled with random values, ideal stream | 259 | 88 | 25 | 278,016 | 0 |
| **15M, whole 128-token context, 4 tokens per pass, flash model** | 32 | 0 | 0 | 1,048,576 | 0 |
| 15M, mixed over the whole context, flash model | 66 | 43 | 8 | 1,636,416 | 0 |
| 15M, 4 positions, 1 token per pass, flash model | 4 | 0 | 0 | 32,768 | 0 |

- **Mixed** runs use random sizes, wrong guesses, repeated passes, passes aborted by a reset, and a second `start` during a pass.
- **All rejected** runs guess wrong every time, so every pass but the last is followed by one that overwrites its guesses.
- Contexts end with a partial pass where the size does not divide them (3 tokens into 64 leaves 1). Requests past the end are refused.

**One token per pass takes exactly as long as in step 4a:** the same cycles at all 64 positions of the 260K model with both streams, and at the 4 positions of the 15M model.

**Planted faults: 27 of 27 caught**, among them swapped tokens, old KV entries kept after a rejection, tokens sharing memory, and
`xb_placed_over_x`, which Windows had blocked in step 4a. The two "old KV" faults do not show when every guess is right, which is why
the rejection runs exist. A FIFO that stops at its old size gives right answers too: only the cycle count shows it.

**A second test bench** (`tools/engine/passes_icarus.py`, `bench/results/decode2_icarus.json`) shares neither simulator nor driver code
with the first, only the C++ engine as the reference. It fuzzes tiny models cut out of the 260K one, with contexts of 9 to 20 tokens and a stream that stalls at random:
234 passes, 29 aborts, 87 second starts, 19,451 logits, none wrong.

**An independent reviewer** wrote its own fuzzer and found no wrong logit. It did find that an abort cleared `kv_scale_err` while the
damaged entry stayed in the cache, that a context below 9 hangs, and that two tests proved less than they claimed. All are fixed.

The built-in checks (`DECODE_CHECK`, simulation only) remember which buffer of which token wrote each scratch word. They report a read of
a word that another buffer has taken, a write outside the token's own space, a FIFO overflow and leftover weights.

## Speed

15M model with 8,192 tokens of vocabulary, flash model, from `tools/specdec/measured.py` (`bench/results/decode2_speed.json`):

| most tokens per pass | tokens kept per pass | predicted speedup | **from measured cycles** | on 40 other prompts |
|---:|---:|---:|---:|---:|
| 2 | 1.488 | 1.411x | 1.412x | 1.374x |
| 3 | 1.692 | 1.525x | 1.525x | 1.463x |
| **4** | **1.757** | **1.554x** | **1.555x** | **1.477x** |

- **What is measured and what is not.** Pass times are clock cycles from RTL simulation. Tokens kept per pass come from the study's replay of
  real guesses. The speedup is calculated from both, with link and PC time included and USB delay left out. No board was involved.
- **The comparison is with the first design at one token per pass.** Its times come from the study's cycle model, which was within 0.01% of the
  simulation at the four positions step 4a compared. Later positions rest on
  an earlier simulation of all 128 with an ideal stream. Against the second design at one token per pass the gain is 1.511x.
- **97 different passes were simulated.** Those are 13% of the passes in the replay. The rest use the model plus the measured error, which is
  safe because the error is the same at every position.
- **There is almost no gap, and it is explained.** The model is at most 0.075% too slow. It charged two cycles per number for RMSNorm, but later
  tokens reuse the weights and need one: 288 numbers x 13 norms = 3,744 cycles less per extra token. Every pass also spends about 595
  cycles on flash seeks that the model leaves out.
- **One pass of four tokens costs 14.6 M cycles at the start of a text and 20.7 M at the end,** against 13.2 M and 14.7 M for one token. The
  growth is attention, once per token. The whole context takes 565.0 M cycles (565.3 M predicted).
- **Later in the text the vector units are the limit, not the flash.** Over the whole context the FIFO is full for 25% of the cycles. Faster
  attention and RMSNorm units (step 4c) help exactly there.

Step 4a on its own (16 KiB FIFO, one token per pass) gave 1.0255x at positions 0 to 3, where 1.0256x was predicted. On the 260K model it
gave 1.115x, because that model does more vector work per weight byte.

## Size

Yosys, synthesis only (`tools/engine/yosys_count.py`), 15M model with a 128-token context, decoder alone:

| | LUTs | flip-flops | DSPs | block RAMs |
|---|---:|---:|---:|---:|
| First design, Vivado (placed and routed) | 20,300 | 9,221 | 73 | 67 |
| First design, Yosys | 21,163 | 13,995 | 106 | 69.5 |
| Second design, one token, Yosys | 21,146 | 14,068 | 105 | 68.5 |
| **Second design, four tokens, Yosys** | **22,157** | **14,246** | **105** | **74.5** |

- **74.5 is below the chip's 75, so the fallback (a 4 KiB FIFO) is not used.** It is close. Whether the design fits needs Vivado.
- **Yosys is good enough for block RAMs and LUTs, not for DSPs or flip-flops.** It counts 2.5 more block RAMs than Vivado on the first
  design. It puts the position (RoPE) table in block RAM (3), which Vivado builds from LUTs, and packs the old scratch half a block tighter.
- **On Vivado's scale four tokens should need about 71 blocks, the [budget](SPECDEC_MEMORY_BUDGET.md)'s number.** One token should need
  65.5: 67, less 2.5 (KV scales), less 2 (scratch), plus 3 (FIFO). Memory for four adds 5.5, or 6 in Yosys, which spends a whole block on
  the last scratch bank where Vivado can use half.
- **The control logic for several tokens costs about 125 LUTs and no block RAM.** Yosys counted 22,032 LUTs when only the memories were
  there. The budget allows about 22,500, but Yosys LUT counts can be 20% off.
