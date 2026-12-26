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

**The serial controller and the flash reader are joined to it in `rtl/board2/joined_core.sv`** ([JOINED.md](JOINED.md)).

## Other changes from the first design

| change | where | why |
|---|---|---|
| Declarations moved up, enum casts made explicit | `top_decode.sv`, `vec_alu.sv`, `attention.sv` | Icarus 13 and Yosys refuse the first design |
| Flash FIFO of 16 KiB instead of 4 (`FIFO_DEPTH`) | `top_decode.sv` | The flash keeps loading weights during vector work |
| Intermediate vectors share space: 1,824 words per token instead of 3,264 | `sa` in `top_decode.sv`, `scratch_ram.sv` | Saves about 2 block RAMs with one token, more with several |
| Pipelined vector units ([VEC2.md](VEC2.md)); `FAST_UNITS=0` selects the first design's | `attention_fast.sv`, `rmsnorm_fast.sv`, `vec_alu_fast.sv` | One number per cycle instead of one every several cycles |
| KV scales stored in 24 bits (`KV_SCALE_BITS`) | `attention.sv` | A cache word is then 216 bits, exactly three block RAM slices. Saves 2.5 |

## Checked in simulation

`tools/engine/check_decode2.py` runs all of this with Verilator and writes `bench/results/decode2_check.json`. Every logit of every token
is compared with the C++ engine, which runs one token at a time. "Flash model" means the real reader and pad registers in front of the
timed flash chip model, about half a byte per cycle.

| run | passes | tokens rejected | passes aborted | logits compared | wrong |
|---|---:|---:|---:|---:|---:|
| 260K, whole 64-token context, 1 token per pass, flash model | 64 | 0 | 0 | 32,768 | 0 |
| 2, 3 and 4 tokens per pass, flash model | 70 | 0 | 0 | 98,304 | 0 |
| Designs built for 1, 2, 3 and 4 tokens, ideal stream or flash model | 441 | 83 | 37 | 403,952 | 0 |
| 2, 3 and 4 tokens per pass, all rejected, flash model | 187 | 358 | 0 | 281,600 | 0 |
| Mixed, up to 4 tokens, 3 seeds, flash model | 426 | 264 | 28 | 628,112 | 0 |
| Mixed, memories filled with random values, ideal stream | 259 | 88 | 28 | 274,416 | 0 |
| **15M, whole 128-token context, 4 tokens per pass, flash model** | 32 | 0 | 0 | 1,048,576 | 0 |
| 15M, mixed over the whole context, flash model | 66 | 43 | 8 | 1,673,712 | 0 |
| 15M, 4 positions, 1 token per pass, flash model | 4 | 0 | 0 | 32,768 | 0 |
| The first design's units, 260K and 15M, flash model | 221 | 93 | 9 | 417,584 | 0 |

- **Mixed** runs use random sizes, wrong guesses, repeated passes, passes aborted by a reset, and a second `start` during a pass.
- **All rejected** runs guess wrong every time, so every pass but the last is followed by one that overwrites its guesses.
- Contexts end with a partial pass where the size does not divide them (3 tokens into 64 leaves 1). Requests past the end are refused.

**With the first design's units every pass takes exactly the cycles it took before the fast units existed.** So the parameter really selects them.

**Planted faults: 27 of 27 caught**, among them swapped tokens, old KV entries kept after a rejection, tokens sharing memory, and
`xb_placed_over_x`, which Windows had blocked in step 4a. The two "old KV" faults do not show when every guess is right, which is why
the rejection runs exist. A FIFO that stops at its old size gives right answers too: only the cycle count shows it.

**A second test bench** (`tools/engine/passes_icarus.py`, `bench/results/decode2_icarus.json`) shares neither simulator nor driver code
with the first, only the C++ engine as the reference. It fuzzes tiny models cut out of the 260K one, with contexts of 9 to 20 tokens and a stream that stalls at random:
252 passes, 31 aborts, 21,560 logits, none wrong. Those runs use the fast units, except one with the old ones.

**An independent reviewer** wrote its own fuzzer and found no wrong logit. It did find that an abort cleared `kv_scale_err` while the
damaged entry stayed in the cache, that a context below 9 hangs, and that two tests proved less than they claimed. All are fixed.

The built-in checks (`DECODE_CHECK`, simulation only) remember which buffer of which token wrote each scratch word. They report a read of
a word that another buffer has taken, a write outside the token's own space, a FIFO overflow and leftover weights.

## Speed

15M model with 8,192 tokens of vocabulary, flash model, from `tools/specdec/measured.py` (`bench/results/decode2_speed.json`):

| most tokens per pass | tokens kept per pass | first design's units | **fast units** | fast units, 40 other prompts |
|---:|---:|---:|---:|---:|
| 1 | 1 | 1.03x | 1.08x | 1.08x |
| 2 | 1.488 | 1.41x | 1.59x | 1.55x |
| 3 | 1.726 | 1.52x | 1.82x | 1.74x |
| **4** | **1.839** | 1.55x | **1.91x** | **1.80x** |

Where the time goes with four tokens per pass and the fast units, in milliseconds per token at 50 MHz:

| | decoder | serial line | PC | together | first design |
|---|---:|---:|---:|---:|---:|
| story openings | 150.12 | 1.4 | 0.04 | 151.56 | 288.71 |
| other prompts | 159.36 | 1.48 | 0.04 | 160.89 | 288.87 |

- **What is measured and what is not.** Pass times are clock cycles from RTL simulation. Tokens kept per pass come from the study's replay of
  real guesses. The speedup is calculated from both. The PC's time was measured. The serial line is counted from the frames' lengths, and the USB adapter's delay is
  left out. No board was involved.
- **The comparison is with the first design at one token per pass.** Its times come from the study's cycle model, which was within 0.01% of the
  simulation at the four positions step 4a compared. Later positions rest on
  an earlier simulation of all 128 with an ideal stream. Against this same design at one token per pass the gain is 1.76x.
- **97 different passes were simulated**, 15% of the passes in the replay. The rest use the cycle model, which was at most 0.02% away from any
  simulated pass.
- **A pass of four tokens now costs 13.6 M cycles at the start of a text and 14.1 M at the end.** With the first design's units it was 14.6 M and
  20.7 M. The whole context takes 442.7 M cycles instead of 565.0 M.
- **The flash is the limit again.** Four tokens cost 5% more than one (1.839 kept), so better guesses would now pay almost in full.

Step 4a on its own (16 KiB FIFO, one token per pass) gave 1.0255x at positions 0 to 3, where 1.0256x was predicted. On the 260K model it
gave 1.115x, because that model does more vector work per weight byte.

## Size

Yosys, synthesis only (`tools/engine/yosys_count.py`), 15M model with a 128-token context, decoder alone:

| | LUTs | flip-flops | DSPs | block RAMs |
|---|---:|---:|---:|---:|
| First design, Vivado (placed and routed) | 20,300 | 9,221 | 73 | 67 |
| First design, Yosys | 21,163 | 13,995 | 106 | 69.5 |
| Second design, one token, Yosys | 21,146 | 14,068 | 105 | 68.5 |
| Second design, four tokens, first design's units, Yosys | 22,157 | 14,246 | 105 | 74.5 |
| **Second design, four tokens, fast units, Yosys** | **21,961** | **13,033** | **92** | **73** |
| the same with serial controller and flash reader (joined), Yosys | 22,804 | 13,579 | 92 | 73 |

- **73 is below the chip's 75, so the fallback (a 4 KiB FIFO, 70) is not used.** It is close. Whether the design fits needs Vivado.
- **The fast units save 1.5 block RAMs, 13 DSPs and about 200 LUTs.** Nobody has checked their clock speed.
- **Yosys is good enough for block RAMs and LUTs, not for DSPs or flip-flops.** It counts 2.5 more block RAMs than Vivado on the first
  design. It puts the position (RoPE) table in block RAM (3), which Vivado builds from LUTs, and packs the old scratch half a block tighter.
- **On Vivado's scale four tokens should need about 71 blocks, the [budget](SPECDEC_MEMORY_BUDGET.md)'s number, or 69.5 with the fast units.** One token should need
  65.5: 67, less 2.5 (KV scales), less 2 (scratch), plus 3 (FIFO). Memory for four adds 5.5, or 6 in Yosys, which spends a whole block on
  the last scratch bank where Vivado can use half.
- **The control logic for several tokens costs about 125 LUTs and no block RAM.** Yosys counted 22,032 LUTs when only the memories were
  there. The budget allows about 22,500, but Yosys LUT counts can be 20% off.
