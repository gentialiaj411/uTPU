# Memory budget for several tokens per pass

**This page was written before the hardware.** With the faster vector units built since, the speed is 1.91x and 1.80x, and Yosys counts 73 block
RAMs for the whole joined design: see [DECODE2.md](DECODE2.md) and [JOINED.md](JOINED.md).

**Recommendation: four tokens per pass, the full 128-token context, one tile buffer and a 16 KiB flash FIFO. Estimated 71 of 75
block RAMs, 4 free.** That is about 1.55x today's speed on story openings and 1.48x on other prompts (calculated).

71 is too close to trust without Vivado. The way back needs no redesign: a 4 KiB FIFO brings it to 68 with 7 free, at 1.50x.
The project's own limit is 68 (`tools/decode_gate.py`), so the larger FIFO also needs that limit raised on purpose.

Only the "today" figures come from Vivado. Every other number is an estimate. The two savings and the larger FIFO now exist in RTL and are
checked in simulation, with a rough count from Yosys. So does the token loop: see [DECODE2.md](DECODE2.md).

## Two savings and one thing not to build

These avoid cutting the context, and none of them changes a result.

1. **Share the scratch memory.** Today each intermediate vector has its own space, 3,264 words per token. Many are never needed at
   the same time: Q, K and V are finished before H1 and H3 begin. Overlapping them takes 1,824 words. `tools/specdec/budget.py`
   replays the step list of `top_decode.sv` and reports any read of an overwritten word. It finds none.
2. **Store KV scales in 24 bits instead of 32.** This makes the cache word 216 bits, exactly three 72-bit slices, and removes a
   fourth slice. It is safe for any input: the weights limit a scale to 370,733, which needs 19 bits. Other weights need a new check.
3. **Skip the second tile buffer.** It was meant to keep loading while computing. At today's flash speed the FIFO already does
   that for the matrix steps. During the vector steps it is simply a place to store bytes, and a larger FIFO does the same for less
   (16 KiB FIFO: 3 more blocks. Second buffer: 4 more). Speeds are within 1%.

## Each memory

36 Kbit block RAMs, 128-token context. "Today" is the implemented design: 67 in total. The split comes from
`docs/r3_progress.md` (the Vivado report files themselves were not kept), and the sizing rules in `budget.py` reproduce it.

| memory | today | 2 tokens | 3 tokens | 4 tokens | why |
|---|---:|---:|---:|---:|---|
| KV cache | 56.5 | 54 | 54 | 54 | Shared by all tokens. Shorter scales save 2.5 |
| Scratch vectors | 4 | 4 | 5.5 | 7.5 | One copy per token, 1,824 words each |
| Weight tile buffer | 4 | 4 | 4 | 4 | One tile serves every token |
| Attention value block | 1 | 1 | 1 | 1 | Attention still runs one token at a time |
| Flash FIFO | 1 | 4 | 4 | 4 | 4 KiB grows to 16 KiB |
| Not named in the report | 0.5 | 0.5 | 0.5 | 0.5 | Assumed to stay |
| **Total** | **67** | **67.5** | **69** | **71** | 75 on the chip |
| **Free** | **8** | **7.5** | **6** | **4** | |

A 96-token context saves another 12: the KV cache drops to 42, giving 55.5, 57 and 59. It is not needed, and it costs quality:
perplexity 3.66 against 3.44 at 128 (`bench/results/numerics_v2_15m_context.json`).

If a saving fails, for four tokens with the 4 KiB FIFO (68):

| what fails | block RAMs | fits in 75? |
|---|---:|---|
| Shorter KV scales | 70.5 | yes |
| Shared scratch | 73.5 | barely |
| Both | 76 | no |

## Logic

| | today | 2 tokens | 3 tokens | 4 tokens | on the chip |
|---|---:|---:|---:|---:|---:|
| LUTs | 20,860 | ~21,900 | ~22,200 | ~22,500 | 32,600 |
| DSPs | 73 | 73 | 73 | 73 | 120 |

- **DSPs do not change.** The same multipliers run once per token.
- **LUT additions** for four tokens: input codes for three more tokens (~540) and their scales (~90), choosing between scratch
  banks (~160), the token loop and guess checking (~500), the new serial frames (~300), FIFO (~20). These are rough, so allow for half as
  much again. That would be about 23,300, or 71%, under the project's 85% limit.
- The RMSNorm weights need no new buffer. That unit already keeps a copy, which the later tokens can reuse.

## Speed of each option

Calculated, 5-gram table from 20 MB of stories, flash at 0.5 byte per cycle. "vs one token" is the stricter comparison chosen in the
[speculation study](SPECDEC_STUDY.md): the same context with a second tile buffer and one token per pass.

| context | tokens | FIFO | block RAMs | vs today | vs one token | other prompts, vs today |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 2 | 16 KiB | 67.5 | 1.41x | 1.38x | 1.37x |
| 128 | 3 | 16 KiB | 69 | 1.53x | 1.49x | 1.46x |
| 128 | 4 | 4 KiB | 68 | 1.50x | 1.46x | 1.42x |
| **128** | **4** | **16 KiB** | **71** | **1.55x** | **1.52x** | **1.48x** |
| 96 | 2 | 16 KiB | 55.5 | 1.44x | 1.40x | 1.39x |
| 96 | 3 | 16 KiB | 57 | 1.57x | 1.53x | 1.49x |
| 96 | 4 | 16 KiB | 59 | 1.60x | 1.56x | 1.51x |

## What only Vivado can settle

- **Whether it places and meets 50 MHz.** Today's build has 1.3 ns to spare at 89% of block RAMs. At 95% the wires get longer.
- **Whether the scratch maps as planned.** Without explicit banks, Vivado rounds the depth up to 8,192 words, which costs half a block.
- **The LUT count.**

**If the flash is later run twice as fast**, one tile buffer becomes a limit, because it fills at one byte per cycle. Four tokens
would then give 1.28x over today's design at that flash speed, against 1.50x with a second buffer (72 blocks with a 4 KiB FIFO).
Choose again at that point.

Reproduce with `python tools/specdec/budget.py`. Results are in `bench/results/specdec_memory_budget.json`.
