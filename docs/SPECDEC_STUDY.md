# Speculative decoding study

**Question.** Almost all of the decoder's time goes to reading weights from flash. If the PC guesses the next few tokens and the
FPGA checks them all in one read of the weights, how much faster is it?

**Answer.** About **1.56x** (95% interval 1.54 to 1.58) with four tokens per pass, compared with the same design checking one
token per pass. That is on prompts that open like the TinyStories stories. On 40 other prompts it is **1.47x** (1.42 to 1.51).
The guesses come from a lookup table on the PC, and the output text is identical to ordinary decoding.

All speeds here are calculated from simulated cycle counts. Nothing has been run on a board yet. This page describes the design before
its vector units were made faster. With them the gain is 1.91x and 1.80x over the first design ([DECODE2.md](DECODE2.md)).

## Results

8,192-token vocabulary, INT4 KV cache, 50 MHz, flash at 0.5 byte per cycle, 96-token context, serial link and PC time included.
300 test prompts. "Today" is the current design (3.51 tokens per second in this setup). "Overlapped" also loads the next weight
tile while computing the current one, still with one token per pass (3.60 tokens per second, 1.03x).

Four tokens per pass (one real, up to three guesses):

| where the guesses come from | tokens per pass | vs today | vs overlapped |
|---|---:|---:|---:|
| Copying from earlier in the text | 1.11 | 1.10x | 1.08x |
| Trigram table, 1 MB of stories | 1.55 | 1.42x | 1.39x |
| 5-gram table, 1 MB of stories | 1.58 | 1.44x | 1.40x |
| **5-gram table, 20 MB of stories** | **1.80** | **1.60x** | **1.56x** |
| 260K model | 1.82 | 1.61x | 1.57x |
| 260K model, 5-gram table and copying together | 1.91 | 1.63x | 1.59x |
| 5-gram table that also saw the 15M model's own output | 1.92 | 1.72x | 1.67x |
| Perfect guesses (upper limit) | 4.00 | 3.32x | 3.23x |

The table does as well as the neural drafter and is far simpler, so it is the one to use. The row trained on the model's own
output is probably flattering: its prompts resemble the test prompts, and the model tends to fall into the same stories.

How the 20 MB table does when the assumptions change:

| setup | tokens per pass limit | vs today | vs overlapped |
|---|---:|---:|---:|
| 96-token context | 2 | 1.43x | 1.39x |
| 96-token context | 3 | 1.56x | 1.52x |
| 96-token context | 4 | 1.60x | 1.56x |
| 96-token context | 8 | 1.61x | 1.57x |
| 128-token context | 2 | 1.40x | 1.37x |
| 128-token context | 4 | 1.55x | 1.51x |
| 96-token context, flash twice as fast | 4 | 1.55x | 1.39x |
| 96-token context, vector units twice as fast | 4 | 1.79x | 1.69x |
| 96-token context, prompts that are not story openings | 4 | 1.50x | 1.47x |

- **More than four tokens is not worth it.** Long runs of correct guesses are rare.
- **Faster flash shrinks the gain**, because less time is spent waiting for weights. The absolute speed still rises.
- **The vector units set the price of a guess.** An extra token in a pass costs about 0.5 million cycles early in the text, 1.0 to
  1.2 million at position 50 and about 2 million at position 120. Loading the weights takes 13.2 million. Nearly all of it is attention, RMSNorm and SwiGLU, which handle one number at a time. The matrix
  math for extra tokens fits inside the loading time.

## Will it fit?

Probably, and without cutting the context. The [memory budget](SPECDEC_MEMORY_BUDGET.md) recommends four tokens at 128 tokens of
context with one tile buffer and a larger flash FIFO: an estimated 71 of 75 block RAMs and 1.55x today's speed. The "overlapped" design
in the tables above has a second tile buffer instead, which costs more memory for about the same speed.

## Method

**Text.** The C++ engine wrote greedy text from the first eight tokens of TinyStories validation stories, each opening used once,
up to 128 tokens. 100 prompts were used to choose settings and 300 others to report results. Greedy decoding always gives the
same text, so a guess is accepted exactly when it matches that text. `tests/test_specdec.py` confirms this with real multi-token
passes, including dropping rejected guesses.

**Drafters.** Each one starts again from the accepted text on every pass. Tables leave out every story that shares its opening
with one of the 400 prompts. The 260K model has its own 512-token vocabulary, so its guesses are turned into text and encoded
again. If the text matches but the tokens differ, the guess counts as wrong. A drafter stops guessing when its estimated chance
of being right falls below a limit chosen on the 100 development prompts. The 15M model is never used to guess: the PC would then
be doing all the work.

**Cycles** (`tools/specdec/cost.py`). The model follows the weight stream tile by tile through the 4,096-byte FIFO. A tile is loaded
once per pass and computed once per token. Everything between matrices repeats for every token. Its constants come from one
simulation, the full vocabulary with an ideal weight stream. It then predicts the other three saved runs (slower flash, smaller
vocabulary, and both) to within 0.02%. The cost of later positions comes from a new co-simulation of all 128 positions
(`bench/results/decode_position_cycles.json`), in which all 4,096,000 logits also matched the C++ engine. It showed that attention
costs 10,800 more cycles per position, plus 25,956 more at every 16th.

**Link and PC.** 115,200 baud. A pass with several tokens sends 6 bytes plus 2 per token and gets 15 back
([message format](SERIAL_BATCH_PROTOCOL.md)).
The PC's drafting time is measured in Python: 0.08 ms per pass for the table, 4 ms for the 260K model.

**Check of the replay.** The PC side now exists in C++ (`engine/`). Running it against a simulated board gives the same tokens per pass as
the replay in all 14 setups compared, and the same text as ordinary decoding on 440 prompts (`bench/results/specdec_host.json`).

## Limits

- The pass times here come from a cycle model. The decoder has since been built and simulated: its passes are within 0.075% of the
  model, and the speedup from measured cycles is 1.555x ([DECODE2.md](DECODE2.md)). No board has run it.
- USB delay is left out. It would slow every design once per pass, so leaving it out does not favor speculation.
- The 40 other prompts were written for this check. They are still simple sentences, because this model only writes children's stories.
- The full-vocabulary rows in the saved results reuse guesses measured with the smaller vocabulary.

## What was wrong with the first version

It said no, for three reasons that did not hold. It charged a full weight load for every guess. Its 260K drafter wrote one
continuation at the start and never looked at the accepted text again. And its conclusion quoted a weak drafter instead of the
best one it had measured.

## Reproduce

```
python tools/engine/cosim.py --model 15m         # 30 minutes; per-position cycles are in build/cosim/15m_kv4/run.log
python tools/specdec/study.py                    # 25 minutes; --reuse reruns only the cost model
python tools/specdec/written_prompts.py
python tools/specdec/build_drafter.py            # the guess table for the C++ side, 2 minutes
python tools/specdec/check_host.py               # the C++ side against the study, 9 minutes on battery
python -m pytest tests/test_specdec.py -q
```

Results: `bench/results/specdec_study.json`, `specdec_sequences.json`, `specdec_written_prompts.json`, `decode_position_cycles.json`.
