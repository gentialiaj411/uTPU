# Decoder interface for one to four tokens per pass

This is the connection between the serial controller (`rtl/board2/batch_ctrl.sv`) and the decoder (`rtl/decode2/top_decode.sv`). The serial messages
are in [SERIAL_BATCH_PROTOCOL.md](SERIAL_BATCH_PROTOCOL.md).

Status: `rtl/board2/joined_core.sv` connects the two. The controller is tested alone with a stand-in decoder (`Decoder` in
`tools/board2/sim/rtl_board.hpp`), and the joined design is tested with the real decoder ([DECODE2.md](DECODE2.md)). Nothing has been
through Vivado or on a board.

## Who checks the guesses

**The controller does. The decoder only reports its own choice after each token.** Reasons:

- The decoder runs all tokens before it knows any answer, so knowing which guess is wrong would save it nothing.
- The decoder needs no idea of `given`, guesses or tags. It is "run these tokens at these positions", as `Engine::forward()` is, so it can be compared with the engine directly.
- The rule is tested here without the decoder: every split into given tokens, right guesses and wrong guesses, including a later guess
  that repeats the last accepted choice.
- It is cheap. Results come in token order, so the controller keeps only the last choice that still counts, not all four.

## Signals

`N` is the parameter `MAX_COUNT`, 1 to 4. The controller refuses to compile with other values, with a vocabulary above 65,535 or with a context
above 256. One clock, everything registered on its rising edge.

| signal | width | from | meaning |
|---|---:|---|---|
| `dec_start` | 1 | controller | High for one clock: begin a pass |
| `dec_count` | 3 | controller | Tokens in this pass, 1 to `N` |
| `dec_pos` | log2(context) | controller | Position of the first token. Token `i` is at `dec_pos + i` |
| `dec_tokens` | 16 x `N` | controller | Token `i` is in bits `16i+15 : 16i`. Slots from `dec_count` on hold leftovers |
| `dec_abort` | 1 | controller | Reset the decoder. **Not the flash reader**, see below |
| `res_valid` | 1 | decoder | One result this clock. The first is for token 0, the next for token 1, and so on |
| `res_token` | 16 | decoder | The model's choice after that token. The lowest id wins a tie |
| `res_logit` | 32, signed | decoder | The logit of `res_token` |
| `dec_done` | 1 | decoder | High for one clock: the pass is over |
| `kv_scale_err` | 1 | decoder | A KV scale of this text did not fit its stored bits. Looked at with `dec_done`. Stays high until a pass starts at position 0, also through an abort |
| `logit_valid`, `logit_idx`, `logit_val` | 1, 16, 32 | decoder | Every logit of **token 0**, in any order, for the probe in `T` frames. `top_decode` sends every token's, so `joined_core` lets only slot 0 through |

## What the controller guarantees

- `dec_count`, `dec_pos` and `dec_tokens` are valid with `dec_start` and do not change until `dec_done` or `dec_abort`.
- Every token is in the vocabulary, and `dec_pos + dec_count` is within the context.
- Every position below `dec_pos` was written by an earlier pass, and its token is part of the current text.
- No second `dec_start` before `dec_done`, or before `dec_abort` has ended.

## What the decoder must guarantee

1. **Exactly `dec_count` results, in token order.** They may come at any time in the pass, in neighbouring clocks or far apart. The last
   may share its clock with `dec_done`. The controller does not listen after `dec_done`.
2. **Token `i` sees positions 0 to `dec_pos + i`**, including the earlier tokens of its own pass, and nothing later.
3. **Nothing but tokens and positions matters.** A result may not depend on what an earlier pass left at `dec_pos` or beyond.
4. **Keys and values of every token are stored before `dec_done`.** The controller may keep any number of them.
5. **`dec_abort` works at any moment** and lasts 16 clocks. Afterwards the decoder is idle and accepts `dec_start`. Entries below `dec_pos` must survive.
6. The first result or `dec_done` comes at least two clocks after `dec_start`.
7. The probe logits all arrive before or together with `dec_done`. The controller must only see those of token 0.
8. `kv_scale_err` is high with the `dec_done` of the pass that stored the bad scale, and of every later pass of that text.

If `kv_scale_err` is high, the results mean nothing: the controller drops them, reports error 0A and does not reset the decoder.

If a pass ends with the wrong number of results, the controller resets the decoder and reports error 04. This cannot happen with a correct decoder. It is there
because the alternative is a wrong text.

## Rejected guesses

There is no cleanup and no signal for it. The keys and values of rejected tokens stay in the cache at positions the next pass
overwrites, because the next frame starts right after the last accepted token. Two things make this safe:

- Point 2 above: attention never reads past the token's own position.
- The controller lowers its next expected position when a pass starts and sets it again when it ends. A frame can never skip over
  a rejected token.

The value cache needs care. Attention quantizes values in blocks of 16 positions with one shared scale. That scale must be
computed per token from the positions that token may see. A block scale that includes a later or a rejected token gives a different result.
`attention.sv` recomputes it from the stored values for every query, which has this property. `Engine::store_kv()` does the
same with a copy of the open block per token.

## Reset, abort and time

- Reset the decoder with `rst | dec_abort`, and the flash reader with `rst` **alone**. `boolean_core.sv` resets both, which is a mistake
  ([known issues](KNOWN_ISSUES.md)): a reset in the middle of a byte raises chip select where the flash chip does not allow it. The reader needs no
  reset. The next pass begins with a seek, and the reader then ends its read properly and drops the bytes it holds.
- The controller aborts 5.4 s after `dec_start`. `dec_done` in the last clock still counts.
- The cycle count in the reply runs from `dec_start` to `dec_done`, both included, as in `board_ctrl.sv`.
- After an aborted `M` pass the text ends at `dec_pos`, and the PC sends the same frame again. An aborted `T` pass leaves the next position as
  it was, as in `board_ctrl.sv`.

## Size

Estimates from Yosys, not Vivado, without the UART. Both controllers are measured the same way (`tools/board2/run.py --area`).

| controller | LUTs | flip-flops |
|---|---:|---:|
| `board_ctrl.sv`, today | 474 | 477 |
| `batch_ctrl.sv`, one token per pass | 643 | 354 |
| `batch_ctrl.sv`, four tokens per pass | 687 | 354 |

That is 213 more LUTs for the new frames and the guess checking together. The [memory budget](SPECDEC_MEMORY_BUDGET.md) allows about 300 for
the frames, and about 500 for guess checking and the decoder's token loop.

## How it was tested

The PC's own client (`board_client.cpp`, `speculative.cpp`, unchanged) wrote texts through the simulated RTL, bit by bit. Results are in
`bench/results/board2_sim.json`.

- **689 texts, 6,319 line faults, no wrong text**, with builds for one, two, three and four tokens per pass. 29 texts stopped with an error,
  which is what the client should do when the line is too bad. With every kind of fault at 4% at once, 14 of 15 stopped. With 1% each, none of 60 did.
- 90 of the texts were short ones in a row on one board while old frames arrived late. That is the case the text number is for.
- 24 of the texts came from the 260K model through the C++ engine. Five ran at the real 50 MHz, 115,200 baud and time limits.
- Random bytes give the same replies as `sim_board.cpp`, within 1 bit time. `T`, `S`, `V` and `X` behave as in `board_ctrl.sv`.
- 35 planted faults, each caught by a failed check. Crashes and timeouts do not count.

The decoder is a stand-in in all of this. The tests with the real one are in [JOINED.md](JOINED.md).

## Connecting a decoder

`rtl/board2/joined_core.sv` connects the second decoder ([JOINED.md](JOINED.md)). The first one, `rtl/decode/top_decode`, with one token per pass fits with `MAX_COUNT` = 1: `res_valid` and `dec_done` are its `done`, and `res_token` is its `token_out`. `res_logit`
needs the highest logit, which `top_decode` keeps but does not bring out.

## Time limits

All follow from `CLK_HZ`. `CPB` (clocks per bit) follows from `CLK_HZ` and `BAUD`.

| parameter | at 50 MHz | meaning |
|---|---:|---|
| `FRAME_TMO` | 17,000,000 | 0.34 s: half a frame is dropped. `board_ctrl.sv` uses 2^24, which is 0.336 s |
| `QUIET` | 500,000 | 10 ms of quiet after damage |
| `WDOG` | 270,000,000 | 5.4 s for a pass. `board_ctrl.sv` uses 2^28, which is 5.37 s |

## Notes on the serial protocol

Points the protocol page leaves open, and what the controller does:

- **"Quiet" means the wire.** `uart_rx` drops a byte with a bad stop bit without telling anyone. The controller therefore also restarts its 10 ms while the line is low.
  `sim_board.cpp` counts from the end of the last byte. The two differ only if a byte is on the wire when the 10 ms end.
- **A reply lasts until its last stop bit has been sent.** `board_ctrl.sv` listens again about one byte earlier.
- **After error 05** the rest of the `S` frame is not consumed, as today. The bytes then count as commands. Usually the first of them starts the 10 ms discard.
- **`T` frames never lower the next position**, as today. Only `M` frames do.
- **A refused `M` frame does not close the door for `T`.** Only a frame that starts a pass does.

Two weaknesses of the first message format are closed since format 2. `known_gaps` in `board2_test.cpp` shows the board refusing both:

1. **A late frame from an earlier text could fit into the next one.** Frames now carry a text number, and a frame past position 0 with another number
   gets error 09.
2. **Stray bytes that look like `X` and a `T` frame could replace the first token.** After `X` or a `T` frame, an `M` frame is accepted only at position 0.

What is left, because the number has only 8 bits, is described under "What is left" on the [protocol page](SERIAL_BATCH_PROTOCOL.md).
