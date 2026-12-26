# uTPU engine

A C++20 implementation of the decoder that gives exactly the same integers as the NumPy reference
(`firmware/host/numerics_v2/runq_runtime.py`) and the hardware (`rtl/decode/top_decode.sv`). It loads the same bytes the FPGA
streams from flash.

It exists so the hardware can be checked over whole conversations instead of a few tokens, and so later work on speculative
decoding has a fast, exact model to run against.

## Build and test

```bash
cmake -S engine -B build/engine -G Ninja
cmake --build build/engine
ctest --test-dir build/engine              # kernels, serial client and faulty line; no model needed
python -m pytest tests/test_engine.py      # every logit against NumPy
python tools/engine/cosim.py --model 260k  # every logit against the simulated hardware, for the full context
python tools/engine/cosim.py --model 260k --rtl rtl/decode2 --flash ddr --tokens 4               # four tokens per pass, behind the timed flash model
python tools/engine/cosim.py --model 260k --rtl rtl/decode2 --flash ddr --tokens 4 --plan mixed  # with wrong guesses and aborted passes
python tools/engine/bench.py               # speed
```

GCC or Clang on x86-64. Other CPUs get the scalar kernels.

## How it works

| file | role |
|---|---|
| `include/utpu/fixed.hpp` | Exact rounding, division and square root, shared by everything |
| `src/kernels.cpp` | Scalar kernels: the readable definition of each hot loop |
| `src/kernels_x86.inl` | The same loops in AVX2, compiled a second time with AVX-VNNI |
| `src/model.cpp` | Loads a bundle and repacks the weights for the vector kernels |
| `src/engine.cpp` | The transformer, KV cache and batching |
| `src/thread_pool.cpp` | Fork-join pool for work that lasts microseconds |
| `cosim/cosim.cpp` | Runs the Verilated RTL in lockstep with the engine |

**Weights are packed for the kernel.** Eight rows are computed at once, one per 32-bit lane, four columns per instruction, so no
horizontal adds are needed. INT4 codes are stored with an offset of 8. That makes them unsigned, which is what `vpdpbusd` and
`vpmaddubsw` want on that side, and the correction is the same for all rows.

**Most of the work is rounding, not multiplying.** Every group of 32 weights has its own scale, and the hardware rounds twice
per group: a shift that rounds half to even, then a division by 127. Both are done exactly in vector code. The division is a
multiply and shift that is exact below 2^31. If any value in a block is larger, the scalar kernel recomputes that block.

**Several tokens share one pass over the weights.** `forward()` takes a batch and uses each weight block for every token before
moving on. The results are identical to one token at a time, and `truncate()` drops rejected tokens. The FPGA needs the same
idea to go faster, because loading weights is nearly all of its time.

**The value cache is quantized in blocks of 16 tokens.** A block's scale depends on its largest value so far, so the block being
filled is updated as tokens arrive. In a batch, each token keeps its own copy of the open block, as of its position.

## The PC side of the board

The board spends nearly all its time reading weights, so the PC guesses up to three tokens and the board checks them in one pass
([study](../docs/SPECDEC_STUDY.md)). The hardware for this works in simulation, together with this code ([JOINED.md](../docs/JOINED.md)), but nothing has run on a
board. Everything below runs against a board simulated in software.

```bash
python tools/specdec/build_drafter.py                # once, 2 minutes: guess table and vocabulary
build/engine/utpu-chat "Once upon a time"            # --pace prints at the board's estimated speed, --faults 0.3 damages the line
python -m pytest tests/test_host.py                  # against Python, and whole texts
python tools/specdec/check_host.py                   # against the study, 9 minutes
```

| file | role |
|---|---|
| `src/speculative.cpp` | The loop: guess, send, keep what was right, continue from there |
| `src/board_client.cpp` | The PC's end of the [serial messages](../docs/SERIAL_BATCH_PROTOCOL.md): checks, timeouts, repeats |
| `src/known_answers.hpp` | Refuses a real board that computes with wrong weights, before the first text |
| `src/drafter.cpp` | The 5-gram guess table |
| `src/connection.hpp` | The interface between the client and any byte pipe, with its own clock |
| `src/serial_port.cpp` | The real port, for Windows and Linux |
| `src/sim_board.cpp` | A simulated board, and a line that damages, drops, repeats and delays messages |
| `src/vocabulary.cpp` | Text to tokens and back |
| `tests/host_test.cpp` | The protocol document's examples, and 6,500 texts over a bad line |

**Why the text cannot change.** A guess only decides which tokens the board checks. Every token added to the text is one the board's
model chose. So the text can only go wrong if a message is misread or the board's memory holds the wrong tokens, and the protocol
rules exist to rule out both. The tests use a toy model whose next token depends on every earlier one, so a single wrong token in the
board's memory shows up in the text.

**The clock is part of the connection.** The simulated board has its own time, so a six-second timeout takes no time to test and every
run repeats exactly.

**The table is one array of 64-bit entries per context length**, sorted, with an index on the newest token. Of 3.5 million counted
contexts, 795,121 remain after dropping those that never change an answer. The file is 6.5 MB, loads in about 7 ms, and gives the same
guesses and chances as the Python version.

**The PC's own work is about 11 us per pass** (99th percentile 33 us), on battery with the power saver plan. A pass on the board is
estimated at 350 ms. This covers guessing, building and checking messages, and turning tokens into text. It leaves out printing and
the operating system's serial driver, which only a real port can show.
