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
ctest --test-dir build/engine              # vector kernels against scalar, no model needed
python -m pytest tests/test_engine.py      # every logit against NumPy
python tools/engine/cosim.py --model 260k  # every logit against the simulated hardware, for the full context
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
