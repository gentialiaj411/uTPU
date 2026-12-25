# Known issues in the decoder

Open problems that are understood but not fixed yet. Any RTL edit makes the saved synthesis and simulation results stale, so
RTL fixes are held for the next change that needs a full Vivado run.

| issue | effect | plan |
|---|---|---|
| `rtl/decode/top_decode.sv` uses `pos_r` and `layer` (lines 140-155) before declaring them (lines 180-181) | Icarus 13 refuses to compile it. Icarus 12, Verilator 5 and Vivado 2025.2 accept it | **Fixed in `rtl/decode2`.** `rtl/decode` keeps it, so its saved results stay valid |
| `vec_alu.sv` and `attention.sv` assign to enums or narrower types without an explicit cast (`vec_alu.sv:106,111`, `attention.sv:205,215`, `top_decode.sv:407,418`) | Icarus 13 refuses to compile them | **Fixed in `rtl/decode2`** |
| `tools/decode/sim.py` hard-codes `C:\iverilog` and Verilator inside WSL, and every saved result hashes that file | Runners only work on one machine layout | Use `tools/ci/native_sim.py`. Merge it into `sim.py` when results are next regenerated |
| `tools/decode/run_decode_rtl.py` assumes `build/decode/` exists | Crashes on a fresh clone | `native_sim.py` creates it. Fix with the same regeneration |
| `boolean_core.sv` and `board_ctrl.sv` comments say the DDR build needs flash latency code 11 | Comments only: the build uses the boot-safe code 00 | Fix when `rtl/board` is next changed (step 4b needs new serial frames there) |
| `boolean_core.sv` resets the flash reader together with the decoder when a pass times out | The reset can raise chip select in the middle of a command or byte. The flash model stops with an error when that happens. On the real chip the effect is unknown | For `rtl/decode2`, reset only the decoder: its next seek restarts the reader properly. Tested with aborts at random moments (`engine/cosim/cosim.cpp`) |
| `kv_scale_err` of `rtl/decode2` has no error code in the serial protocol | The board could not report a KV scale that does not fit. The weights in use cannot cause one | Add a code when the board link and the decoder are joined |
| Exporting the 15M model gives an `.npz` whose hash differs from the one saved results record | `tools/decode_gate.py` calls those results stale. The packed flash images are byte-identical (SHA-256 `d0ac5863...` full, `c2dc9c29...` pruned), so the weights are the same and only the file wrapper differs | Record the image hash instead of the `.npz` hash at the next regeneration |
| Windows Smart App Control can block freshly built programs ("An Application Control policy has blocked this file") | Some local builds of the engine tests or simulations will not start. PyTorch is affected too | Use the Linux CI results for those runs |
| Personal paths are saved inside some results and hashed tools | Cosmetic | They disappear when those results are regenerated |
