# Known issues in the decoder

Open problems that are understood but not fixed yet. Any RTL edit makes the saved synthesis and simulation results stale, so
RTL fixes are held for the next change that needs a full Vivado run.

| issue | effect | plan |
|---|---|---|
| `rtl/decode/top_decode.sv` uses `pos_r` and `layer` (lines 140-155) before declaring them (lines 180-181) | Icarus 13 refuses to compile it. Icarus 12, Verilator 5 and Vivado 2025.2 accept it | Move the declarations up with the next RTL change |
| `vec_alu.sv` and `attention.sv` assign to enums or narrower types without an explicit cast (`vec_alu.sv:106,111`, `attention.sv:205,215`) | Icarus 13 refuses to compile them | Same change |
| `tools/decode/sim.py` hard-codes `C:\iverilog` and Verilator inside WSL, and every saved result hashes that file | Runners only work on one machine layout | Use `tools/ci/native_sim.py`. Merge it into `sim.py` when results are next regenerated |
| `tools/decode/run_decode_rtl.py` assumes `build/decode/` exists | Crashes on a fresh clone | `native_sim.py` creates it. Fix with the same regeneration |
| `boolean_core.sv` and `board_ctrl.sv` comments say the DDR build needs flash latency code 11 | Comments only: the build uses the boot-safe code 00 | Fix with the next RTL change |
| Personal paths are saved inside some results and hashed tools | Cosmetic | They disappear when those results are regenerated |
