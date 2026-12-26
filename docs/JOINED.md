# The joined design

The serial controller ([interface](BATCH_DECODER_INTERFACE.md)), the [second decoder](DECODE2.md) and the flash reader in one module,
`rtl/board2/joined_core.sv`. `boolean_batch_top.sv` adds the clock, the reset and the pads of the board.

**It works in simulation. It has never been through Vivado and never run on a board.**

```
PC: board_client.cpp ── serial line ── batch_ctrl ── top_decode ── qspi_reader ── pad registers ── flash chip
    guesses, retries                   checks and     1 to 4        reads the
    speculative.cpp                    repeats        tokens        weights
```

## What is decided here

- **An abort resets the decoder, not the flash reader.** Resetting the reader in the middle of a byte breaks a rule of the flash chip. It is not
  needed either: the next pass starts with a seek, and the reader then drops what it holds.
- **Only the first token's logits reach the controller.** The decoder sends every token's. T frames, which return all logits, have one token.
- **The flash pins belong to the controller only in pass-through mode** (writing the flash from the PC), never during a pass.
- **`FAST_UNITS=0`** builds the design with the first design's vector units.

## Tested as a whole

`tools/board2/system.py` runs the PC's own C++ code against the simulated board: the real client and guessing code, a serial line that
is simulated bit by bit, the real controller, decoder and reader, and the timed flash chip model. Every text must equal the C++ engine's.
Results: `bench/results/system_sim.json`.

@TABLE@

- Most runs use a serial line with 8 clocks per bit instead of 50. That shortens the time limits, not the decoder's work.
  `real_clock_260k` and `story_15m` use the board's real numbers.
- **Line faults:** bytes changed, lost, added or cut off, in both directions. **Aborts:** weight streams that stop or lose bytes, and resets.
- "Stopped" texts end with an error message on the PC. A wrong text is never acceptable, a stopped one is.
- `narrow_scales_260k` stores KV scales in too few bits on purpose, to see error 0A arrive at the PC.

**Planted faults.** Each connection fault is switched on alone. It must change a signal, and a test must then fail:

@FAULTS@

The decoder's own tests are in [DECODE2.md](DECODE2.md), the controller's in [SERIAL_BATCH_PROTOCOL.md](SERIAL_BATCH_PROTOCOL.md).

```bash
cmake --build build/engine
python tools/board2/system.py                          # everything, many hours
python tools/board2/system.py --only fast_260k --texts 2
python -m pytest tests/test_joined.py
```

## Vivado: prepared, never run

`tools/board2/vivado_build.tcl` builds the bitstream and a flash file with the weights. **No Vivado was available, so nothing below has
been tried.** Two things were: the script's steps run in order with stand-ins for Vivado's commands, and Verilator accepts the board top in all
five variants with stand-ins for the Xilinx cells.

```bash
python tools/decode/gen_luts.py
python tools/vocabprune/pack_pruned_image.py --vocab-keep tools/vocabprune/idmaps/idmap_8192.json --output build/vocabprune/vocab_8192.image.bin
vivado -mode batch -nojournal -nolog -source tools/board2/vivado_build.tcl
```

The script tries the variants in this order, and stops at the first that fits and meets timing:

| variant | tokens per pass | FIFO | LUTs | DSPs | block RAMs | story openings | other prompts |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 16 KiB | 22,804 | 92 | 73 | 1.91x | 1.80x |
| 2 | 4 | 4 KiB | 22,739 | 92 | 70 | 1.84x | 1.74x |
| 3 | 3 | 4 KiB | 22,438 | 92 | 68 | 1.76x | 1.69x |
| 4 | 2 | 4 KiB | 22,152 | 92 | 66 | 1.56x | 1.52x |
| 5 | 1 | 4 KiB | 21,839 | 92 | 64 | 1.07x | 1.07x |

- Sizes are Yosys counts without clock and pads. The chip has 32,600 LUTs, 120 DSPs and 75 block RAMs.
- Speeds are calculated from simulated cycles for the first row, and from the cycle model for the others. They compare with the first design.
- **Constraints:** the two existing files, `constraints/boolean_xc7s50.xdc` and then `boolean_xc7s50_qspi_ddr.xdc`. The pins and the flash
  timing are the same, and the module and register names they look for were kept, so there is no new file.
- **The most likely surprises:** block RAM, the clock speed of the fast vector units (nobody has ever timed them), and the flash input timing.
- If timing fails, a smaller variant hardly helps. Read `build/joined/<variant>/timing.rpt` first. `FAST_UNITS=0` tells whether the fast units are
  to blame.
- The weights end at address 0x280000 + 6,981,696. The board needs the flash's QUAD bit ([bring-up](BRINGUP_BOOLEAN.md)).
