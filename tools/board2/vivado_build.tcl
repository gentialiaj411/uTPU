# NEVER RUN. Written without Vivado, for a PC that has it. Only the order of the steps has been tried, with stand-ins for Vivado's
# commands (tests/test_joined.py). From the repository root:
#
#   python tools/decode/gen_luts.py
#   python tools/vocabprune/pack_pruned_image.py --vocab-keep tools/vocabprune/idmaps/idmap_8192.json --output build/vocabprune/vocab_8192.image.bin
#   vivado -mode batch -nojournal -nolog -source tools/board2/vivado_build.tcl
#   vivado ... -source tools/board2/vivado_build.tcl -tclargs 3      start at variant 3
#
# Tries the variants below from the top, and stops at the first that is placed, routed, meets timing and has no DRC error. It then writes
# build/joined/<variant>/joined.bit and joined.mcs (bitstream at 0, weights at 0x280000). Every variant leaves its reports there.
#
# Why this order. Block RAM is what will probably run out: Yosys counts almost all of the chip's 75 (docs/DECODE2.md).
#   1. Everything.
#   2. FIFO of 4 KiB instead of 16: 3 block RAMs less. Same results, a little slower, because less is read ahead during vector work.
#   3. to 5. Fewer tokens per pass: each saves about 2 more, and costs speed. One token per pass still has the new serial frames.
# If timing fails and not space, a smaller variant hardly helps. Read timing.rpt first: the vector units have never been timed.
set variants {
    {t4_fifo16k 4 16384}
    {t4_fifo4k  4 4096}
    {t3_fifo4k  3 4096}
    {t2_fifo4k  2 4096}
    {t1_fifo4k  1 4096}
}
set part  xc7s50csga324-1
set image build/vocabprune/vocab_8192.image.bin
set image_bytes 6981696
set image_at 0x00280000
set sources {
    rtl/decode2/decode_pkg.sv rtl/decode2/scratch_ram.sv rtl/decode2/rne_pipe.sv rtl/decode2/rmsnorm_fast.sv rtl/decode2/vec_alu_fast.sv
    rtl/decode2/attention_fast.sv rtl/decode2/seq_mul.sv rtl/decode2/mul_pipe.sv rtl/decode2/div_const_pipe.sv rtl/decode2/gemv_unit.sv
    rtl/decode2/act_quant.sv rtl/decode2/rmsnorm.sv rtl/decode2/vec_alu.sv rtl/decode2/attention.sv rtl/decode2/top_decode.sv
    rtl/decode2/qspi_reader.sv rtl/board/uart_rx.sv rtl/board/uart_tx.sv rtl/board/qspi_pad_regs.sv rtl/board/qspi_pads.sv
    rtl/board2/batch_ctrl.sv rtl/board2/batch_board_core.sv rtl/board2/joined_core.sv rtl/board2/boolean_batch_top.sv
}
# In this order: the second file changes the flash input timing of the first to double data rate.
set constraints {constraints/boolean_xc7s50.xdc constraints/boolean_xc7s50_qspi_ddr.xdc}

foreach f [concat $sources $constraints {rtl/decode/luts/rope_cs_q15_h48_p128.mem rtl/decode/luts/exp_q15.mem rtl/decode/luts/sigmoid_q15.mem} $image] {
    if {![file exists $f]} { error "$f is missing. Run this from the repository root, after the two python commands above" }
}
if {[file size $image] != $image_bytes} { error "$image has [file size $image] bytes instead of $image_bytes: it does not belong to this design" }

proc worst_slack {kind} {
    set paths [get_timing_paths -max_paths 1 $kind]
    if {[llength $paths] == 0} { error "no $kind path: the clocks are not constrained" }
    return [get_property SLACK $paths]
}

# Returns nothing if the variant is good, else the reason why not. A smaller design can only cure errors from opt_design on, such as a design that does not
# fit. An error before that (a file, a constraint, the RTL) stops the script, and so does one in a report.
proc implement {tokens fifo out} {
    global part sources constraints
    foreach f $sources { read_verilog -sv $f }
    foreach f $constraints { read_xdc $f }
    synth_design -top boolean_batch_top -part $part -generic TOKENS=$tokens -generic FIFO_DEPTH=$fifo
    report_utilization -file $out/synth_util.rpt
    foreach step {opt_design place_design phys_opt_design route_design} {
        if {[catch {$step} reason]} { return "$step stopped: [lindex [split $reason \n] 0]" }
    }
    write_checkpoint -force $out/routed.dcp
    report_utilization -file $out/util.rpt
    report_utilization -hierarchical -hierarchical_depth 4 -file $out/util_hier.rpt
    report_timing_summary -file $out/timing.rpt
    report_timing -delay_type min_max -max_paths 1 -from [get_ports {qspi_dq[*]}] -file $out/qspi_in_paths.rpt
    report_timing -delay_type min_max -max_paths 1 -to [get_ports {qspi_dq[*] qspi_cs_n}] -file $out/qspi_out_paths.rpt
    check_timing -file $out/check_timing.rpt
    report_methodology -file $out/methodology.rpt
    report_cdc -details -file $out/cdc.rpt
    report_drc -file $out/drc.rpt
    set setup [worst_slack -setup]
    set hold [worst_slack -hold]
    if {$setup < 0 || $hold < 0} { return "timing is not met: setup $setup ns, hold $hold ns" }
    set wrong [get_drc_violations -quiet -filter {SEVERITY == "Error" || SEVERITY == "Critical Warning"}]
    if {[llength $wrong] > 0} { return "design rule errors: $wrong" }
    puts "timing is met: setup $setup ns, hold $hold ns"
    return ""
}

set first [expr {[llength $argv] ? [lindex $argv 0] : 1}]
if {![string is integer -strict $first] || $first < 1 || $first > [llength $variants]} { error "the first variant must be 1 to [llength $variants]" }
set chosen ""
file mkdir build/joined
set summary [open build/joined/summary.txt w]
foreach variant [lrange $variants [expr {$first - 1}] end] {
    lassign $variant name tokens fifo
    set out build/joined/$name
    file mkdir $out
    create_project -in_memory -part $part
    set reason [implement $tokens $fifo $out]
    if {$reason eq ""} { set reason "good"; set chosen $name }
    puts "$name: $reason"
    puts $summary "$name: $reason"
    flush $summary
    if {$chosen ne ""} { break }
    close_project
}
close $summary
if {$chosen eq ""} { error "no variant could be built. The reasons are in build/joined/summary.txt" }

# One bit wide on purpose: the board then starts whether or not the flash's QUAD bit is set. The design itself needs QUAD = 1
# (tools/board/boolean_host.py enable-quad, docs/BRINGUP_BOOLEAN.md).
set out build/joined/$chosen
set_property BITSTREAM.GENERAL.COMPRESS TRUE [current_design]
write_bitstream -force $out/joined.bit
if {[file size $out/joined.bit] > $image_at} { error "the bitstream reaches into the weights at $image_at" }
write_cfgmem -format mcs -interface spix1 -size 16 -loadbit "up 0x00000000 $out/joined.bit" -loaddata "up $image_at $image" -file $out/joined.mcs -force
puts "built $out/joined.mcs"
