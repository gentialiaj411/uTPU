// The joined design (joined_core.sv) on the Real Digital Boolean board, xc7s50csga324-1. NEVER RUN: not through Vivado, not on a board.
// Clock, reset and pads are those of rtl/board/boolean_top.sv, which has been through Vivado. Pins: constraints/boolean_xc7s50.xdc, then
// constraints/boolean_xc7s50_qspi_ddr.xdc, because the flash is read at double data rate. The constraints find u_core/u_pr and
// u_pads/u_startup by these names. Built by tools/board2/vivado_build.tcl, which sets the parameters.
module boolean_batch_top #(
    parameter int TOKENS     = 4,       // most tokens per pass, 1 to 4
    parameter int FIFO_DEPTH = 16384,   // bytes of flash read ahead: 16384 or 4096
    parameter int FAST_UNITS = 1
) (
    input  wire       clk,            // 100 MHz oscillator, pin F14
    input  wire       UART_rxd,       // host -> FPGA (V12)
    output wire       UART_txd,       // FPGA -> host (U11)
    inout  wire [3:0] qspi_dq,
    output wire       qspi_cs_n
);
    // ---- clock: 100 MHz * 10 = 1000 MHz VCO, / 20 = 50 MHz ----
    wire clk_fb, clk_fb_b, clk50_raw, clk50, locked;
    MMCME2_BASE #(
        .BANDWIDTH("OPTIMIZED"), .CLKIN1_PERIOD(10.0), .DIVCLK_DIVIDE(1), .CLKFBOUT_MULT_F(10.0),
        .CLKOUT0_DIVIDE_F(20.0), .STARTUP_WAIT("FALSE")
    ) u_mmcm (
        .CLKIN1(clk), .CLKFBIN(clk_fb_b), .CLKFBOUT(clk_fb), .CLKOUT0(clk50_raw), .LOCKED(locked), .PWRDWN(1'b0), .RST(1'b0),
        .CLKFBOUTB(), .CLKOUT0B(), .CLKOUT1(), .CLKOUT1B(), .CLKOUT2(), .CLKOUT2B(), .CLKOUT3(), .CLKOUT3B(), .CLKOUT4(), .CLKOUT5(), .CLKOUT6());
    BUFG u_fb (.I(clk_fb), .O(clk_fb_b));
    BUFG u_clk (.I(clk50_raw), .O(clk50));

    // ---- reset: held until the MMCM is locked, then 16 more cycles ----
    (* ASYNC_REG = "TRUE" *) logic [1:0] lk_sync = 2'b00;   // MMCM LOCKED -> clk50 synchronizer
    logic [4:0] rst_cnt = 5'd0;
    logic       rst = 1'b1;
    always_ff @(posedge clk50) begin
        lk_sync <= {lk_sync[0], locked};
        if (!lk_sync[1]) begin rst_cnt <= '0; rst <= 1'b1; end
        else if (rst_cnt != 5'd16) rst_cnt <= rst_cnt + 1'b1;
        else rst <= 1'b0;
    end

    // ---- core + pads ----
    logic pad_sclk, pad_cs_n; logic [3:0] pad_io_o, pad_io_t, pad_io_i;
    joined_core #(.CLK_HZ(50_000_000), .TOKENS(TOKENS), .FIFO_DEPTH(FIFO_DEPTH), .FAST_UNITS(FAST_UNITS), .DDR(1)) u_core (.clk(clk50), .rst, .uart_rx(UART_rxd), .uart_tx(UART_txd), .pad_sclk, .pad_cs_n, .pad_io_o, .pad_io_t, .pad_io_i);
    qspi_pads u_pads (.pad_sclk, .pad_cs_n, .pad_io_o, .pad_io_t, .pad_io_i, .qspi_dq, .qspi_cs_n);
endmodule
