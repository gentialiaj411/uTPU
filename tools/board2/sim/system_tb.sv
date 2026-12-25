// The joined design with the pins of the flash model connected. One clock is 2 ns here, so the flash model's times are divided by ten.
// CLK_HZ only sets the length of a serial bit and the controller's time limits, in clocks. The decoder and the flash do not depend on it.
module system_tb #(
    parameter int CLK_HZ = 921_600, TOKENS = 4, FAST_UNITS = 1, FIFO_DEPTH = 16384, KV_SCALE_BITS = 24,
    parameter int FLASH_BASE = 32'h0028_0000, FLASH_SIZE = 1024,
    parameter string IMG = "flash.mem"
) (
    input  logic clk, rst, rxd, hold, lose,
    output logic txd, started, aborted, finished,
    output logic between_bytes       // a reset now would not cut a flash byte or command in half
);
    wire       pad_sclk, pad_cs_n;
    wire [3:0] pad_io_o, pad_io_t, f_o, f_oe;
    tri  [3:0] bus;
    joined_core #(.CLK_HZ(CLK_HZ), .TOKENS(TOKENS), .FAST_UNITS(FAST_UNITS), .FIFO_DEPTH(FIFO_DEPTH), .KV_SCALE_BITS(KV_SCALE_BITS), .FLASH_BASE(FLASH_BASE)
        `MODEL_PARAMETERS) dut (.clk, .rst, .uart_rx(rxd), .uart_tx(txd), .pad_sclk, .pad_cs_n, .pad_io_o, .pad_io_t, .pad_io_i(bus),
        .hold, .lose, .tb_start(started), .tb_abort(aborted), .tb_done(finished));
    assign between_bytes = !dut.pt_active && (dut.u_rd.cs_n_q || (!dut.u_rd.sclk_q && dut.u_rd.abort_ddr));
    for (genvar i = 0; i < 4; i++) begin : g_bus
        assign bus[i] = !pad_io_t[i] ? pad_io_o[i] : 1'bz;
        assign bus[i] = f_oe[i] ? f_o[i] : 1'bz;
    end
    qspi_flash_model #(.IMG(IMG), .SIZE(FLASH_SIZE), .BASE(FLASH_BASE), .ALLOW_REG_CMDS(1'b1), .LC_INIT(2'b00), .QUAD_INIT(1'b1),
        .DTV(0.65), .DTHO(0.15), .DTSU(0.2), .DTHD(0.2), .TV(0.765), .THO(0.2), .TCS(1.0), .TCSS(0.3), .TCSH(0.3), .TSU(0.3), .THD(0.2)) flash (
        .sck(pad_sclk), .cs_n(pad_cs_n), .host_o(pad_io_o), .host_oe(~pad_io_t), .flash_o(f_o), .flash_oe(f_oe));
endmodule
