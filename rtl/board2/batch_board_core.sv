// UART + batch_ctrl, with the decoder left as a port (docs/BATCH_DECODER_INTERFACE.md). No vendor primitives.
// The decoder and flash reader of step 4b connect here the way top_decode and qspi_reader do in rtl/board/boolean_core.sv:
// reset the decoder with rst | dec_abort and the flash reader with rst alone, and give the flash pins to pt_* while pt_active is high.
// uart_rx and uart_tx are the ones in rtl/board. Every time limit follows from CLK_HZ.
module batch_board_core #(
    parameter int CLK_HZ    = 50_000_000,
    parameter int BAUD      = 115_200,
    parameter int CPB       = (CLK_HZ + BAUD / 2) / BAUD,
    parameter int MAX_COUNT = 4,
    parameter int VOCAB     = 8192,
    parameter int MAX_SEQ   = 128,
    parameter int PW        = $clog2(MAX_SEQ),
    parameter int PT_HALF   = 2,
    parameter int FRAME_TMO = CLK_HZ / 100 * 34,
    parameter int QUIET     = CLK_HZ / 100,
    parameter int WDOG      = CLK_HZ / 10 * 54
) (
    input  logic                     clk, rst,
    input  logic                     uart_rx,
    output logic                     uart_tx,
    output logic                     dec_start,
    output logic                     dec_abort,
    output logic [2:0]               dec_count,
    output logic [PW-1:0]            dec_pos,
    output logic [MAX_COUNT*16-1:0]  dec_tokens,
    input  logic                     res_valid,
    input  logic [15:0]              res_token,
    input  logic signed [31:0]       res_logit,
    input  logic                     dec_done,
    input  logic                     kv_scale_err,
    input  logic                     logit_valid,
    input  logic [15:0]              logit_idx,
    input  logic signed [31:0]       logit_val,
    output logic                     pt_active, pt_sclk, pt_cs_n, pt_mosi,
    input  logic                     pt_miso
);
    logic [7:0] rx_data, tx_data;
    logic       rx_valid, tx_start, tx_busy;
    uart_rx #(.CPB(CPB)) u_rx (.clk, .rst, .rxd(uart_rx), .data(rx_data), .valid(rx_valid));
    uart_tx #(.CPB(CPB)) u_tx (.clk, .rst, .start(tx_start), .data(tx_data), .txd(uart_tx), .busy(tx_busy));

    // uart_rx keeps its synchronized line to itself, so the quiet timer has its own. Both need the same false path.
    (* ASYNC_REG = "TRUE" *) logic l0, l1;
    always_ff @(posedge clk) begin l0 <= uart_rx; l1 <= l0; end

    batch_ctrl #(.CLK_HZ(CLK_HZ), .MAX_COUNT(MAX_COUNT), .VOCAB(VOCAB), .MAX_SEQ(MAX_SEQ), .PW(PW), .PT_HALF(PT_HALF),
                 .FRAME_TMO(FRAME_TMO), .QUIET(QUIET), .WDOG(WDOG)) u_ctl (
        .clk, .rst, .rx_data, .rx_valid, .rx_low(!l1), .tx_data, .tx_start, .tx_busy,
        .dec_start, .dec_abort, .dec_count, .dec_pos, .dec_tokens, .res_valid, .res_token, .res_logit, .dec_done, .kv_scale_err,
        .logit_valid, .logit_idx, .logit_val, .pt_active, .pt_sclk, .pt_cs_n, .pt_mosi, .pt_miso);
endmodule
