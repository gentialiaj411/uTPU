// Test top: the new board core, and next to it today's board_ctrl on its own clock for the T, S, V and X comparison.
// The original costs nothing in the other tests, because its clock then stands still.
module board2_tb #(
    parameter int CLK_HZ = 921_600, MAX_COUNT = 4, VOCAB = 8192, MAX_SEQ = 128,
    parameter int CPB = (CLK_HZ + 57_600) / 115_200,
    parameter int PW = $clog2(MAX_SEQ)
) (
    input  logic                     clk, rst, rxd,
    output logic                     txd,
    output logic                     dec_start, dec_abort,
    output logic [2:0]               dec_count,
    output logic [PW-1:0]            dec_pos,
    output logic [MAX_COUNT*16-1:0]  dec_tokens,
    input  logic                     res_valid,
    input  logic [15:0]              res_token,
    input  logic signed [31:0]       res_logit,
    input  logic                     dec_done, kv_scale_err, logit_valid,
    input  logic [15:0]              logit_idx,
    input  logic signed [31:0]       logit_val,
    output logic                     pt_active, pt_sclk, pt_cs_n, pt_mosi,
    input  logic                     pt_miso,
    // today's controller
    input  logic                     old_clk, old_rst, old_rxd,
    output logic                     old_txd,
    output logic                     old_dec_start, old_dec_abort,
    output logic [15:0]              old_dec_token,
    output logic [PW-1:0]            old_dec_pos,
    input  logic                     old_dec_done,
    input  logic [15:0]              old_token_out,
    input  logic                     old_logit_valid,
    input  logic [15:0]              old_logit_idx,
    input  logic signed [31:0]       old_logit_val,
    output logic                     old_pt_active, old_pt_sclk, old_pt_cs_n, old_pt_mosi,
    input  logic                     old_pt_miso
);
    batch_board_core #(.CLK_HZ(CLK_HZ), .MAX_COUNT(MAX_COUNT), .VOCAB(VOCAB), .MAX_SEQ(MAX_SEQ)) dut (.uart_rx(rxd), .uart_tx(txd), .*);

    logic [7:0] rx_data, tx_data;
    logic       rx_valid, tx_start, tx_busy;
    uart_rx #(.CPB(CPB)) o_rx (.clk(old_clk), .rst(old_rst), .rxd(old_rxd), .data(rx_data), .valid(rx_valid));
    uart_tx #(.CPB(CPB)) o_tx (.clk(old_clk), .rst(old_rst), .start(tx_start), .data(tx_data), .txd(old_txd), .busy(tx_busy));
    board_ctrl #(.PW(PW), .VOCAB(VOCAB), .MAX_SEQ(MAX_SEQ), .TMO(CLK_HZ / 100 * 34), .WDOG(CLK_HZ / 10 * 54)) o_ctl (
        .clk(old_clk), .rst(old_rst), .rx_data, .rx_valid, .tx_data, .tx_start, .tx_busy,
        .dec_start(old_dec_start), .dec_abort(old_dec_abort), .dec_token(old_dec_token), .dec_pos(old_dec_pos), .dec_done(old_dec_done),
        .dec_token_out(old_token_out), .dec_logit_valid(old_logit_valid), .dec_logit_idx(old_logit_idx), .dec_logit_val(old_logit_val),
        .pt_active(old_pt_active), .pt_sclk(old_pt_sclk), .pt_cs_n(old_pt_cs_n), .pt_mosi(old_pt_mosi), .pt_miso(old_pt_miso));
endmodule
