// The whole design without vendor primitives: serial controller (batch_board_core), decoder (rtl/decode2/top_decode) and flash reader.
// Defaults: stories15M with the 8,192-token vocabulary, four tokens per pass, DDR flash reads. tests/test_joined.py compares them with
// the packed model. boolean_batch_top.sv adds the clock, the reset and the pads.
//
// What is decided here and nowhere else:
//   * Reset. The decoder is reset by rst or by an abort. The flash reader is reset by rst alone: a reset in the middle of a byte raises
//     chip select where the flash does not allow it, and is not needed, because the next pass starts with a seek and the reader then
//     drops what it holds (docs/BATCH_DECODER_INTERFACE.md).
//   * Logits. The controller wants the first token's logits only, for T frames. The decoder sends every token's.
//   * Flash pins. The controller has them while pt_active is high. It waits 256 clocks before it takes them, and never during a pass.
//   * Addresses. The decoder counts from the start of the image, which lies FLASH_BASE bytes into the flash.
`ifdef JOIN_TEST
`define JOIN(n, right, wrong) ((fault == n) ? (wrong) : (right))      // simulation only: +join=n plants fault n (list in tools/board2/system.py)
`else
`define JOIN(n, right, wrong) (right)
`endif
module joined_core #(
    parameter int CLK_HZ = 50_000_000,
    parameter int TOKENS = 4,                      // most tokens per pass, 1 to 4
    parameter int FAST_UNITS = 1,
    parameter int FIFO_DEPTH = 16384,
    parameter int KV_SCALE_BITS = 24,
    parameter logic [31:0] FLASH_BASE = 32'h0028_0000,
    parameter int DDR = 1,
    parameter int D = 288, H = 768, NL = 6, NH = 6, NKV = 6, HS = 48, VOCAB = 8192, MAX_SEQ = 128,
    parameter int KV4 = 1,
    parameter int CLS4 = 1, WQ4 = 0, WK4 = 0, WV4 = 0, WO4 = 0, W14 = 1, W34 = 1, W24 = 0,
    parameter longint CLS_BASE = 0, EMB_SCALE_BASE = 1400832, LAYERS_BASE = 1769472, IMAGE_BYTES = 6981696,
    parameter int CLS_TILE_BYTES = 2736, CLS_KB = 144, CLS_G = 9,
    parameter longint RECIP_D = 14913081, NORM_MULT = 828896808, EPS = 1034,
    parameter int GFB = 12, NORM_SHIFT = 34,
    parameter longint SILU_MULT = 884304146, SWIGLU_MULT = 742221392, SCORE_MULT = 801779553,
    parameter int SILU_SHIFT = 37, SWIGLU_SHIFT = 43, SCORE_SHIFT = 50,
    parameter ROPE_CS = "rtl/decode/luts/rope_cs_q15_h48_p128.mem",
    parameter int ROPE_DEPTH = 3072
) (
    input  logic       clk, rst,
    input  logic       uart_rx,
    output logic       uart_tx,
    // pad side of the flash pins (registered in qspi_pad_regs; pad_io_t = 1 releases the pad)
    output logic       pad_sclk, pad_cs_n,
    output logic [3:0] pad_io_o, pad_io_t,
    input  logic [3:0] pad_io_i
`ifdef JOIN_TEST
    , input logic      hold, lose               // the weight stream stops; with lose, the bytes read meanwhile are gone
    , output logic     tb_start, tb_abort, tb_done
`endif
);
    localparam int PW = $clog2(MAX_SEQ);
    logic                 dec_start, dec_abort, dec_done, dec_busy;
    logic [2:0]           dec_count;
    logic [PW-1:0]        dec_pos;
    logic [16*TOKENS-1:0] dec_tokens;
    logic                 res_valid, logit_valid, kv_scale_err;
    logic [15:0]          res_token, logit_idx;
    logic signed [31:0]   res_logit, logit_val;
    logic [1:0]           logit_slot;
    logic                 seek_req, st_valid, st_ready, rd_valid, rd_ready;
    logic [31:0]          seek_addr;
    logic [7:0]           st_data;
    logic                 r_sclk, r_cs_n, pt_active, pt_sclk, pt_cs_n, pt_mosi, sclk, cs_n;
    logic [3:0]           r_io_o, r_io_oe, io_o, io_oe, io_i;

`ifdef JOIN_TEST
    int fault;
    initial if (!$value$plusargs("join=%d", fault)) fault = 0;
    logic res_valid_q;
    always_ff @(posedge clk) res_valid_q <= res_valid;
    assign st_valid = rd_valid && !hold;
    assign rd_ready = `JOIN(12, hold ? lose : st_ready, 1'b1);
    assign tb_start = dec_start, tb_abort = dec_abort, tb_done = dec_done;
`else
    assign st_valid = rd_valid, rd_ready = st_ready;
`endif
    wire                 dec_rst    = `JOIN(1, `JOIN(11, rst | dec_abort, dec_abort), rst);
    wire                 rd_rst     = `JOIN(2, rst, rst | dec_abort);
    wire                 first_only = `JOIN(3, logit_valid && logit_slot == 2'd0, logit_valid);
    wire [31:0]          rd_addr    = `JOIN(4, seek_addr + FLASH_BASE, seek_addr);
    wire                 scale_err  = `JOIN(5, kv_scale_err, 1'b0);
    wire                 pt_own     = `JOIN(6, pt_active, 1'b0);
    wire                 pt_miso    = `JOIN(7, io_i[1], io_i[0]);
    wire [16*TOKENS-1:0] tokens     = `JOIN(8, dec_tokens, {dec_tokens[15:0], dec_tokens[16*TOKENS-1:16]});
    wire [PW-1:0]        pos        = `JOIN(9, dec_pos, {1'b0, dec_pos[PW-2:0]});
    wire [2:0]           count      = `JOIN(10, dec_count, 3'(TOKENS));
    wire                 res_now    = `JOIN(13, res_valid, res_valid_q);

    batch_board_core #(.CLK_HZ(CLK_HZ), .MAX_COUNT(TOKENS), .VOCAB(VOCAB), .MAX_SEQ(MAX_SEQ)) u_board (
        .clk, .rst, .uart_rx, .uart_tx,
        .dec_start, .dec_abort, .dec_count, .dec_pos, .dec_tokens,
        .res_valid(res_now), .res_token, .res_logit, .dec_done, .kv_scale_err(scale_err),
        .logit_valid(first_only), .logit_idx, .logit_val,
        .pt_active, .pt_sclk, .pt_cs_n, .pt_mosi, .pt_miso);

    top_decode #(.TOKENS(TOKENS), .FAST_UNITS(FAST_UNITS), .FIFO_DEPTH(FIFO_DEPTH), .KV_SCALE_BITS(KV_SCALE_BITS),
        .D(D), .H(H), .NL(NL), .NH(NH), .NKV(NKV), .HS(HS), .VOCAB(VOCAB), .MAX_SEQ(MAX_SEQ), .KV4(KV4),
        .CLS4(CLS4), .WQ4(WQ4), .WK4(WK4), .WV4(WV4), .WO4(WO4), .W14(W14), .W34(W34), .W24(W24),
        .CLS_BASE(CLS_BASE), .EMB_SCALE_BASE(EMB_SCALE_BASE), .LAYERS_BASE(LAYERS_BASE), .IMAGE_BYTES(IMAGE_BYTES),
        .CLS_TILE_BYTES(CLS_TILE_BYTES), .CLS_KB(CLS_KB), .CLS_G(CLS_G), .RECIP_D(RECIP_D), .NORM_MULT(NORM_MULT), .EPS(EPS),
        .GFB(GFB), .NORM_SHIFT(NORM_SHIFT), .SILU_MULT(SILU_MULT), .SWIGLU_MULT(SWIGLU_MULT), .SCORE_MULT(SCORE_MULT),
        .SILU_SHIFT(SILU_SHIFT), .SWIGLU_SHIFT(SWIGLU_SHIFT), .SCORE_SHIFT(SCORE_SHIFT), .ROPE_CS(ROPE_CS), .ROPE_DEPTH(ROPE_DEPTH)) u_dec (
        .clk, .rst(dec_rst), .start(dec_start), .count, .pos, .tokens,
        .seek_req, .seek_addr, .st_valid, .st_data, .st_ready,
        .busy(dec_busy), .done(dec_done), .res_valid, .res_token, .res_logit,
        .logit_valid, .logit_slot, .logit_idx, .logit_val, .kv_scale_err);

    // The constraints find u_pr by this name. CAP_DLY: qspi_pad_regs adds one register on the way out and one on the way in
    qspi_reader #(.CAP_DLY(2), .DDR(DDR)) u_rd (
        .clk, .rst(rd_rst), .seek_req, .seek_addr(rd_addr), .st_ready(rd_ready), .st_valid(rd_valid), .st_data,
        .sclk(r_sclk), .cs_n(r_cs_n), .io_o(r_io_o), .io_oe(r_io_oe), .io_i);

    assign sclk  = pt_own ? pt_sclk : r_sclk;
    assign cs_n  = pt_own ? pt_cs_n : r_cs_n;
    assign io_o  = pt_own ? {3'b110, pt_mosi} : r_io_o;            // IO2 and IO3 are WP# and HOLD# in single-bit mode: keep them high
    assign io_oe = pt_own ? 4'b1101 : r_io_oe;
    qspi_pad_regs u_pr (.clk, .sclk, .cs_n, .io_o, .io_oe, .pad_sclk, .pad_cs_n, .pad_io_o, .pad_io_t, .pad_io_i, .io_i);

`ifdef JOIN_TEST
    // Did the planted fault ever change a signal? A fault that never does proves nothing.
    logic fired = 1'b0;
    always_ff @(posedge clk) if (!fired && fault != 0 && ((fault == 1 && !rst && dec_abort) || (fault == 2 && !rst && dec_abort) || (fault == 3 && first_only != (logit_valid && logit_slot == 0))
        || (fault == 4 && seek_req && FLASH_BASE != 0) || (fault == 5 && dec_done && kv_scale_err) || (fault == 6 && pt_active) || (fault == 7 && pt_active && io_i[1] != io_i[0])
        || (fault == 8 && dec_start && tokens != dec_tokens) || (fault == 9 && dec_start && pos != dec_pos) || (fault == 10 && dec_start && count != dec_count)
        || (fault == 11 && rst && dec_busy) || (fault == 12 && rd_valid && !(hold ? lose : st_ready)) || (fault == 13 && res_now != res_valid))) begin
        fired <= 1'b1; $display("SWITCHED fault %0d changed a signal", fault);
    end
    // Rules of the interface, whatever the test looks at.
    logic [15:0] next_logit; logic [2:0] results; logic running = 1'b0, held = 1'b0;
    always_ff @(posedge clk) begin
        if (rst || dec_abort) running <= 1'b0;
        else if (dec_start) begin running <= 1'b1; next_logit <= '0; results <= '0; end
        else if (running) begin
            if (first_only) begin
                next_logit <= next_logit + 1'b1;
                if (logit_idx != next_logit) $display("CHECK logit %0d reached the controller instead of %0d", logit_idx, next_logit);
            end
            if (res_now) results <= results + 1'b1;
            if (dec_done) begin
                running <= 1'b0;
                if (32'(next_logit) + 32'(first_only) != VOCAB) $display("CHECK %0d logits reached the controller", 32'(next_logit) + 32'(first_only));
            end
        end
        if (!rst && dec_start && dec_busy) $display("CHECK the controller started a pass while the decoder was busy");
        if (!rst && pt_active && dec_busy) $display("CHECK the controller took the flash pins during a pass");
    end
`endif
endmodule
`undef JOIN
