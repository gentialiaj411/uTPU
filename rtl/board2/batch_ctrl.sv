// The board's end of docs/SERIAL_BATCH_PROTOCOL.md: runs passes of 1 to MAX_COUNT tokens and checks the PC's guesses.
// The decoder side is described in docs/BATCH_DECODER_INTERFACE.md. engine/src/sim_board.cpp follows the same rules in C++.
//
//   'M' run a pass -> 'm'     'I' limits -> 'i'     'V' build -> 'v' 03     'X' new text -> 'x'     errors -> 'E' code next
//   'T' and 'S' keep the formats and behaviour of rtl/board/board_ctrl.sv, but are refused (08) from the first accepted M until X.
//
// Four rules keep a damaged line from changing the text without anyone noticing:
//   * A pass sets next_pos when it starts and again when it ends, even downwards: a repeated old frame may overwrite later positions.
//   * An M frame past position 0 must carry the number of the text the board holds. X and T close the text, so then only position 0 will do.
//   * After an unknown byte, a bad count or a bad CRC, everything is discarded until the line has been quiet for 10 ms.
//   * A pass that hits the watchdog, or ends without one result per token, resets the decoder and reports error 04.
//
// One CRC register serves both directions, since the board never listens while it sends. Replies are assembled from the live
// registers byte by byte, so they need no buffer of their own.
`ifdef BATCH_MUTANTS
`define BUG(n) (mutant == n)          // simulation only: +mutant=n plants fault n (list in tools/board2/run.py)
`else
`define BUG(n) 1'b0
`endif
module batch_ctrl #(
    parameter int CLK_HZ    = 50_000_000,
    parameter int MAX_COUNT = 4,                    // tokens per pass, 1 to 4
    parameter int VOCAB     = 8192,
    parameter int MAX_SEQ   = 128,                  // at most 256: positions are one byte
    parameter int PW        = $clog2(MAX_SEQ),
    parameter int PT_HALF   = 2,                    // SPI clock half period, in clocks
    parameter int FRAME_TMO = CLK_HZ / 100 * 34,    // 0.34 s: drop half a frame
    parameter int QUIET     = CLK_HZ / 100,         // 10 ms: how long the line must be quiet after damage
    parameter int WDOG      = CLK_HZ / 10 * 54      // 5.4 s: longest pass
) (
    input  logic                     clk, rst,
    input  logic [7:0]               rx_data,
    input  logic                     rx_valid,
    input  logic                     rx_low,        // the receive line is low now (synchronized)
    output logic [7:0]               tx_data,
    output logic                     tx_start,
    input  logic                     tx_busy,
    // decoder
    output logic                     dec_start,
    output logic                     dec_abort,
    output logic [2:0]               dec_count,
    output logic [PW-1:0]            dec_pos,
    output logic [MAX_COUNT*16-1:0]  dec_tokens,
    input  logic                     res_valid,
    input  logic [15:0]              res_token,
    input  logic signed [31:0]       res_logit,
    input  logic                     dec_done,
    input  logic                     kv_scale_err,  // with dec_done: a KV entry of this text is damaged, so the results mean nothing
    input  logic                     logit_valid,   // every logit of the first token, for T frames
    input  logic [15:0]              logit_idx,
    input  logic signed [31:0]       logit_val,
    // single-bit SPI to the flash
    output logic                     pt_active, pt_sclk, pt_cs_n, pt_mosi,
    input  logic                     pt_miso
);
    if (MAX_COUNT < 1 || MAX_COUNT > 4)   $error("batch_ctrl: MAX_COUNT must be 1 to 4");
    if (VOCAB < 1 || VOCAB > 65535)       $error("batch_ctrl: VOCAB must fit the 16 bits of the I reply");
    if (MAX_SEQ < 2 || MAX_SEQ > 256)     $error("batch_ctrl: MAX_SEQ must be 2 to 256");
`ifdef BATCH_MUTANTS
    int mutant;
    initial if (!$value$plusargs("mutant=%d", mutant)) mutant = 0;
`endif
    localparam int FBN = (4 + 2 * MAX_COUNT > 10) ? 4 + 2 * MAX_COUNT : 10;
    localparam logic [15:0] CRC_INIT = 16'hFFFF;

    typedef enum logic [3:0] {S_IDLE, S_GATHER, S_CHECK, S_RUN, S_FINISH, S_ABORT, S_QUIET, S_PT_WAIT, S_PT, S_TX, S_TX_NEXT, S_TX_END} st_t;
    st_t st;
    typedef enum logic [2:0] {K_M, K_T, K_S, K_I, K_V, K_X, K_E} kind_t;
    kind_t kind;                                    // the frame being handled, then the reply being sent

    // Bytes after the command.  M: counts pos tag text tokens...   T: token(2) pos index(2)   S: ntx nrx bytes...
    logic [7:0]  fb [FBN];
    logic [3:0]  have;                              // bytes received after the command
    logic [7:0]  prev;                              // the byte before this one
    logic [15:0] crc;
    logic        tok_bad;
    logic [8:0]  next_pos;                          // next expected position
    logic        text_open;                         // an M frame has started a text
    logic [7:0]  text_id;                           // its number
    logic [7:0]  code;                              // error to report; in S_QUIET, 0 reports nothing
    logic [31:0] tmr;                               // frame timeout, quiet time, abort length and SPI wait
    logic [31:0] cyc;
    // result of the pass
    logic [2:0]  nres, accepted;
    logic        alive;                             // every guess so far was right
    logic [15:0] tok_r;
    logic [31:0] val_r;                             // logit of tok_r, or the logit a T frame asked for
    logic [3:0]  rptr, rlen;
    // SPI
    logic [7:0]  rb [8];
    logic [8:0]  bit_i, bit_n;
    logic [2:0]  pstate;
    logic [7:0]  hc;

    // ---------------- CRC-16, polynomial 1021, one byte per clock ----------------
    function automatic logic [15:0] crc_byte(input logic [15:0] c, input logic [7:0] d, input logic [15:0] poly);
        logic [15:0] r;
        r = c ^ {d, 8'h00};
        for (int i = 0; i < 8; i++) r = r[15] ? ({r[14:0], 1'b0} ^ poly) : {r[14:0], 1'b0};
        return r;
    endfunction
    logic [7:0] txb;
    wire [15:0] crc_next = crc_byte(crc, (st == S_TX) ? txb : rx_data, `BUG(2) ? 16'h8005 : 16'h1021);

    // ---------------- the frame ----------------
    wire [3:0] nh        = have + 4'd1;
    wire [2:0] m_count   = fb[0][2:0];
    wire [2:0] m_given   = fb[0][6:4];
    wire [3:0] m_tok_end = 4'd4 + {m_count, 1'b0};           // bytes after the command, without the CRC (at most 12)
    wire       is_m      = (kind == K_M);
    wire       is_t      = (kind == K_T);
    wire [3:0] rx_cnt    = rx_data[3:0], rx_giv = rx_data[7:4];
    wire       bad_count = (rx_cnt == 0) || (rx_cnt > 4'(MAX_COUNT)) || (rx_giv == 0 && !`BUG(31)) || (rx_giv > rx_cnt && !`BUG(16));
    // the high byte of a token is arriving
    wire       tok_hi    = is_t ? (have == 4'd1) : is_m && have > 4'd4 && have[0] && have < m_tok_end && !(`BUG(27) && have > 4'd5);
    wire       complete  = is_m ? (nh >= 4'd2 && nh == m_tok_end + 4'd2) : is_t ? (nh == 4'd5) : (nh >= 4'd2 && nh == 4'd2 + fb[0][3:0]);
    wire       s_bad     = (kind == K_S) && nh == 4'd2 && (fb[0] > 8'd8 || rx_data > 8'd8);

    wire [2:0] count     = is_m ? m_count : 3'd1;
    wire [2:0] given     = is_m ? m_given : 3'd1;
    wire [8:0] pos       = {1'b0, is_m ? fb[1] : fb[2]};
    wire       pos_bad   = pos + (`BUG(17) ? 9'd1 : 9'(count)) > 9'(MAX_SEQ);
    wire       gap_bad   = pos > next_pos;
    wire       other_bad = is_m && pos != 0 && ((!text_open && !`BUG(34)) || (fb[3] != text_id && !`BUG(33)));
    wire       crc_bad   = is_m && crc != 16'h0000 && !`BUG(3);

    assign dec_count = count;
    assign dec_pos   = pos[PW-1:0];
    always_comb begin
        for (int i = 0; i < MAX_COUNT; i++) dec_tokens[16*i +: 16] = `BUG(14) ? {fb[4 + 2*i], fb[5 + 2*i]} : {fb[5 + 2*i], fb[4 + 2*i]};
        if (!is_m) dec_tokens[15:0] = {fb[1], fb[0]};
    end

    // ---------------- checking the guesses ----------------
    // Results arrive in token order. Result i is the model's choice after token i, so guess i is right if it equals result i-1,
    // and only the last choice that still counts has to be kept.
    logic [15:0] guess;
    always_comb begin
        guess = '0;
        for (int i = 0; i < MAX_COUNT; i++) if (nres == 3'(i)) guess = {fb[5 + 2*i], fb[4 + 2*i]};
    end
    wire [2:0] nres_now  = (nres == 3'd7) ? 3'd7 : nres + 3'(res_valid);   // stops at 7, so too many results never look right
    wire       is_first  = (nres_now == given);               // the first choice that is news to the PC
    wire       is_right  = (nres_now > given) && (alive || `BUG(6)) && guess == tok_r;

    // ---------------- the reply ----------------
    wire crc_reply = (kind == K_M) || (kind == K_I);
    wire crc_hi    = crc_reply && rptr + 4'd2 == rlen;
    wire crc_lo    = crc_reply && rptr + 4'd1 == rlen;
    localparam logic [15:0] CTX16 = 16'(MAX_SEQ), VOC16 = 16'(VOCAB);
    wire [3:0] vptr = rptr - (is_m ? 4'd3 : 4'd1);            // token, cycles and logit are laid out alike in m and R
    logic [7:0] vbyte;
    always_comb begin
        case (vptr)
            4'd0: vbyte = tok_r[7:0];
            4'd1: vbyte = tok_r[15:8];
            4'd2: vbyte = cyc[7:0];
            4'd3: vbyte = cyc[15:8];
            4'd4: vbyte = cyc[23:16];
            4'd5: vbyte = cyc[31:24];
            4'd6: vbyte = val_r[7:0];
            4'd7: vbyte = val_r[15:8];
            4'd8: vbyte = val_r[23:16];
            default: vbyte = val_r[31:24];
        endcase
        txb = 8'h00;
        case (kind)
            K_M: case (rptr)
                4'd0: txb = 8'h6D;
                4'd1: txb = `BUG(5) ? 8'h00 : fb[2];
                4'd2: txb = {5'd0, accepted};
                default: txb = vbyte;
            endcase
            K_T: txb = (rptr == 0) ? 8'h52 : vbyte;
            K_S: txb = (rptr == 0) ? 8'h73 : (rptr == 4'd1) ? fb[1] : rb[3'(rptr - 4'd2)];
            K_I: case (rptr)
                4'd0: txb = 8'h69;
                4'd1: txb = 8'h02;                      // message format
                4'd2: txb = 8'(MAX_COUNT);
                4'd3: txb = CTX16[7:0];
                4'd4: txb = CTX16[15:8];
                4'd5: txb = VOC16[7:0];
                default: txb = VOC16[15:8];
            endcase
            K_V: txb = (rptr == 0) ? 8'h76 : 8'h03;
            K_X: txb = (rptr == 0) ? 8'h78 : 8'h01;
            default: txb = (rptr == 0) ? 8'h45 : (rptr == 4'd1) ? code : next_pos[7:0];
        endcase
        if (`BUG(25) ? crc_lo : crc_hi) txb = crc[15:8];
        if (`BUG(25) ? crc_hi : crc_lo) txb = crc[7:0];
    end

    // ---------------- SPI pins, as in board_ctrl.sv ----------------
    logic cs_n_q, sclk_q;
    assign pt_cs_n = cs_n_q;
    assign pt_sclk = sclk_q;
    wire [8:0] tx_bits = {1'b0, fb[0][4:0], 3'b000};
    wire [8:0] rx_pos  = bit_i - tx_bits;
    assign pt_mosi = (bit_i < tx_bits) ? fb[4'd2 + 4'(bit_i >> 3)][3'd7 - bit_i[2:0]] : 1'b0;

    always_ff @(posedge clk) begin
        dec_start <= 1'b0; tx_start <= 1'b0;
        if (rst) begin
            st <= S_IDLE; next_pos <= '0; text_open <= 1'b0; dec_abort <= 1'b0; crc <= CRC_INIT;
            pt_active <= 1'b0; cs_n_q <= 1'b1; sclk_q <= 1'b0;
        end else case (st)
            S_IDLE: begin
                have <= '0; tmr <= '0; rptr <= '0; code <= '0; tok_bad <= 1'b0;
                crc <= `BUG(1) ? 16'h0000 : CRC_INIT;
                if (rx_valid) case (rx_data)
                    8'h4D: begin kind <= K_M; if (!`BUG(4)) crc <= crc_next; st <= S_GATHER; end
                    8'h54, 8'h53: begin
                        kind <= (rx_data == 8'h54) ? K_T : K_S;
                        if (text_open && !`BUG(10)) begin code <= 8'h08; st <= S_QUIET; end
                        else st <= S_GATHER;
                    end
                    8'h49: begin kind <= K_I; rlen <= 4'd9; st <= S_TX; end
                    8'h56: begin kind <= K_V; rlen <= 4'd2; st <= S_TX; end
                    8'h58: begin
                        kind <= K_X; rlen <= 4'd2; st <= S_TX;
                        next_pos <= '0;
                        if (!`BUG(20)) text_open <= 1'b0;
                    end
                    default: if (!`BUG(9)) st <= S_QUIET;     // perhaps the rest of a frame whose start was lost
                endcase
            end
            S_GATHER: begin
                tmr <= tmr + 1'b1;
                if (tmr == 32'(FRAME_TMO) && !`BUG(22)) st <= S_IDLE;
                else if (rx_valid) begin
                    if (have < 4'(FBN)) fb[have] <= rx_data;
                    have <= nh; prev <= rx_data; tmr <= '0;
                    if (is_m) crc <= crc_next;
                    if (tok_hi && 32'({rx_data, prev}) >= VOCAB) tok_bad <= 1'b1;
                    if (is_m && have == 0) begin
                        if (bad_count) begin code <= 8'h06; st <= S_QUIET; end
                    end else if (s_bad) begin code <= 8'h05; kind <= K_E; rlen <= 4'd3; st <= S_TX; end
                    else if (complete) begin tmr <= '0; st <= (kind == K_S) ? S_PT_WAIT : S_CHECK; end
                end
            end
            S_CHECK: begin
                cyc <= '0; nres <= '0; accepted <= '0; alive <= 1'b0; val_r <= '0;
                crc <= `BUG(1) ? 16'h0000 : CRC_INIT;
                if (crc_bad) begin
                    code <= 8'h07;
                    if (`BUG(28)) begin kind <= K_E; rlen <= 4'd3; st <= S_TX; end
                    else st <= S_QUIET;
                end else if (tok_bad || pos_bad || gap_bad || other_bad) begin
                    code <= `BUG(15) ? (gap_bad ? 8'h03 : pos_bad ? 8'h02 : 8'h01) : (tok_bad ? 8'h01 : pos_bad ? 8'h02 : gap_bad ? 8'h03 : 8'h09);
                    kind <= K_E; rlen <= 4'd3; st <= S_TX;
                end else begin
                    // from here on, later positions no longer belong to this text
                    if (is_m) begin text_open <= 1'b1; text_id <= fb[3]; if (!`BUG(8) && !`BUG(23)) next_pos <= pos; end
                    dec_start <= 1'b1; st <= S_RUN;
                end
            end
            S_RUN: begin
                cyc <= cyc + 1'b1; tmr <= '0;
                if (res_valid) begin
                    nres <= nres_now;
                    alive <= is_first || is_right;
                    if (is_right) accepted <= accepted + 1'b1;
                    if (is_first || (is_right && !`BUG(7))) begin
                        tok_r <= res_token;
                        if (is_m) val_r <= res_logit;
                    end
                end
                if (is_t && logit_valid && logit_idx == {fb[4], fb[3]}) val_r <= logit_val;
                if (dec_done && nres_now == count && kv_scale_err && !`BUG(35)) begin
                    code <= 8'h0A; kind <= K_E; rlen <= 4'd3; st <= S_TX;       // the text ends at pos, as after 04
                end else if (dec_done) st <= (nres_now == count || `BUG(24)) ? S_FINISH : S_ABORT;
                else if (cyc >= 32'(WDOG) && !`BUG(13)) st <= S_ABORT;
            end
            S_FINISH: begin
                if (is_m) begin
                    if (!`BUG(8) || pos + 9'(given) + 9'(accepted) > next_pos)
                        next_pos <= pos + (`BUG(19) ? 9'(count) : 9'(given) + 9'(accepted));
                end else if (pos == next_pos || `BUG(29)) next_pos <= pos + 1'b1;
                if (`BUG(26)) cyc <= cyc + 1'b1;
                rlen <= is_m ? 4'd15 : 4'd11; st <= S_TX;
            end
            S_ABORT: begin
                dec_abort <= !`BUG(18); tmr <= tmr + 1'b1;
                if (tmr == 32'd16) begin dec_abort <= 1'b0; code <= 8'h04; kind <= K_E; rlen <= 4'd3; st <= S_TX; end
            end
            S_QUIET: begin
                // bytes with a bad stop bit never reach rx_valid, so the line itself counts too
                if ((rx_valid || (rx_low && !`BUG(32))) && !`BUG(12)) tmr <= '0; else tmr <= tmr + 1'b1;
                if (tmr >= 32'(`BUG(11) ? QUIET / 2 : QUIET) && !rx_valid) begin
                    kind <= K_E; rlen <= 4'd3; st <= (code != 0) ? S_TX : S_IDLE;
                end
            end
            // Let the flash reader's last clocks pass before the pins change hands.
            S_PT_WAIT: begin
                tmr <= tmr + 1'b1;
                if (tmr[7:0] == 8'd255) begin
                    pt_active <= 1'b1; cs_n_q <= 1'b1; sclk_q <= 1'b0; bit_i <= '0; hc <= '0; pstate <= 3'd0;
                    bit_n <= {fb[0][5:0], 3'b000} + {fb[1][5:0], 3'b000}; st <= S_PT;
                end
            end
            S_PT: begin
                hc <= hc + 1'b1;
                case (pstate)
                    3'd0: if (hc == 8'd3) begin cs_n_q <= 1'b0; hc <= '0; pstate <= 3'd1; end
                    3'd1: if (hc == 8'(PT_HALF - 1)) begin                  // clock low
                              hc <= '0;
                              if (bit_i == bit_n) pstate <= 3'd5; else begin sclk_q <= 1'b1; pstate <= 3'd2; end
                          end
                    3'd2: if (hc == 8'(PT_HALF - 1)) begin                  // clock high; sample before it falls
                              if (bit_i >= tx_bits) rb[3'(rx_pos >> 3)] <= {rb[3'(rx_pos >> 3)][6:0], `BUG(30) ? ~pt_miso : pt_miso};
                              sclk_q <= 1'b0; bit_i <= bit_i + 1'b1; hc <= '0; pstate <= 3'd1;
                          end
                    3'd5: if (hc == 8'd3) begin cs_n_q <= 1'b1; hc <= '0; pstate <= 3'd6; end
                    3'd6: if (hc == 8'd7) begin pt_active <= 1'b0; rlen <= 4'd2 + fb[1][3:0]; st <= S_TX; end
                    default: ;
                endcase
            end
            S_TX: if (!tx_busy) begin
                tx_data <= txb; tx_start <= 1'b1; st <= S_TX_NEXT;
                if (!crc_hi && !crc_lo) crc <= crc_next;
            end
            S_TX_NEXT: begin                                                // tx_busy rises during this clock
                rptr <= rptr + 1'b1;
                st <= (rptr + 1'b1 == rlen) ? (`BUG(21) ? S_IDLE : S_TX_END) : S_TX;
            end
            S_TX_END: if (!tx_busy) st <= S_IDLE;                           // bytes that arrive during a reply are ignored
            default: st <= S_IDLE;
        endcase
    end
endmodule
`undef BUG
