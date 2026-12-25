// Decode engine for 1 to TOKENS tokens per pass: one RunQIntegerLlama.forward_argmax step per token, one read of the weights per pass.
//
// Weights stream from a byte image (tools/decode/pack_decode_image.py) through an 8-bit
// valid/ready port with a seek request; the KV cache and all activations stay on chip.
// A prefetcher streams the pass's image segments in order (embedding codes and scales of each token, layers,
// classifier) into a FIFO_DEPTH-byte FIFO, so flash reads overlap compute; the
// sequencer only pops bytes. Flash protocol: seek_req (one cycle) loads seek_addr; st_valid must
// be low in that cycle; afterwards bytes arrive in address order under valid/ready.
// A fixed-function sequencer walks the per-layer step list below (parameterized by the model
// configuration), driving the verified units: gemv_unit, act_quant, rmsnorm, vec_alu, attention.
//
//   embed -> seek layers -> per layer: rms_att, quant, wq, wk, wv, rope q, rope k, kv store,
//   attention, quant, wo, add, rms_ffn, quant, w1, w3, swiglu, quant, w2, add
//   -> rms_final, quant, seek classifier, classifier GEMV + argmax (lowest index wins ties).
// Scratch buffers: X residual, XB norm/attention out, Q, K, V, H1, H3, T (GEMV temp). Buffers that are never needed at the same
// time share space (function sa).
//
// Several tokens per pass. Every step finishes for all tokens of the pass before the next step begins; `slot` is the token at work.
//   matrix steps   load one weight tile, use it for every token, then load the next (G_START to G_WRITE repeat per slot)
//   RMSNorm        the first token reads the weights from the stream, the others reuse the unit's copy
//   KV store       runs for all tokens before attention starts, so a token sees the ones before it. Attention reads positions
//                  0 to its own, so it never sees the ones after it.
// Nothing is kept from one pass to the next except the KV cache, and a pass writes only the positions it is given. Rejected
// tokens therefore need no cleanup: the next pass starts at the first rejected position and overwrites it before anything reads it.
//
// Request: count, pos and tokens are taken in the cycle of start while busy is low. Token i is tokens[16*i +: 16] and sits at
// position pos + i. Reply: one res_valid per token, in token order, with the model's choice after that token and its logit. done
// comes with the last one. A request that does not fit (count 0, count > TOKENS, or past the context) gets done without any result
// and changes nothing. Token ids are not checked. Comparing guesses with results is the serial controller's work
// (docs/SERIAL_BATCH_PROTOCOL.md). To abort a pass, raise rst and repeat the pass from the same pos: the KV cache survives.
//
// This is the second design (rtl/decode is the implemented one): 16 KiB flash FIFO, shared scratch space, 24-bit KV scales.
module top_decode
    import decode_pkg::*;
#(
    parameter int D = 64, H = 172, NL = 5, NH = 8, NKV = 4, HS = 8, VOCAB = 512, MAX_SEQ = 64,
    parameter int KV4 = 0,
    parameter int TOKENS = 1,                        // most tokens per pass, 1 to 4. Sizes the scratch, input codes and input scales
    parameter int FAST_UNITS = 1,                    // 1: pipelined attention, RMSNorm and vector unit (docs/VEC2.md). 0: the first design's units
    parameter int KV_SCALE_BITS = 24,                // stored bits of a KV scale; kv_scale_err reports one that does not fit
    parameter int CLS4 = 1, WQ4 = 0, WK4 = 0, WV4 = 0, WO4 = 0, W14 = 1, W34 = 1, W24 = 0,
    parameter longint CLS_BASE = 0, EMB_SCALE_BASE = 19456, LAYERS_BASE = 24576, IMAGE_BYTES = 220864,
    parameter int FIFO_DEPTH = 16384,                // bytes, a power of two (4096 is the first design's size)
    parameter int CLS_TILE_BYTES = 608, CLS_KB = 32, CLS_G = 2,
    parameter longint RECIP_D = 67108864, NORM_MULT = 1072658993, EPS = 297,
    parameter int GFB = 12, NORM_SHIFT = 33,
    parameter longint SILU_MULT = 930645194, SWIGLU_MULT = 888647850, SCORE_MULT = 1028527294,
    parameter int SILU_SHIFT = 37, SWIGLU_SHIFT = 43, SCORE_SHIFT = 46,
    parameter ROPE_CS = "rtl/decode/luts/rope_cs_q15_h8.mem",
    parameter int ROPE_DEPTH = 2048
) (
    input  logic               clk,
    input  logic               rst,
    input  logic               start,
    input  logic [2:0]         count,               // tokens in this pass
    input  logic [$clog2(MAX_SEQ)-1:0] pos,         // position of the first one
    input  logic [16*TOKENS-1:0] tokens,
    output logic               seek_req,
    output logic [31:0]        seek_addr,
    input  logic               st_valid,
    input  logic [7:0]         st_data,
    output logic               st_ready,
    output logic               busy,
    output logic               done,
    output logic               res_valid,
    output logic [15:0]        res_token,
    output logic signed [31:0] res_logit,
    output logic               logit_valid,         // every logit, 16 of each token in turn
    output logic [1:0]         logit_slot,          // the token it belongs to
    output logic [15:0]        logit_idx,
    output logic signed [31:0] logit_val,
    output logic               kv_scale_err         // a KV scale was too large to store: results are wrong until a pass starts at position 0
);
    localparam int KVD    = NKV * HS;
    localparam int MAXLEN = (D > H) ? D : H;
    // scratch: X, XB, Q, K, V, T hold at most max(D, KVD) words, H1 and H3 hold H. One token needs WPT words: X, and one region
    // that the other buffers share.
    localparam int SSZ    = (D > KVD) ? D : KVD;
    localparam int WPT    = SSZ + ((3 * SSZ > 2 * H) ? 3 * SSZ : 2 * H);
    localparam int SCR_N  = TOKENS * WPT;
    localparam int TKW    = (TOKENS > 1) ? $clog2(TOKENS) : 1;
    localparam int SAW    = $clog2(SCR_N);
    localparam int LW     = $clog2(MAXLEN) + 1;
    localparam int GMAX   = (MAXLEN + 31) / 32;
    localparam int KBMAX  = MAXLEN;
    localparam int KV_MUL = NH / NKV;
    localparam int PW     = $clog2(MAX_SEQ);
    localparam logic [2:0] BX = 3'd0, BXB = 3'd1, BQ = 3'd2, BK = 3'd3, BV = 3'd4, BH1 = 3'd5, BH3 = 3'd6, BT = 3'd7;

    // ---------------- scratch memory ----------------
`ifdef DECODE_CHECK
    logic               chk_rd = 1'b0;    // a scratch read was started, and for which buffer of which token
    logic [2:0]         chk_rbuf, chk_wbuf;
    logic [TKW-1:0]     chk_rslot, chk_wslot;
    logic [TKW+2:0]     chk_owner [SCR_N];
`endif
    logic [TKW-1:0]     slot, last;       // the token at work, and the last one of this pass
    logic [SAW-1:0]     rd_addr, wr_addr;
    logic signed [31:0] scr_q, wr_data;
    logic               wr_en;
    scratch_ram #(.DEPTH(SCR_N)) scr (.clk, .we(wr_en), .waddr(wr_addr), .wdata(wr_data), .raddr(rd_addr), .rdata(scr_q));
    // Address of word i of a buffer. The region after X is used three times per layer:
    //   attention     Q | K, then XB once K is in the KV cache | V
    //   projection    T (over Q) | XB, already turned into input codes
    //   feed-forward  XB is turned into codes first, then H1 | H3, then T (over H1, already turned into codes)
    // tools/specdec/budget.py proves this order never reads a word that was overwritten; DECODE_CHECK checks it in simulation.
    function automatic logic [SAW-1:0] sa(input logic [2:0] b, input logic [LW-1:0] i);
        logic [31:0] off;
        case (b)
            BX:      off = 0;
            BQ, BT, BH1: off = SSZ;
            BK, BXB: off = 2 * SSZ;
            BV:      off = 3 * SSZ;
            default: off = SSZ + H;       // BH3
        endcase
        return SAW'(32'(slot) * WPT + off + 32'(i));
    endfunction
    task automatic scr_read(input logic [2:0] b, input logic [LW-1:0] i);
        rd_addr <= sa(b, i);
`ifdef DECODE_CHECK
        chk_rd <= 1'b1; chk_rbuf <= b; chk_rslot <= slot;
`endif
    endtask
    task automatic scr_write(input logic [2:0] b, input logic [LW-1:0] i, input logic signed [31:0] value);
        wr_en <= 1'b1; wr_addr <= sa(b, i); wr_data <= value;
`ifdef DECODE_CHECK
        chk_wbuf <= b; chk_wslot <= slot;
`endif
    endtask

    // input codes and their scales, also per token
    (* ram_style = "distributed" *) logic signed [7:0]  qc [TOKENS * MAXLEN];
    logic signed [7:0]  qc_q;
    logic [LW-1:0]      qc_raddr, qc_ra;
    logic [31:0]        qs [TOKENS * GMAX];
    always_ff @(posedge clk) qc_q <= qc[32'(slot) * MAXLEN + 32'(qc_ra)];

    // ---------------- GEMV tile buffers ----------------
    // One 16-byte row per k index (row r = byte lane r), written one byte at a time as rows arrive,
    // read k-major as a registered 128-bit word -> a 128-bit-wide RAM with byte write enables.
    logic [127:0] tbuf [KBMAX];
    logic [127:0] tb_word;
    logic [7:0]   tb_q [16];
    logic [LW-1:0] tb_raddr, tb_ra;
    logic          tb_we;
    logic [3:0]    tb_wr;
    logic [LW-1:0] tb_wa;
    logic [LW-1:0] sc_ra;
    logic          sc_we;
    logic [4:0]    sc_wr;
    logic [5:0]    sc_wg;
    logic [31:0]   mrf_q [16];
    logic [7:0]    srf_q [16];
    logic [PW-1:0] pos_r, pos_s;     // position of the pass's first token, and of the token at work
    logic [4:0]    layer;
    always_ff @(posedge clk) pos_s <= pos_r + PW'(slot);      // one cycle after slot; the first use is several cycles later
    wire fits = (count != 3'd0) && (32'(count) <= TOKENS) && (32'(pos) + 32'(count) <= MAX_SEQ);
    logic new_text;                  // a pass starts at position 0
    // ---------------- units ----------------
    logic gv_start, gv_in_valid, gv_in_ready, gv_busy, gv_done, gv_int4, gv_nib, gv_chunk_last, gv_tile_last;
    logic [16*8-1:0]  gv_w;
    logic [16*32-1:0] gv_mult, gv_res;
    logic [16*8-1:0]  gv_shift;
    logic [31:0]      gv_act_scale;
    decode_gemv_unit gemv (.clk, .rst, .start(gv_start), .in_valid(gv_in_valid), .in_ready(gv_in_ready),
        .int4_mode(gv_int4), .nibble_hi(gv_nib), .act_code(qc_q), .weight_bytes(gv_w),
        .chunk_last(gv_chunk_last), .tile_last(gv_tile_last), .act_scale(gv_act_scale),
        .multipliers(gv_mult), .shifts(gv_shift), .busy(gv_busy), .done(gv_done), .result(gv_res));

    logic aq_in_valid, aq_in_last, aq_qmax7, aq_in_ready, aq_code_valid, aq_done;
    logic signed [31:0] aq_raw;
    logic signed [7:0]  aq_code;
    logic [31:0]        aq_scale;
    act_quant #(.MAX_GROUP(64)) aq (.clk, .rst, .in_valid(aq_in_valid), .in_last(aq_in_last), .qmax7(aq_qmax7),
        .raw_in(aq_raw), .in_ready(aq_in_ready), .code_valid(aq_code_valid), .code_out(aq_code),
        .scale_out(aq_scale), .done(aq_done));

    logic rm_in_valid, rm_in_last, rm_in_ready, rm_out_valid, rm_done;
    logic signed [31:0] rm_x, rm_out;
    logic [15:0] rm_gamma;
    wire rm_keep = (slot != '0);
`define RMS_PORTS .clk, .rst, .recip_d(33'(RECIP_D)), .gfb(5'(GFB)), .mult(32'(NORM_MULT)), \
        .shift(7'(NORM_SHIFT)), .eps(64'(EPS)), .in_valid(rm_in_valid), .in_last(rm_in_last), .x_in(rm_x), \
        .gamma_in(rm_gamma), .gamma_keep(rm_keep), .in_ready(rm_in_ready), .out_valid(rm_out_valid), .out(rm_out), .done(rm_done)
    if (FAST_UNITS != 0) begin : g_rms_fast
        rmsnorm_fast #(.MAX_D(D)) rms (`RMS_PORTS);
    end else begin : g_rms
        rmsnorm #(.MAX_D(D)) rms (`RMS_PORTS);
    end

    logic [1:0] va_op;
    logic va_op_start, va_in_valid, va_in_ready, va_out_valid;
    logic signed [31:0] va_a, va_b, va_out0, va_out1;
    logic [31:0] va_m;
    logic [6:0]  va_sh;
    wire [15:0] va_base = 16'(32'(pos_s) * (HS / 2));
`define VA_PORTS .clk, .rst, .op(va_op), .op_start(va_op_start), .rope_base(va_base), .rope_half(6'(HS / 2)), \
        .silu_mult(32'(SILU_MULT)), .silu_shift(7'(SILU_SHIFT)), .swiglu_mult(32'(SWIGLU_MULT)), \
        .swiglu_shift(7'(SWIGLU_SHIFT)), .in_valid(va_in_valid), .a(va_a), .b(va_b), .m(va_m), .sh(va_sh), \
        .in_ready(va_in_ready), .out_valid(va_out_valid), .out0(va_out0), .out1(va_out1)
    if (FAST_UNITS != 0) begin : g_va_fast
        vec_alu_fast #(.ROPE_DEPTH(ROPE_DEPTH), .ROPE_CS(ROPE_CS)) va (`VA_PORTS);
    end else begin : g_va
        vec_alu #(.ROPE_DEPTH(ROPE_DEPTH), .ROPE_CS(ROPE_CS)) va (`VA_PORTS);
    end

    logic at_kv_we, at_kv_is_v, at_start, at_busy, at_out_valid, at_done;
    logic [HS*8-1:0] hcodes;
    logic [31:0]     hscale;
    logic signed [31:0] at_out;
    logic [$clog2(NKV)-1:0] at_head;
    wire [PW-1:0] at_kv_pos = pos_s, at_pos = pos_s;        // the entry to store, and the last one attention may read
`define AT_PARAMETERS .LAYERS(NL), .MAX_SEQ(MAX_SEQ), .KV_HEADS(NKV), .HS(HS), .CB(KV4 ? 4 : 8), .LANES(HS < 8 ? HS : 8), .SB(KV_SCALE_BITS)
`define AT_PORTS .clk, .rst, .score_mult(32'(SCORE_MULT)), .score_shift(7'(SCORE_SHIFT)), .kv4(KV4 != 0), \
        .kv_we(at_kv_we), .kv_is_v(at_kv_is_v), .kv_layer($clog2(NL)'(layer)), .kv_pos(at_kv_pos), \
        .kv_head(at_head), .kv_codes(hcodes), .kv_scale(hscale), .start(at_start), .layer($clog2(NL)'(layer)), \
        .head(at_head), .pos(at_pos), .q_codes(hcodes), .q_scale(hscale), .busy(at_busy), \
        .out_valid(at_out_valid), .out(at_out), .done(at_done), .err_clear(new_text), .kv_scale_err
    if (FAST_UNITS != 0) begin : g_attn_fast
        attention_fast #(`AT_PARAMETERS) attn (`AT_PORTS);
    end else begin : g_attn
        attention #(`AT_PARAMETERS) attn (`AT_PORTS);
    end
`undef RMS_PORTS
`undef VA_PORTS
`undef AT_PARAMETERS
`undef AT_PORTS

    // ---------------- sequencer ----------------
    typedef enum logic [4:0] {
        ST_EMBED, ST_SEEK_L,
        L_RMS_ATT, L_Q_ATT, L_GQ, L_GK, L_GV, L_ROPE_Q, L_ROPE_K, L_KV, L_ATTN, L_Q_O, L_GO, L_ADD_O,
        L_RMS_FFN, L_Q_FFN, L_G1, L_G3, L_SWIGLU, L_Q_H, L_G2, L_ADD_F,
        ST_F_RMS, ST_F_Q, ST_SEEK_C, ST_CLS, ST_DONE
    } step_t;
    step_t step;

    typedef enum logic [5:0] {
        IDLE, DISPATCH, NEXT,
        E_SEEK, E_CODES, E_SSEEK, E_SCALES, E_RD, E_WAIT, E_ISSUE, E_OUT,
        R_RD, R_WAIT, R_G0, R_G1, R_FEED, R_OUT,
        Q_RD, Q_WAIT, Q_FEED, Q_COLLECT, Q_RET,
        G_SCALES, G_CODES, G_START, G_RUN, G_DONE, G_WRITE,
        P_RD0, P_W0, P_RD1, P_W1, P_ISSUE, P_OUT, P_WR1,
        K_START, K_WRITE, A_START, A_LAUNCH, A_COLLECT,
        V_RD0, V_W0, V_RD1, V_W1, V_ISSUE, V_OUT
    } state_t;
    state_t state, q_ret;
    assign new_text = (state == IDLE) && start && fits && (pos == '0);

    logic [LW-1:0] i, n, oi, q_start, q_len, q_group, ci, gi, qg_cnt;
    logic [2:0]    src, dst, src2;
    logic          q_head_mode;
    // GEMV op
    logic [15:0]   g_rows, g_k, g_tile, g_ntiles, kk;
    logic [LW-1:0] g_kb;
    logic          g_int4, g_cls;
    logic [4:0]    rr;
    logic [5:0]    gg, g_ngroups;
    logic [2:0]    bc;
    logic [31:0]   btmp;
    logic signed [31:0] hold;
    logic [7:0]    gamma_lo;
    logic [$clog2(NH):0] h;
    logic          kv_v;
    logic signed [31:0] best_val [TOKENS];
    logic [15:0]   best_idx [TOKENS];
    logic          refused;          // the request did not fit: finish without results
    logic          bv;               // a GEMV beat is presented

    // ---------------- prefetch FIFO (first-word-fall-through) ----------------
    // The reader keeps filling this while the arithmetic runs. At half a byte per cycle 16 KiB covers 32,768 cycles of
    // vector work before the flash has to stop; 4 KiB covered 8,192, less than one attention or RMSNorm step.
    if (TOKENS < 1 || TOKENS > 4) begin : g_bad_tokens
        $error("top_decode: TOKENS=%0d is not 1 to 4", TOKENS);
        top_decode_tokens_not_1_to_4 u_bad ();
    end
    if (MAX_SEQ < 9) begin : g_bad_context       // attention works in blocks of 16 positions, a number that must fit its counters
        $error("top_decode: MAX_SEQ=%0d is below 9", MAX_SEQ);
        top_decode_max_seq_below_9 u_bad ();
    end
    if (FIFO_DEPTH < 8 || (FIFO_DEPTH & (FIFO_DEPTH - 1)) != 0) begin : g_bad_fifo_depth
        $error("top_decode: FIFO_DEPTH=%0d is not a power of two", FIFO_DEPTH);
        top_decode_fifo_depth_not_a_power_of_two u_bad ();    // some tools ignore $error
    end
    localparam int FW = $clog2(FIFO_DEPTH);
    logic [7:0]  fmem [FIFO_DEPTH];
    logic [FW-1:0] fw_ptr, fr_ptr;
    logic [FW:0]   f_count;          // bytes in fmem not yet moved to the output register
    logic [7:0]  st_byte;            // FIFO output register
    logic        f_ov;
    wire byte_want = (state == E_CODES) || (state == E_SCALES) || ((state == R_G0 || state == R_G1) && slot == '0) ||
                     (state == G_SCALES) || (state == G_CODES);
    wire byte_ok   = f_ov && byte_want;
    wire f_push    = st_valid && st_ready;
    wire f_rd      = (f_count != 0) && (!f_ov || byte_ok);
    always_ff @(posedge clk) begin
        if (f_push) fmem[fw_ptr] <= st_data;
        if (f_rd) st_byte <= fmem[fr_ptr];
        if (rst) begin
            fw_ptr <= '0; fr_ptr <= '0; f_count <= '0; f_ov <= 1'b0;
        end else begin
            if (f_push) fw_ptr <= fw_ptr + 1'b1;
            if (f_rd) fr_ptr <= fr_ptr + 1'b1;
            f_count <= f_count + (FW+1)'(f_push) - (FW+1)'(f_rd);
            f_ov <= f_rd ? 1'b1 : (byte_ok ? 1'b0 : f_ov);
        end
    end

    always_ff @(posedge clk) begin
        for (int r = 0; r < 16; r++) if (tb_we && tb_wr == 4'(r)) tbuf[tb_wa][r*8 +: 8] <= st_byte;
        tb_word <= tbuf[tb_ra];
    end
    always_comb for (int r = 0; r < 16; r++) tb_q[r] = tb_word[r*8 +: 8];
    assign tb_we = byte_ok && ((state == E_CODES) || (state == G_CODES));
    assign tb_wr = (state == E_CODES) ? 4'd0 : rr[3:0];
    assign tb_wa = (state == E_CODES) ? g_kb : i;
    // per-row scale files (multiplier + shift per weight group), distributed RAM, asynchronous read
    assign sc_we = byte_ok && (((state == E_SCALES) && bc == 3'd4) || ((state == G_SCALES) && bc == 3'd2));
    assign sc_wr = (state == E_SCALES) ? 5'd0 : rr;
    assign sc_wg = gg;
    for (genvar r = 0; r < 16; r++) begin : g_sc
        logic [31:0] m [GMAX];
        logic [7:0]  sh [GMAX];
        always_ff @(posedge clk) if (sc_we && sc_wr == 5'(r)) begin m[sc_wg] <= (state == G_SCALES) ? {btmp[31:16], 16'b0} : btmp; sh[sc_wg] <= st_byte; end
        assign mrf_q[r] = m[sc_ra];
        assign srf_q[r] = sh[sc_ra];
    end



    // segment prefetcher: walks the pass's image segments in consumption order. Segments 0 and 1, a token's embedding codes and
    // scales, repeat for every token.
    logic [1:0]  pf_seg;
    logic        pf_active, pf_seek;
    logic [31:0] pf_left;
    logic [16*TOKENS-1:0] pf_toks;     // the token being fetched is in the low 16 bits
    logic [TKW-1:0]       pf_more;     // tokens still to fetch after it
    wire  [15:0] pf_tok = pf_toks[15:0];
    assign st_ready = pf_active && !pf_seek && (pf_left != 0) && (f_count < (FW+1)'(FIFO_DEPTH - 2));
    always_ff @(posedge clk) begin
        seek_req <= 1'b0;
        if (rst) begin
            pf_active <= 1'b0; pf_seek <= 1'b0;
        end else if (state == IDLE && start && fits) begin
            pf_active <= 1'b1; pf_seg <= 2'd0; pf_seek <= 1'b1; pf_toks <= tokens; pf_more <= TKW'(count - 3'd1);
        end else if (pf_active) begin
            if (pf_seek) begin
                seek_req <= 1'b1; pf_seek <= 1'b0;
                case (pf_seg)
                    2'd0: begin seek_addr <= 32'(CLS_BASE) + 32'(pf_tok >> 4) * CLS_TILE_BYTES + CLS_G * 48 + 32'(pf_tok[3:0]) * CLS_KB;
                                pf_left <= 32'(CLS_KB); end
                    2'd1: begin seek_addr <= 32'(EMB_SCALE_BASE) + 32'(pf_tok) * (CLS_G * 5); pf_left <= 32'(CLS_G * 5); end
                    2'd2: begin seek_addr <= 32'(LAYERS_BASE); pf_left <= 32'(IMAGE_BYTES - LAYERS_BASE); end
                    default: begin seek_addr <= 32'(CLS_BASE); pf_left <= 32'(EMB_SCALE_BASE - CLS_BASE); end
                endcase
            end else if (f_push) begin
                pf_left <= pf_left - 1'b1;
                if (pf_left == 32'd1) begin
                    if (pf_seg == 2'd3) pf_active <= 1'b0;
                    else if (pf_seg == 2'd1 && pf_more != '0) begin
                        pf_seg <= 2'd0; pf_seek <= 1'b1; pf_toks <= pf_toks >> 16; pf_more <= pf_more - 1'b1;
                    end else begin pf_seg <= pf_seg + 1'b1; pf_seek <= 1'b1; end
                end
            end
        end
    end
    assign busy = (state != IDLE);

    // GEMV beats, one per cycle: beat kk is presented from memories read with kk's address in the
    // previous cycle; the next address is kk+1 only if beat kk is accepted, so a stall holds the data.
    wire        gv_accept = (state == G_RUN) && bv && gv_in_ready;
    wire [15:0] k_next    = gv_accept ? kk + 1'b1 : kk;
    always_comb begin
        tb_ra = (state == G_RUN) ? (g_int4 ? LW'(k_next >> 1) : LW'(k_next)) : tb_raddr;
        qc_ra = (state == G_RUN) ? LW'(k_next) : qc_raddr;
    end
    assign gv_in_valid   = (state == G_RUN) && bv;
    assign gv_int4       = g_int4;
    assign gv_nib        = kk[0];
    assign gv_chunk_last = ((kk[4:0] == 5'd31) || (kk + 1'b1 == g_k));
    assign gv_tile_last  = (kk + 1'b1 == g_k);
    assign gv_act_scale  = qs[32'(slot) * GMAX + 32'(kk >> 6)];
    assign sc_ra         = (state == E_ISSUE) ? LW'(i >> 5) : LW'(kk >> 5);   // scale files: embedding row 0 or GEMV group
    always_comb for (int r = 0; r < 16; r++) begin
        gv_w[r*8 +: 8]       = tb_q[r];
        gv_mult[r*32 +: 32]  = mrf_q[r];
        gv_shift[r*8 +: 8]   = srf_q[r];
    end

    function automatic logic signed [31:0] nib(input logic [7:0] b, input logic hi);
        return hi ? 32'($signed(b[7:4])) : 32'($signed(b[3:0]));
    endfunction

    task automatic gemv_cfg(input logic [15:0] rows, input logic [15:0] k, input logic int4, input logic [2:0] d, input logic cls);
        g_rows <= rows; g_k <= k; g_int4 <= int4; dst <= d; g_cls <= cls;
        g_ntiles <= (rows + 16'd15) >> 4; g_tile <= '0;
        g_kb <= int4 ? LW'(k >> 1) : LW'(k);
        g_ngroups <= 6'((k + 16'd31) >> 5);
        gg <= '0; rr <= '0; bc <= '0;
        state <= G_SCALES;
    endtask
    task automatic quant_cfg(input logic [2:0] s, input logic [LW-1:0] st, input logic [LW-1:0] len,
                             input logic [LW-1:0] grp, input logic q7, input logic head_mode, input state_t ret);
        src <= s; q_start <= st; q_len <= len; q_group <= grp; aq_qmax7 <= q7; q_head_mode <= head_mode;
        q_ret <= ret; i <= '0; ci <= '0; gi <= '0; qg_cnt <= '0; state <= Q_RD;
    endtask

    always_ff @(posedge clk) begin
`ifdef DECODE_CHECK
        chk_rd <= 1'b0;
`endif
        // single-cycle strobes
        wr_en <= 1'b0; gv_start <= 1'b0; aq_in_valid <= 1'b0; rm_in_valid <= 1'b0;
        va_in_valid <= 1'b0; va_op_start <= 1'b0; at_kv_we <= 1'b0; at_start <= 1'b0; done <= 1'b0;
        logit_valid <= 1'b0; res_valid <= 1'b0;
        if (rst) begin
            state <= IDLE; slot <= '0;
        end else case (state)
            IDLE: if (start) begin
                pos_r <= pos; layer <= '0; slot <= '0; refused <= !fits;
                last <= fits ? TKW'(count - 3'd1) : '0;
                step <= step_t'(fits ? ST_EMBED : ST_DONE); state <= DISPATCH;
            end
            DISPATCH: case (step)
                ST_EMBED:  state <= E_SEEK;
                ST_SEEK_L: state <= NEXT;      // the prefetcher already moved on to the layers segment
                L_RMS_ATT, L_RMS_FFN, ST_F_RMS: begin src <= BX; dst <= BXB; i <= '0; oi <= '0; state <= R_RD; end
                L_Q_ATT, L_Q_O, L_Q_FFN, ST_F_Q: quant_cfg(BXB, '0, LW'(D), LW'(64), 1'b0, 1'b0, NEXT);
                L_Q_H:     quant_cfg(BH1, '0, LW'(H), LW'(64), 1'b0, 1'b0, NEXT);
                L_GQ:      gemv_cfg(16'(D), 16'(D), WQ4 != 0, BQ, 1'b0);
                L_GK:      gemv_cfg(16'(KVD), 16'(D), WK4 != 0, BK, 1'b0);
                L_GV:      gemv_cfg(16'(KVD), 16'(D), WV4 != 0, BV, 1'b0);
                L_GO:      gemv_cfg(16'(D), 16'(D), WO4 != 0, BT, 1'b0);
                L_G1:      gemv_cfg(16'(H), 16'(D), W14 != 0, BH1, 1'b0);
                L_G3:      gemv_cfg(16'(H), 16'(D), W34 != 0, BH3, 1'b0);
                L_G2:      gemv_cfg(16'(D), 16'(H), W24 != 0, BT, 1'b0);
                ST_CLS:    gemv_cfg(16'(VOCAB), 16'(D), CLS4 != 0, BT, 1'b1);
                L_ROPE_Q, L_ROPE_K: begin
                    src <= (step == L_ROPE_Q) ? BQ : BK; n <= LW'((step == L_ROPE_Q) ? D / 2 : KVD / 2);
                    va_op <= 2'd0; va_op_start <= 1'b1; i <= '0; state <= P_RD0;
                end
                L_KV:      begin kv_v <= 1'b0; h <= '0; state <= K_START; end
                L_ATTN:    begin h <= '0; state <= A_START; end
                L_ADD_O, L_ADD_F: begin src <= BX; src2 <= BT; dst <= BX; va_op <= 2'd2; n <= LW'(D); i <= '0; state <= V_RD0; end
                L_SWIGLU:  begin src <= BH1; src2 <= BH3; dst <= BH1; va_op <= 2'd1; n <= LW'(H); i <= '0; state <= V_RD0; end
                ST_SEEK_C: state <= NEXT;
                default: begin                 // ST_DONE: one result per cycle
                    res_valid <= !refused; res_token <= best_idx[slot]; res_logit <= best_val[slot];
                    if (slot == last) begin done <= 1'b1; state <= IDLE; end else slot <= slot + 1'b1;
                end
            endcase
            NEXT: begin                        // the same step for the next token, or the next step. Matrix steps arrive here with the last token
                if (slot != last) slot <= slot + 1'b1;
                else begin
                    slot <= '0;
                    if (step == L_ADD_F && 32'(layer) != NL - 1) begin layer <= layer + 1'b1; step <= L_RMS_ATT; end
                    else step <= step_t'(step + 1'b1);
                end
                state <= DISPATCH;
            end

            // ---------------- embedding (tied classifier row + per-group scale) ----------------
            E_SEEK: begin g_kb <= '0; state <= E_CODES; end
            E_CODES: if (byte_ok) begin
                g_kb <= g_kb + 1'b1;
                if (g_kb == LW'(CLS_KB - 1)) state <= E_SSEEK;
            end
            E_SSEEK: begin gg <= '0; bc <= '0; state <= E_SCALES; end
            E_SCALES: if (byte_ok) begin
                if (bc == 3'd4) begin
                    bc <= '0; gg <= gg + 1'b1;
                    if (gg == 6'(CLS_G - 1)) begin i <= '0; va_op <= 2'd3; state <= E_RD; end
                end else begin btmp <= {st_byte, btmp[31:8]}; bc <= bc + 1'b1; end
            end
            E_RD: begin tb_raddr <= CLS4 ? (i >> 1) : i; state <= E_WAIT; end
            E_WAIT: state <= E_ISSUE;
            E_ISSUE: begin
                va_a <= CLS4 ? nib(tb_q[0], i[0]) : 32'($signed(tb_q[0]));
                va_m <= mrf_q[0]; va_sh <= 7'(srf_q[0]); va_in_valid <= 1'b1; state <= E_OUT;
            end
            E_OUT: if (va_out_valid) begin
                scr_write(BX, i, va_out0);
                if (i == LW'(D - 1)) state <= NEXT; else begin i <= i + 1'b1; state <= E_RD; end
            end

            // ---------------- RMSNorm (gamma streamed, two bytes per element, with the pass's first token only) ----------------
            R_RD: begin scr_read(src, i); state <= R_WAIT; end
            R_WAIT: state <= R_G0;
            R_G0: if (slot != '0) begin        // the unit still has the weights (gamma_keep)
                rm_x <= scr_q; rm_in_last <= (i == LW'(D - 1)); rm_in_valid <= 1'b1;
                if (i == LW'(D - 1)) state <= R_OUT; else begin i <= i + 1'b1; state <= R_RD; end
            end else begin hold <= scr_q; if (byte_ok) begin gamma_lo <= st_byte; state <= R_G1; end end
            R_G1: if (byte_ok) begin
                rm_x <= hold; rm_gamma <= {st_byte, gamma_lo}; rm_in_last <= (i == LW'(D - 1)); rm_in_valid <= 1'b1;
                if (i == LW'(D - 1)) state <= R_OUT; else begin i <= i + 1'b1; state <= R_RD; end
            end
            R_OUT: begin
                if (rm_out_valid) begin scr_write(dst, oi, rm_out); oi <= oi + 1'b1; end
                if (rm_done) state <= NEXT;
            end

            // ---------------- act_quant over groups (QC/QS, or one head into hcodes/hscale) ----------------
            Q_RD: begin scr_read(src, q_start + i); state <= Q_WAIT; end
            Q_WAIT: state <= Q_FEED;
            Q_FEED: begin
                aq_raw <= scr_q; aq_in_valid <= 1'b1;
                aq_in_last <= (i + 1'b1 == q_len) || (qg_cnt + 1'b1 == q_group);
                i <= i + 1'b1;
                qg_cnt <= (qg_cnt + 1'b1 == q_group) ? '0 : qg_cnt + 1'b1;
                state <= state_t'(((i + 1'b1 == q_len) || (qg_cnt + 1'b1 == q_group)) ? Q_COLLECT : Q_RD);
            end
            Q_COLLECT: begin
                if (aq_code_valid) begin
                    if (q_head_mode) hcodes[ci[$clog2(HS)-1:0]*8 +: 8] <= aq_code;
                    else qc[32'(slot) * MAXLEN + 32'(ci)] <= aq_code;
                    ci <= ci + 1'b1;
                end
                if (aq_done) begin
                    if (q_head_mode) hscale <= aq_scale; else qs[32'(slot) * GMAX + 32'(gi)] <= aq_scale;
                    gi <= gi + 1'b1;
                    state <= state_t'((i == q_len) ? q_ret : Q_RD);
                end
            end

            // ---------------- GEMV tiles: load one, then use it for every token of the pass ----------------
            G_SCALES: if (byte_ok) begin
                if (bc == 3'd2) begin
                    bc <= '0; rr <= rr + 1'b1;
                    if (rr == 5'd15) begin
                        rr <= '0; gg <= gg + 1'b1;
                        if (gg + 1'b1 == g_ngroups) begin i <= '0; state <= G_CODES; end
                    end
                end else begin btmp <= {st_byte, btmp[31:8]}; bc <= bc + 1'b1; end
            end
            G_CODES: if (byte_ok) begin
                i <= i + 1'b1;
                if (i + 1'b1 == g_kb) begin
                    i <= '0; rr <= rr + 1'b1;
                    if (rr == 5'd15) begin rr <= '0; state <= G_START; end
                end
            end
            G_START: begin gv_start <= 1'b1; kk <= '0; bv <= 1'b0; state <= G_RUN; end
            G_RUN: begin
                if (!bv) bv <= 1'b1;                       // beat 0 data arrives
                else if (gv_in_ready) begin
                    if (kk + 1'b1 == g_k) begin bv <= 1'b0; state <= G_DONE; end
                    else kk <= kk + 1'b1;
                end
            end
            G_DONE: if (gv_done) begin rr <= '0; state <= G_WRITE; end
            G_WRITE: begin
                logic [15:0] row;
                logic signed [31:0] v;
                row = (g_tile << 4) + 16'(rr);
                v = gv_res[rr[3:0]*32 +: 32];
                if (row < g_rows) begin
                    if (g_cls) begin
                        logit_valid <= 1'b1; logit_slot <= 2'(slot); logit_idx <= row; logit_val <= v;
                        if (row == '0 || v > best_val[slot]) begin best_val[slot] <= v; best_idx[slot] <= row; end
                    end else begin
                        scr_write(dst, LW'(row), v);
                    end
                end
                rr <= rr + 1'b1;
                if (rr == 5'd15) begin
                    rr <= '0; gg <= '0; bc <= '0;
                    if (slot != last) begin slot <= slot + 1'b1; state <= G_START; end      // same tile, next token
                    else if (g_tile + 1'b1 == g_ntiles) state <= NEXT;
                    else begin slot <= '0; g_tile <= g_tile + 1'b1; state <= G_SCALES; end
                end
            end

            // ---------------- RoPE in place over (x0, x1) pairs ----------------
            P_RD0: begin scr_read(src, i << 1); state <= P_W0; end
            P_W0: state <= P_RD1;
            P_RD1: begin hold <= scr_q; scr_read(src, (i << 1) + 1'b1); state <= P_W1; end
            P_W1: state <= P_ISSUE;
            P_ISSUE: begin va_a <= hold; va_b <= scr_q; va_in_valid <= 1'b1; state <= P_OUT; end
            P_OUT: if (va_out_valid) begin scr_write(src, i << 1, va_out0); state <= P_WR1; end
            P_WR1: begin
                scr_write(src, (i << 1) + 1'b1, va_out1);
                if (i + 1'b1 == n) state <= NEXT; else begin i <= i + 1'b1; state <= P_RD0; end
            end

            // ---------------- KV store: quantize each KV head (group HS, qmax 7|127) ----------------
            K_START: begin
                at_head <= h[$clog2(NKV)-1:0];
                quant_cfg(kv_v ? BV : BK, LW'(32'(h) * HS), LW'(HS), LW'(HS), KV4 != 0, 1'b1, K_WRITE);
            end
            K_WRITE: begin
                at_kv_we <= 1'b1; at_kv_is_v <= kv_v;
                if (32'(h) == NKV - 1) begin
                    h <= '0;
                    if (kv_v) state <= NEXT; else begin kv_v <= 1'b1; state <= K_START; end
                end else begin h <= h + 1'b1; state <= K_START; end
            end

            // ---------------- attention heads ----------------
            A_START: quant_cfg(BQ, LW'(32'(h) * HS), LW'(HS), LW'(HS), 1'b0, 1'b1, A_LAUNCH);
            A_LAUNCH: begin at_head <= $clog2(NKV)'(32'(h) / KV_MUL); at_start <= 1'b1; oi <= '0; state <= A_COLLECT; end
            A_COLLECT: begin
                if (at_out_valid) begin scr_write(BXB, LW'(32'(h) * HS) + oi, at_out); oi <= oi + 1'b1; end
                if (at_done) begin
                    if (32'(h) == NH - 1) state <= NEXT; else begin h <= h + 1'b1; state <= A_START; end
                end
            end

            // ---------------- two-operand element ops (residual add, SwiGLU) ----------------
            V_RD0: begin scr_read(src, i); state <= V_W0; end
            V_W0: state <= V_RD1;
            V_RD1: begin hold <= scr_q; scr_read(src2, i); state <= V_W1; end
            V_W1: state <= V_ISSUE;
            V_ISSUE: begin va_a <= hold; va_b <= scr_q; va_in_valid <= 1'b1; state <= V_OUT; end
            V_OUT: if (va_out_valid) begin
                scr_write(dst, i, va_out0);
                if (i + 1'b1 == n) state <= NEXT; else begin i <= i + 1'b1; state <= V_RD0; end
            end
            default: state <= IDLE;
        endcase
    end

`ifdef DECODE_CHECK
    // ---------------- simulation only: rules that wrong logits alone would not explain ----------------
    int unsigned chk_shown = 0, stat_starved = 0, stat_full = 0, stat_peak = 0;
    task automatic complain(input string what, input int unsigned a, input int unsigned b);
        chk_shown <= chk_shown + 1;
        if (chk_shown < 4) $display("CHECK %s (%0d, %0d) in step %0d of layer %0d", what, a, b, step, layer);
    endtask
    always_ff @(posedge clk) if (!rst) begin
        if (f_push && 32'(f_count) >= FIFO_DEPTH) complain("the FIFO overflowed", 32'(f_count), FIFO_DEPTH);
        if (done && !refused && (f_ov || f_count != 0 || pf_active)) complain("weights were left over at the end", 32'(f_count), pf_left);
        if (state != IDLE && slot > last) complain("a token beyond the pass is at work", 32'(slot), 32'(last));
        // every scratch word remembers which buffer of which token wrote it last
        if (wr_en) begin
            chk_owner[wr_addr] <= {chk_wslot, chk_wbuf};
            if (32'(wr_addr) / WPT != 32'(chk_wslot)) complain("a write left its token's scratch space", 32'(wr_addr), 32'(chk_wslot));
        end
        if (chk_rd && chk_owner[rd_addr] !== {chk_rslot, chk_rbuf}) complain("a scratch word was read after another buffer took it", 32'(rd_addr), 32'(chk_rbuf));
        // where the time goes: waiting for the flash, or the flash waiting for room
        if (byte_want && !f_ov) stat_starved <= stat_starved + 1;
        if (pf_active && !pf_seek && pf_left != 0 && !st_ready) stat_full <= stat_full + 1;
        if (32'(f_count) > stat_peak) stat_peak <= 32'(f_count);
        if (done) $display("STAT starved=%0d full=%0d peak=%0d", stat_starved, stat_full, stat_peak);
    end
`endif
endmodule
