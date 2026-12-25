// Attention for one head with the ports, parameters and results of attention.sv, pipelined.
//
//   SCORE   one position every SII cycles (6 for HS = 48): dot product, three products, two divisions, all overlapped
//   SOFT    one position per cycle, then one 40-cycle division
//   then per block of 16 positions:
//   PEAK    V entries times scale / qmax, and the largest magnitude of the block; VII cycles per position (8 for KV4)
//   DIV     40-cycle reciprocal of the peak
//   MAC     codes and their products with the probabilities; VII cycles per position
//   FIN     one element per cycle: * peak >> 15, / 127, add to the head's result
//
// The table that makes KV4 fast: a V code has 4 bits, so one position has only eight different non-zero magnitudes. The
// division and the INT8 rounding depend on nothing but the position's scale and that magnitude. So eight values per position go
// through the divider instead of HS, and LANES elements per cycle look up a finished product instead of computing it.
// With 8-bit codes (CB > 4) the table would not pay, so the elements themselves take that path, one per cycle.
//
// mul_pipe is shared by the scores, the softmax products, the INT8 codes and FIN, which never overlap. In SCORE a position
// uses it at 0, 5 and 10 cycles, and the divider at 17 and 25. SII is chosen so that no two positions meet there.
//
// score_mult, score_shift and kv4 must not change while busy, and the KV entries of the running head must not be written.
module attention_fast
    import decode_pkg::*;
#(
    parameter int    LAYERS   = 5,
    parameter int    MAX_SEQ  = 64,
    parameter int    KV_HEADS = 4,
    parameter int    HS       = 8,
    parameter int    CB       = 8,
    parameter int    LANES    = 8,
    parameter int    SB       = 24,            // stored bits of a KV scale, see attention.sv
    parameter EXP_LUT  = "rtl/decode/luts/exp_q15.mem"
) (
    input  logic                clk,
    input  logic                rst,
    input  logic [31:0]         score_mult,
    input  logic [6:0]          score_shift,
    input  logic                kv4,
    input  logic                kv_we,
    input  logic                kv_is_v,
    input  logic [$clog2(LAYERS)-1:0]   kv_layer,
    input  logic [$clog2(MAX_SEQ)-1:0]  kv_pos,
    input  logic [$clog2(KV_HEADS)-1:0] kv_head,
    input  logic [HS*8-1:0]     kv_codes,
    input  logic [31:0]         kv_scale,
    input  logic                start,
    input  logic [$clog2(LAYERS)-1:0]   layer,
    input  logic [$clog2(KV_HEADS)-1:0] head,
    input  logic [$clog2(MAX_SEQ)-1:0]  pos,
    input  logic [HS*8-1:0]     q_codes,
    input  logic [31:0]         q_scale,
    output logic                busy,
    output logic                out_valid,
    output logic signed [31:0]  out,
    output logic                done,
    input  logic                err_clear,
    output logic                kv_scale_err   // a scale did not fit. Ignores rst, like the cache entry it is about
);
    localparam int DEPTH = LAYERS * MAX_SEQ * KV_HEADS;
    localparam int AW    = $clog2(DEPTH);
    localparam int PW    = $clog2(MAX_SEQ);
    localparam int TW    = PW + 1;
    localparam int W     = SB + HS * CB;
    localparam int EW    = $clog2(HS);

    localparam int NCH  = HS / LANES;                       // cycles to read one word LANES codes at a time
    localparam bit TBL  = (CB <= 4);
    localparam int NE   = TBL ? (1 << (CB - 1)) : HS;       // values per position that go through the divider
    localparam int VII  = (NE > NCH) ? NE : NCH;
    localparam int ML   = TBL ? LANES : 1;                  // elements accumulated per cycle
    localparam int NA   = HS / ML;                          // words in the accumulator memory
    localparam int NEW  = $clog2(NE);
    localparam int NAW  = (NA > 1) ? $clog2(NA) : 1;
    localparam int LW   = (ML > 1) ? $clog2(ML) : 1;
    localparam int CW   = 8;                                // cycle-within-position counters

    function automatic int score_interval(input int least);
        int n;
        n = (least < 3) ? 3 : least;
        while (5 % n == 0 || 10 % n == 0 || 8 % n == 0) n = n + 1;
        return n;
    endfunction
    localparam int SII = score_interval(NCH);

    if (HS % LANES != 0) $error("attention_fast: HS must be a multiple of LANES");
    if (TBL && NCH > 8)  $error("attention_fast: with CB <= 4, HS / LANES must be at most 8");

    // ---------------- KV cache: the memory of attention.sv, unchanged ----------------
    localparam int TOTD = 2 * DEPTH;
    localparam int FA   = $clog2(TOTD);
    localparam int NSL  = (W + 71) / 72;
    logic [W-1:0] wword;
    always_comb begin
        wword = '0;
        wword[W-1 -: SB] = kv_scale[SB-1:0];
        for (int j = 0; j < HS; j++) wword[j*CB +: CB] = kv_codes[j*8 +: CB];
    end
    logic scale_err = 1'b0;                                 // an FPGA register starts with this value
    always_ff @(posedge clk)
        if (kv_we && (64'(kv_scale) >> SB) != 0) scale_err <= 1'b1;
`ifdef ATF_MUT_FLAG_RESET
        else if (err_clear || rst) scale_err <= 1'b0;
`else
        else if (err_clear) scale_err <= 1'b0;
`endif
    assign kv_scale_err = scale_err;
    wire [FA-1:0] wfa = FA'((32'(kv_layer) * MAX_SEQ + 32'(kv_pos)) * KV_HEADS + 32'(kv_head) + (kv_is_v ? DEPTH : 0));
    logic [FA-1:0] raddr, raddr_d;
    logic [W-1:0]  kvq_r;                                   // two cycles after raddr
    always_ff @(posedge clk) raddr_d <= raddr;
    for (genvar sl = 0; sl < NSL; sl++) begin : g_sl
        localparam int SW  = (W - 72 * sl > 72) ? 72 : (W - 72 * sl);
        localparam int BD  = (SW <= 9) ? 4096 : (SW <= 18) ? 2048 : (SW <= 36) ? 1024 : 512;
        localparam int BAW = $clog2(BD);
        localparam int NF  = TOTD / BD;
        localparam int REM = TOTD % BD;
        localparam int NB  = NF + (REM != 0 ? 1 : 0);
        logic [SW-1:0] bq [NB];
        for (genvar bk = 0; bk < NB; bk++) begin : g_b
            localparam int DB  = (bk < NF) ? BD : (1 << $clog2(REM));
            localparam int DAW = $clog2(DB);
            logic [SW-1:0] mem [DB];
            always_ff @(posedge clk) begin
                if (kv_we && (32'(wfa) >> BAW) == bk) mem[wfa[DAW-1:0]] <= wword[sl*72 +: SW];
                bq[bk] <= mem[raddr[DAW-1:0]];
            end
        end
        always_ff @(posedge clk) kvq_r[sl*72 +: SW] <= bq[32'(raddr_d) >> BAW];
    end
    function automatic logic signed [7:0] code_of(input logic [W-1:0] w, input int j);
        return 8'($signed(w[j*CB +: CB]));
    endfunction
    wire [31:0] word_scale = 32'(kvq_r[W-1 -: SB]);

    // ---------------- shared pipelines ----------------
    // A product is visible 5 cycles after its operands are selected, a quotient 8 cycles after its numerator is selected.
    // Valid bits travel in the token lines below, which a reset clears, so nothing left in a pipeline can be taken later.
    logic signed [63:0] mp_a;
    logic signed [32:0] mp_b;
    logic signed [96:0] mp_p;
    logic               mp_unused;
    mul_pipe mp (.clk, .in_valid(1'b0), .a(mp_a), .b(mp_b), .out_valid(mp_unused), .p(mp_p));

    logic               dp_d127, dp_unused;
    logic signed [63:0] dp_n, dp_q;
    logic [7:0]         dp_tag;
    div_const_pipe dp (.clk, .in_valid(1'b0), .n(dp_n), .d127(dp_d127), .tag_in(8'd0), .out_valid(dp_unused), .q(dp_q), .tag_out(dp_tag));

    logic signed [63:0] score_y;
    rne_pipe score_rne (.clk, .x($signed(mp_p[63:0])), .s(score_shift - 7'd16), .y(score_y));

    (* rom_style = "distributed" *) logic [15:0] exp_rom [1025];
    initial $readmemh(EXP_LUT, exp_rom);

    // ---------------- buffers: LUT RAM, except vbuf for 8-bit codes ----------------
    (* ram_style = "distributed" *) logic signed [31:0] sbuf [MAX_SEQ];     // scores
    (* ram_style = "distributed" *) logic [15:0]        ebuf [MAX_SEQ];     // exponentials, then probabilities
    (* ram_style = TBL ? "distributed" : "block" *) logic signed [32:0] vbuf [16 << NEW];   // V / qmax of one block
    (* ram_style = "distributed" *) logic signed [31:0] raw  [HS];

    typedef enum logic [3:0] {IDLE, SCORE, SOFT, SDIV, PEAK, PDIV, PWAIT, MAC, FIN} state_t;
    state_t state;
    assign busy = (state != IDLE);

    logic signed [7:0]  qc [HS];
    logic [31:0]        qs;
    logic [PW-1:0]      P;
    logic [FA-1:0]      k_addr, v_addr, m_addr;             // next word to read for SCORE, PEAK and MAC
    logic [TW-1:0]      t, blk, bw, stored;                 // position, block start, block width, scores stored
    logic [CW-1:0]      c;
    logic               issuing;
    logic signed [31:0] smax;
    logic [31:0]        total;
    logic [39:0]        precip;
    logic [31:0]        vrecip;
    logic [32:0]        peak;

    wire [63:0] sc_small = 64'(rshift_rne(64'(score_mult), 7'd16));

    // restoring divider (softmax and block reciprocals)
    logic [5:0]  div_i;
    logic [40:0] dv_rem;
    logic [39:0] dv_num, dv_q;
    logic [32:0] dv_den;
    wire [40:0] dv_cur  = {dv_rem[39:0], dv_num[39]};
    wire        dv_ge   = dv_cur >= 41'(dv_den);
    wire [40:0] dv_next = dv_ge ? dv_cur - 41'(dv_den) : dv_cur;
    wire [39:0] dv_qn   = {dv_q[38:0], dv_ge};
    wire        dv_up   = ({dv_next, 1'b0} > {1'b0, 41'(dv_den)}) || (({dv_next, 1'b0} == {1'b0, 41'(dv_den)}) && dv_ge);

    // ---------------- SCORE ----------------
    // sw[k]: k cycles after a chunk's read was issued. Its codes are in kvq_r at k = 3.
    logic [5:1]      sw;
    logic [CW-1:0]   swc [1:5];
    wire             s_issue = issuing && state == SCORE;
    logic signed [15:0] prods [LANES];
    logic signed [31:0] s_sum, s_acc;
    // sp[k]: k cycles after a position's dot product was complete
    logic [33:0]     sp;
    localparam int KSD = 7 + NCH;                           // from the scale in kvq_r to its multiplication
    logic [31:0]     ks [KSD + 1];
    always_ff @(posedge clk) begin
        ks[1] <= word_scale;
        for (int k = 2; k <= KSD; k++) ks[k] <= ks[k-1];
    end
    always_ff @(posedge clk) begin
        for (int l = 0; l < LANES; l++) prods[l] <= 16'(qc[EW'(32'(swc[3]) * LANES + l)]) * 16'(code_of(kvq_r, 32'(swc[3]) * LANES + l));
        begin
            logic signed [31:0] sum;
            sum = '0;
            for (int l = 0; l < LANES; l++) sum = sum + 32'(prods[l]);
            s_sum <= sum;
        end
        if (sw[5]) s_acc <= (swc[5] == '0) ? s_sum : s_acc + s_sum;
    end

    // ---------------- SOFT ----------------
    logic [3:1]         so, so_last;
    logic [PW-1:0]      so_t [1:3];
    logic signed [31:0] so_s;
    logic signed [33:0] so_d;
    logic [15:0]        so_e;
    // probabilities, computed while the first block's PEAK runs
    logic               pm_issue, pm_done;
    logic [PW-1:0]      pm_t;
    logic [6:1]         pm, pm_last;
    logic [PW-1:0]      pm_i [1:6];

    // ---------------- PEAK ----------------
    // vp[k]: k cycles after the read of a position was issued, plus its element number. Its word is in kvq_r at k = 3.
    localparam int VP = 14;
    logic [VP:1]        vp;
    logic [CW-1:0]      vpc [1:VP];
    logic [3:0]         vpi [1:VP];
    logic [15:0]        sgn;                                // sign of each position's scale
    logic signed [33:0] v_scale;
    logic signed [8:0]  v_mul;
    logic signed [63:0] v_prod;
    logic [32:0]        v_mag;
    logic               v_used;                             // this value belongs to a code that occurs in the word
    wire signed [32:0]  v_q33 = 33'(dp_q);

    // ---------------- MAC ----------------
    // mc[k]: k cycles after an element left vbuf (it is in m_v at k = 0)
    localparam int MB = 8 + NE;                             // from here on, all of the position's products are in the table
    localparam int MC = MB + 2;
    logic [MC:0]        mc;
    logic [CW-1:0]      mcc [MC + 1];
    logic [3:0]         mci [MC + 1];
    logic [MC:0]        mcl;
    logic signed [32:0] m_v;
    logic signed [63:0] m_r;
    logic [15:0]        m_p;
    assign m_r = rshift_rne($signed(mp_p[63:0]), 7'd24);

    // accumulators: ML lanes of NA words
    logic                 ac_we;
    logic                 ac_first;                         // first position of the block: replaces the old sum
    logic [NAW-1:0]       ac_a, fin_a;
    logic signed [27:0]   ac_x [ML];
    logic signed [27:0]   ac_q [ML];
    for (genvar l = 0; l < ML; l++) begin : g_acc
        (* ram_style = "distributed" *) logic signed [27:0] amem [NA];
`ifdef ATF_MUT_FIRST
        always_ff @(posedge clk) if (ac_we) amem[ac_a] <= ((ac_first && blk == '0) ? 28'sd0 : amem[ac_a]) + ac_x[l];
`else
        always_ff @(posedge clk) if (ac_we) amem[ac_a] <= (ac_first ? 28'sd0 : amem[ac_a]) + ac_x[l];
`endif
        assign ac_q[l] = amem[fin_a];
    end

    // ---------------- FIN ----------------
    logic [13:0]        fp, fpl;
    logic [EW-1:0]      fpj [14];
    logic               f_issue;
    logic [EW-1:0]      f_j;
    logic signed [27:0] f_acc;
    assign fin_a = NAW'(32'(f_j) / ML);
`ifdef ATF_MUT_RAW
    wire signed [31:0]  f_sum = raw[fpj[13]] + dp_q[31:0];
`else
    wire signed [31:0]  f_sum = ((blk == '0) ? 32'sd0 : raw[fpj[13]]) + dp_q[31:0];
`endif

    // ---------------- table of products (CB <= 4), or the single element path ----------------
    if (TBL) begin : g_tbl
        // index of a code: the low bits of its magnitude, so 0 stands for the largest magnitude. Code 0 is not looked up.
        function automatic logic [NEW-1:0] index_of(input logic signed [7:0] code);
            return code[7] ? NEW'(-code) : NEW'(code);
        endfunction
        logic [NE-1:0] chunk_used, word_used, used_1, used_2;
        logic [CW-1:0] wc;
        // which magnitudes occur: chunk k is in chunk_used at k + 4 and in word_used at k + 5
        always_ff @(posedge clk) begin
            begin
                logic [NE-1:0] u;
                u = '0;
                if (32'(vpc[3]) < NCH) for (int l = 0; l < LANES; l++) begin
                    logic signed [7:0] cd;
                    cd = code_of(kvq_r, (32'(vpc[3]) % NCH) * LANES + l);
                    if (cd != 0) u[index_of(cd)] = 1'b1;
                end
                chunk_used <= u;
            end
            word_used <= (vpc[4] == '0) ? chunk_used : word_used | chunk_used;
            if (vp[5] && vpc[5] == CW'(NCH - 1)) used_1 <= word_used;
            if (vp[13] && vpc[13] == '0) used_2 <= used_1;
        end
`ifdef ATF_MUT_USED
        assign v_used = 1'b1;
`else
        assign v_used = used_2[vpc[14][NEW-1:0]];
`endif
        always_ff @(posedge clk) begin                      // magnitude * |scale|
            v_scale <= word_scale[31] ? {2'b00, 32'(-word_scale)} : {2'b00, word_scale};
`ifdef ATF_MUT_LARGEST
            v_mul   <= 9'(vpc[3][NEW-1:0]);
`else
            v_mul   <= (vpc[3][NEW-1:0] == '0) ? 9'(NE) : 9'(vpc[3][NEW-1:0]);
`endif
        end

        // products of each magnitude's INT8 code with the probability, for both signs. The clamp makes them differ: 127 and -128.
        logic [7:0]         mag8;
        logic               sat;
        logic [15:0]        p8;
        logic [23:0]        prod8;
        logic signed [24:0] t_pos, t_neg;
        always_ff @(posedge clk) begin
            mag8  <= (m_r > 64'sd127) ? 8'd128 : 8'(m_r);
`ifdef ATF_MUT_CLAMP
            sat   <= 1'b0;
`else
            sat   <= mag8[7];
`endif
            prod8 <= m_p * mag8; p8 <= m_p;
            t_pos <= $signed({1'b0, prod8}) - (sat ? $signed({9'd0, p8}) : 25'sd0);
            t_neg <= -$signed({1'b0, prod8});
        end

        // one half is read while the other is written
        logic signed [7:0]  look [LANES];
        for (genvar l = 0; l < LANES; l++) begin : g_lane
            (* ram_style = "distributed" *) logic signed [24:0] pos_ram [2 * NE];
            (* ram_style = "distributed" *) logic signed [24:0] neg_ram [2 * NE];
            wire [NEW:0] wa = {mci[8][0], mcc[8][NEW-1:0]};
`ifdef ATF_MUT_BANK
            wire [NEW:0] ra = {1'b0, index_of(look[l])};
`else
            wire [NEW:0] ra = {mci[MB][0], index_of(look[l])};
`endif
            always_ff @(posedge clk) begin
                if (mc[8] && 32'(mcc[8]) < NE) begin pos_ram[wa] <= t_pos; neg_ram[wa] <= t_neg; end
                look[l] <= code_of(kvq_r, (32'(mcc[MB-1]) % NCH) * LANES + l);
`ifdef ATF_MUT_SCALE_SIGN
                ac_x[l] <= (look[l] == 0) ? 28'sd0 : 28'(look[l][7] ? neg_ram[ra] : pos_ram[ra]);
`else
                ac_x[l] <= (look[l] == 0) ? 28'sd0 : 28'((look[l][7] ^ sgn[mci[MB]]) ? neg_ram[ra] : pos_ram[ra]);
`endif
            end
        end
        assign ac_we    = mc[MB+1] && 32'(mcc[MB+1]) < NCH;
        assign ac_a     = NAW'(mcc[MB+1]);
        assign ac_first = (mci[MB+1] == '0);
    end else begin : g_serial
        assign v_used = 1'b1;
        always_ff @(posedge clk) begin
            v_scale <= 34'($signed(word_scale));
            v_mul   <= 9'(code_of(kvq_r, 32'(vpc[3])));
        end
        logic signed [7:0]  code8;
        logic signed [27:0] prod8;
        always_ff @(posedge clk) begin
`ifdef ATF_MUT_CLAMP
            code8 <= (m_r > 64'sd127) ? 8'sd127 : (m_r < -64'sd127) ? -8'sd127 : 8'(m_r);
`else
            code8 <= (m_r > 64'sd127) ? 8'sd127 : (m_r < -64'sd128) ? -8'sd128 : 8'(m_r);
`endif
            prod8 <= 28'($signed({1'b0, m_p}) * code8);
        end
        assign ac_x[0]  = prod8;
        assign ac_we    = mc[7];
        assign ac_a     = NAW'(mcc[7]);
        assign ac_first = (mci[7] == '0);
    end
    localparam int MLASTW = TBL ? MB + 1 : 7;               // when the accumulators are written

    // ---------------- memories ----------------
    wire [PW-1:0] eb_ra = pm_issue ? pm_t : PW'(blk + TW'(mci[5]));
    wire          eb_we = so[3] || pm[6];
    wire [PW-1:0] eb_wa = so[3] ? so_t[3] : pm_i[6];
    logic [15:0]  eb_q;
    always_ff @(posedge clk) begin
        if (sp[33]) sbuf[stored[PW-1:0]] <= dp_q[31:0];
        so_s <= sbuf[t[PW-1:0]];
        eb_q <= ebuf[eb_ra];
        if (eb_we) ebuf[eb_wa] <= so[3] ? so_e : 16'(rshift_rne($signed(mp_p[63:0]), 7'd24));
        if (vp[13] && 32'(vpc[13]) < NE) vbuf[{vpi[13], NEW'(vpc[13])}] <= v_q33;
        m_v <= vbuf[{t[3:0], NEW'(c)}];
        if (fp[13]) raw[fpj[13]] <= f_sum;
        f_acc <= ac_q[LW'(32'(f_j) % ML)];
    end
    assign m_p = eb_q;

    // ---------------- control ----------------
    wire last_c = (32'(c) == ((state == SCORE) ? SII : VII) - 1);
    wire [TW-1:0] left = TW'(P) + 1'b1 - blk;
    always_ff @(posedge clk) begin
        out_valid <= 1'b0; done <= 1'b0;

        // token lines
        sw  <= {sw[4:1], s_issue && 32'(c) < NCH};
        swc[1] <= c; for (int k = 2; k < 6; k++) swc[k] <= swc[k-1];
        sp  <= {sp[32:0], sw[5] && 32'(swc[5]) == NCH - 1};
        so  <= {so[2:1], state == SOFT && issuing};
        so_last <= {so_last[2:1], t == TW'(P)};
        so_t[1] <= t[PW-1:0]; for (int k = 2; k < 4; k++) so_t[k] <= so_t[k-1];
        pm  <= {pm[5:1], pm_issue};
        pm_last <= {pm_last[5:1], pm_t == P};
        pm_i[1] <= pm_t; for (int k = 2; k < 7; k++) pm_i[k] <= pm_i[k-1];
        vp  <= {vp[VP-1:1], state == PEAK && issuing};
        vpc[1] <= c; vpi[1] <= t[3:0];
        for (int k = 2; k <= VP; k++) begin vpc[k] <= vpc[k-1]; vpi[k] <= vpi[k-1]; end
        mc  <= {mc[MC-1:0], state == MAC && issuing};
        mcl <= {mcl[MC-1:0], t + 1'b1 == bw && 32'(c) == VII - 1};
        mcc[0] <= c; mci[0] <= t[3:0];
        for (int k = 1; k <= MC; k++) begin mcc[k] <= mcc[k-1]; mci[k] <= mci[k-1]; end
        fp  <= {fp[12:0], f_issue};
        fpl <= {fpl[12:0], f_j == EW'(HS - 1)};
        fpj[0] <= f_j; for (int k = 1; k < 14; k++) fpj[k] <= fpj[k-1];

        // scores: products and divisions
        if (sp[0])  begin mp_a <= 64'(s_acc);             mp_b <= {1'b0, qs}; end
`ifdef ATF_MUT_KSCALE
        if (sp[5])  begin mp_a <= $signed(mp_p[63:0]);    mp_b <= {1'b0, ks[KSD - SII]}; end
`else
        if (sp[5])  begin mp_a <= $signed(mp_p[63:0]);    mp_b <= {1'b0, ks[KSD]}; end
`endif
        if (sp[10]) begin mp_a <= $signed(mp_p[63:0]);    mp_b <= 33'(sc_small); end
        if (sp[17]) begin dp_n <= score_y; dp_d127 <= 1'b1; end
        if (sp[25]) begin dp_n <= dp_q;    dp_d127 <= !kv4; end
        if (sp[33]) begin
            stored <= stored + 1'b1;
            if ($signed(dp_q[31:0]) > smax) smax <= dp_q[31:0];
        end
        // softmax
        so_d <= 34'(smax) - 34'(so_s);                                       // >= 0
        so_e <= exp_rom[(so_d > 34'sd1024) ? 11'd1024 : 11'(so_d)];
        if (so[3]) total <= total + 32'(so_e);
        if (pm[1]) begin mp_a <= {24'd0, precip}; mp_b <= {17'd0, eb_q}; end
        if (pm[6] && pm_last[6]) pm_done <= 1'b1;
        // block peak
        v_prod <= v_scale * v_mul;
        if (vp[3] && vpc[3] == '0) sgn[vpi[3]] <= word_scale[31];
        if (vp[5])  begin dp_n <= v_prod; dp_d127 <= !kv4; end
        v_mag <= dp_q[63] ? 33'(-dp_q) : 33'(dp_q);
        if (vp[14] && 32'(vpc[14]) < NE && v_used && v_mag > peak) peak <= v_mag;
        // INT8 codes
        if (mc[0])  begin mp_a <= 64'(m_v); mp_b <= {1'b0, vrecip}; end
        // block result
        if (fp[0])  begin mp_a <= 64'(f_acc); mp_b <= peak; end
        if (fp[5])  begin dp_n <= rshift_rne($signed(mp_p[63:0]), 7'd15); dp_d127 <= 1'b1; end

        c <= last_c ? '0 : c + 1'b1;
        pm_issue <= pm_issue && pm_t != P;
        if (pm_issue) pm_t <= pm_t + 1'b1;

        case (state)
            IDLE: if (start) begin
                P <= pos; qs <= q_scale;
                for (int k = 0; k < HS; k++) qc[k] <= q_codes[k*8 +: 8];
                k_addr <= FA'(32'(layer) * MAX_SEQ * KV_HEADS + 32'(head));
                v_addr <= FA'(32'(layer) * MAX_SEQ * KV_HEADS + 32'(head) + DEPTH);
                m_addr <= FA'(32'(layer) * MAX_SEQ * KV_HEADS + 32'(head) + DEPTH);
                t <= '0; c <= '0; stored <= '0; smax <= 32'sh8000_0000; total <= '0; blk <= '0;
                issuing <= 1'b1; pm_done <= 1'b0; state <= SCORE;
            end
            SCORE: begin
                if (issuing && c == '0) begin raddr <= k_addr; k_addr <= k_addr + FA'(KV_HEADS); end
                if (issuing && last_c) begin
                    if (t == TW'(P)) issuing <= 1'b0; else t <= t + 1'b1;
                end
                if (sp[33] && stored == TW'(P)) begin t <= '0; issuing <= 1'b1; state <= SOFT; end
            end
            SOFT: begin
                if (issuing) begin
                    if (t == TW'(P)) issuing <= 1'b0; else t <= t + 1'b1;
                end
                if (so[3] && so_last[3]) begin
                    dv_num <= 40'(32767) << 24; dv_den <= 33'(total + 32'(so_e));
                    dv_rem <= '0; dv_q <= '0; div_i <= 6'd39; state <= SDIV;
                end
            end
            SDIV, PDIV: begin
                dv_rem <= dv_next; dv_q <= dv_qn; dv_num <= dv_num << 1; div_i <= div_i - 1'b1;
                if (div_i == 6'd0) begin
                    if (state == SDIV) begin
                        precip <= dv_qn + 40'(dv_up);
                        pm_issue <= 1'b1; pm_t <= '0;
                        t <= '0; c <= '0; issuing <= 1'b1; peak <= 33'd1;
                        bw <= (left > TW'(16)) ? TW'(16) : left;
                        state <= PEAK;
                    end else begin
                        vrecip <= 32'(dv_qn + 40'(dv_up));
                        state <= PWAIT;
                    end
                end
            end
            PEAK: begin
                if (issuing && c == '0) begin raddr <= v_addr; v_addr <= v_addr + FA'(KV_HEADS); end
                if (issuing && last_c) begin
                    if (t + 1'b1 == bw) issuing <= 1'b0; else t <= t + 1'b1;
                end
`ifdef ATF_MUT_DRAIN
                if (!issuing && vp[VP-1:1] == '0) state <= PDIV;
`else
                if (!issuing && vp == '0) state <= PDIV;       // the last element has been compared
`endif
                dv_num <= 40'(127) << 24; dv_den <= peak; dv_rem <= '0; dv_q <= '0; div_i <= 6'd39;
            end
            PWAIT: if (pm_done) begin t <= '0; c <= '0; issuing <= 1'b1; state <= MAC; end    // only waits if MAX_SEQ is large
            MAC: begin
                if (issuing && last_c) begin
                    if (t + 1'b1 == bw) issuing <= 1'b0; else t <= t + 1'b1;
                end
                if (TBL && mc[MB-4] && mcc[MB-4] == '0) begin raddr <= m_addr; m_addr <= m_addr + FA'(KV_HEADS); end
                if (mc[MLASTW] && mcl[MLASTW]) begin f_issue <= 1'b1; f_j <= '0; state <= FIN; end
            end
            FIN: begin
                if (f_issue) begin
                    if (f_j == EW'(HS - 1)) f_issue <= 1'b0; else f_j <= f_j + 1'b1;
                end
                if (fp[13]) begin
                    if (blk + bw > TW'(P)) begin                  // last block
                        out <= f_sum;
`ifdef ATF_MUT_OUT
                        out <= f_sum ^ 32'sd1;
`endif
                        out_valid <= 1'b1;
                        if (fpl[13]) begin done <= 1'b1; state <= IDLE; end
                    end else if (fpl[13]) begin
                        blk <= blk + TW'(16);
                        t <= '0; c <= '0; issuing <= 1'b1; peak <= 33'd1;
                        bw <= (left - TW'(16) > TW'(16)) ? TW'(16) : left - TW'(16);
                        state <= PEAK;
                    end
                end
            end
            default: state <= IDLE;
        endcase

        if (rst) begin
            state <= IDLE; issuing <= 1'b0; pm_issue <= 1'b0; f_issue <= 1'b0; out_valid <= 1'b0; done <= 1'b0;
`ifndef ATF_MUT_RESET
            sw <= '0; sp <= '0; so <= '0; pm <= '0; vp <= '0; mc <= '0; fp <= '0;
`endif
        end
    end
endmodule
