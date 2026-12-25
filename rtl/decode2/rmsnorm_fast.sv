// RMSNorm with the ports, parameters and results of rmsnorm.sv, three cycles per element instead of about 57.
//
// One pipelined 64x33 multiplier does every product:
//   capture    x*x, one per beat
//   mean       ss * recip_d and q0 * D, each in two 32-bit halves so that no input can overflow the signed operands
//   elements   x*recip, *gamma, *mult: three products per element. An element comes back for its next product after
//              seven cycles, and 0, 7, 14 differ modulo 3, so a new element can start every third cycle.
// The square root (47 cycles) and the reciprocal (55 cycles) are unchanged: they run once per vector.
module rmsnorm_fast
    import decode_pkg::*;
#(
    parameter int MAX_D = 512
) (
    input  logic               clk,
    input  logic               rst,
    input  logic [32:0]        recip_d,
    input  logic [4:0]         gfb,
    input  logic [31:0]        mult,
    input  logic [6:0]         shift,
    input  logic signed [63:0] eps,
    input  logic               in_valid,
    input  logic               in_last,
    input  logic signed [31:0] x_in,
    input  logic [15:0]        gamma_in,
    input  logic               gamma_keep,      // 1: use the previous vector's weights and ignore gamma_in
    output logic               in_ready,
    output logic               out_valid,
    output logic signed [31:0] out,
    output logic               done
);
    localparam int AW = $clog2(MAX_D);

    typedef enum logic [3:0] {
        CAP, FLUSH, HALF_LO, HALF_HI, HALF_WAIT, HALF_TOP, MEAN_Q0, MEAN_R0, MEAN_FIX, MEAN_EPS, SQRT, RECIP, ELEM, FIN
    } state_t;
    state_t state;

    (* ram_style = "distributed" *) logic signed [31:0] xmem [MAX_D];
    (* ram_style = "distributed" *) logic [15:0]        gmem [MAX_D];
    logic [AW:0]        count, idx, sent;
    logic signed [63:0] ss;
    logic [63:0]        ss_mag, q0, qf;
    logic signed [79:0] r0;
    logic               ss_neg;

    // the multiplier: operands registered here, product four cycles after they are visible
    logic               mv;
    logic [3:0]         mvq;
    logic signed [63:0] ma;
    logic signed [32:0] mb;
    logic signed [96:0] mp;
    logic               unused_v;
    mul_pipe mul (.clk, .in_valid(mv), .a(ma), .b(mb), .out_valid(unused_v), .p(mp));

    // 64x33 unsigned product from two halves, for the mean
    logic               second;            // 0: ss_mag * recip_d, 1: q0 * count
    logic               got_lo;
    logic [96:0]        acc;
    wire  [63:0]        half_a = second ? q0 : ss_mag;
    wire  [32:0]        half_b = second ? 33'(count) : recip_d;

    logic [93:0]        sq_n;
    logic [50:0]        sq_rem;
    logic [46:0]        root;
    logic [5:0]         sq_i;
    logic [55:0]        dv_rem;
    logic [54:0]        recip;
    logic [5:0]         dv_i;

    assign in_ready = (state == CAP);

    wire [50:0] sq_cur   = {sq_rem[48:0], sq_n[93:92]};
    wire [50:0] sq_trial = {2'b00, root, 2'b01};
    wire        sq_ge    = sq_cur >= sq_trial;
    wire [46:0] root_eff = (root == 0) ? 47'd1 : root;
    wire [55:0] dv_cur   = {dv_rem[54:0], (dv_i == 6'd54)};
    wire        dv_ge    = dv_cur >= 56'(root_eff);
    wire [55:0] dv_next  = dv_ge ? dv_cur - 56'(root_eff) : dv_cur;

    // element pipeline: ev[k] marks an element k cycles after its x was read
    localparam int LOOP = 7;
    logic [3*LOOP:0]    ev;
    logic [1:0]         slot;
    logic               launch;
    logic signed [31:0] xq;
    logic [15:0]        gq [LOOP + 1];
    logic signed [63:0] ry;
`ifdef RMSF_MUT_SHIFT_SLOT
    wire [6:0] rs = ev[5] ? 7'(gfb) : ev[12] ? 7'd24 : shift;
`else
    wire [6:0] rs = ev[5] ? 7'd24 : ev[12] ? 7'(gfb) : shift;
`endif
    rne_pipe rne (.clk, .x($signed(mp[63:0])), .s(rs), .y(ry));

    always_ff @(posedge clk) begin
        xq    <= xmem[idx[AW-1:0]];
        gq[0] <= gmem[idx[AW-1:0]];
        for (int k = 1; k <= LOOP; k++) gq[k] <= gq[k-1];
    end
    assign launch = (state == ELEM) && slot == 2'd0 && idx != count;

    always_ff @(posedge clk) begin
        done <= 1'b0; out_valid <= 1'b0; mv <= 1'b0;
        mvq <= {mvq[2:0], mv};
        ev  <= {ev[3*LOOP-1:0], launch};
        if (rst) begin
            state <= CAP; count <= '0; ss <= '0; mvq <= '0; ev <= '0;
        end else begin
            if (mvq[3] && (state == CAP || state == FLUSH)) ss <= ss + mp[63:0];
            case (state)
                CAP: if (in_valid) begin
                    xmem[count[AW-1:0]] <= x_in;
`ifdef RMSF_MUT_KEEP
                    gmem[count[AW-1:0]] <= gamma_in;
`else
                    if (!gamma_keep) gmem[count[AW-1:0]] <= gamma_in;
`endif
                    count <= count + 1'b1;
                    ma <= 64'(x_in); mb <= 33'(x_in); mv <= 1'b1;
                    if (in_last) state <= FLUSH;
                end
`ifdef RMSF_MUT_FLUSH
                FLUSH: if (!mv && mvq[2:0] == '0) begin
`else
                FLUSH: if (!mv && mvq == '0) begin       // the last square has been added
`endif
                    ss_neg <= ss[63];
                    ss_mag <= ss[63] ? 64'(-ss) : 64'(ss);
                    second <= 1'b0; state <= HALF_LO;
                end
                HALF_LO: begin ma <= {32'd0, half_a[31:0]};  mb <= {1'b0, half_b[31:0]}; mv <= 1'b1; got_lo <= 1'b0; state <= HALF_HI; end
                HALF_HI: begin ma <= {32'd0, half_a[63:32]}; mb <= {1'b0, half_b[31:0]}; mv <= 1'b1; state <= HALF_WAIT; end
                HALF_WAIT: if (mvq[3]) begin
                    got_lo <= 1'b1;
                    if (!got_lo) acc <= mp;
                    else begin acc <= acc + {mp[64:0], 32'd0}; state <= HALF_TOP; end
                end
                HALF_TOP: begin                              // bit 32 of the reciprocal: only set for D = 1
                    if (half_b[32]) acc <= acc + {1'b0, half_a, 32'd0};
                    state <= state_t'(second ? MEAN_R0 : MEAN_Q0);
                end
                MEAN_Q0: begin q0 <= div_const_q0_from_prod(ss_mag, acc); second <= 1'b1; state <= HALF_LO; end
                MEAN_R0: begin r0 <= $signed({16'd0, ss_mag}) - $signed(acc[79:0]); state <= MEAN_FIX; end
                MEAN_FIX: begin
                    qf <= div_const_fix_resid(ss_mag > 64'h8000_0000, q0, r0, 10'(count));
                    state <= MEAN_EPS;
                end
                MEAN_EPS: begin
`ifdef RMSF_MUT_MEAN_SIGN
                    sq_n  <= {qf + eps, 30'd0};
`else
                    sq_n  <= {(ss_neg ? -qf : qf) + eps, 30'd0};
`endif
                    sq_rem <= '0; root <= '0; sq_i <= 6'd0;
                    state <= SQRT;
                end
                SQRT: begin
                    sq_rem <= sq_ge ? sq_cur - sq_trial : sq_cur;
                    root   <= {root[45:0], sq_ge};
                    sq_n   <= sq_n << 2;
                    sq_i   <= sq_i + 1'b1;
                    if (sq_i == 6'd46) begin
                        state <= RECIP; dv_rem <= '0; recip <= '0; dv_i <= 6'd54;
                    end
                end
                RECIP: begin
                    dv_rem <= dv_next;
                    recip  <= {recip[53:0], dv_ge};
                    dv_i   <= dv_i - 1'b1;
                    if (dv_i == 6'd0) begin
                        recip <= {recip[53:0], dv_ge} + 55'(({dv_next, 1'b0} > {1'b0, 56'(root_eff)}) ||
                                 (({dv_next, 1'b0} == {1'b0, 56'(root_eff)}) && dv_ge));
                        state <= ELEM; idx <= '0; sent <= '0; slot <= 2'd0;
                    end
                end
                ELEM: begin
                    slot <= (slot == 2'd2) ? 2'd0 : slot + 1'b1;
                    if (launch) idx <= idx + 1'b1;
                    // at most one of these is active in any cycle
                    if (ev[0])      begin ma <= 64'(recip); mb <= 33'(xq); end
                    if (ev[LOOP])   begin
                        ma <= ry;
`ifdef RMSF_MUT_GAMMA_LAG
                        mb <= 33'(gq[LOOP-3]);
`else
                        mb <= 33'(gq[LOOP]);
`endif
                    end
                    if (ev[2*LOOP]) begin ma <= ry; mb <= {1'b0, mult}; end
                    if (ev[3*LOOP]) begin
                        out <= ry[31:0]; out_valid <= 1'b1;
                        sent <= sent + 1'b1;
`ifdef RMSF_MUT_LAST
                        if (sent + 2'd2 == count) state <= FIN;
`else
                        if (sent + 1'b1 == count) state <= FIN;
`endif
                    end
                end
                FIN: begin state <= CAP; count <= '0; ss <= '0; done <= 1'b1; end
                default: state <= CAP;
            endcase
        end
    end
endmodule
