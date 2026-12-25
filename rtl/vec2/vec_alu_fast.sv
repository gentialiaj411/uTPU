// Element-wise decode ops with the ports, parameters and results of rtl/decode/vec_alu.sv.
//
//                cycles until the result      a new input every
//                original   here              original   here
//   ROPE            14        8                  14        8
//   SWIGLU          19       13                  19        5
//   ADD              2        2                   2        2
//   MULSHIFT         5        4                   5        4
//
// SwiGLU is a pipeline around the 33x33 multiplier. An element uses it 0, 6, 8 and 9 cycles after it was accepted. Those
// differ modulo 5, so a new element fits every fifth cycle. h1 * sigmoid has its own 32x17 multiplier, because a fifth
// use of the shared one would add three cycles to every element, and a caller that waits for each result would pay that.
//
// in_ready is high when an input is accepted in this cycle. As before, inputs offered while it is low are ignored.
// While SwiGLU elements are in flight only more SwiGLU is accepted, so in_ready also looks at op.
// silu_mult, silu_shift, swiglu_mult and swiglu_shift must not change while SwiGLU elements are in flight.
module vec_alu_fast
    import decode_pkg::*;
#(
    parameter int    ROPE_DEPTH = 2048,
    parameter ROPE_CS    = "rtl/decode/luts/rope_cs_q15_h8.mem",
    parameter SIGMOID    = "rtl/decode/luts/sigmoid_q15.mem"
) (
    input  logic               clk,
    input  logic               rst,
    input  logic [1:0]         op,
    input  logic               op_start,
    input  logic [15:0]        rope_base,
    input  logic [5:0]         rope_half,
    input  logic [31:0]        silu_mult,
    input  logic [6:0]         silu_shift,
    input  logic [31:0]        swiglu_mult,
    input  logic [6:0]         swiglu_shift,
    input  logic               in_valid,
    input  logic signed [31:0] a,
    input  logic signed [31:0] b,
    input  logic [31:0]        m,
    input  logic [6:0]         sh,
    output logic               in_ready,
    output logic               out_valid,
    output logic signed [31:0] out0,
    output logic signed [31:0] out1
);
    localparam logic [1:0] OP_ROPE = 2'd0, OP_SWIGLU = 2'd1, OP_ADD = 2'd2, OP_MULSHIFT = 2'd3;
    localparam int RW = $clog2(ROPE_DEPTH);

    logic [31:0]        rope_rom [ROPE_DEPTH];
    (* rom_style = "distributed" *) logic [15:0] sig_rom [1025];
    initial begin
        $readmemh(ROPE_CS, rope_rom);
        $readmemh(SIGMOID, sig_rom);
    end

    // rv, gv, mv, av: one token per element in flight. Bit k is set k cycles after the element was accepted.
    logic [7:1]         rv;            // ROPE
    logic [12:1]        gv;            // SWIGLU
    logic [3:1]         mv;            // MULSHIFT
    logic               av;            // ADD
    wire idle = (rv == '0) && (gv == '0) && (mv == '0) && !av;
    // Two elements 1, 2, 3, 6, 8 or 9 cycles apart would meet at the multiplier. 4 apart would work, but then the one after
    // that has to wait longer, and the average is worse than an even 5.
`ifdef VAF_MUT_MEET
    wire meet = |gv[4:1] || gv[8] || gv[9];
`else
    wire meet = |gv[4:1] || gv[6] || gv[8] || gv[9];
`endif
    assign in_ready = idle || (gv != '0 && !meet && op == OP_SWIGLU);
    wire take = in_valid && in_ready;

    logic signed [31:0] a_r, b_r, b_6;
    logic [6:0]         sh_r;
    logic [5:0]         pair_i;
    logic signed [15:0] c_r, s_r;

    // shared multiplier
    logic signed [32:0] ma, mb;
    logic signed [65:0] prod;
    always_ff @(posedge clk) prod <= ma * mb;
    wire signed [63:0] p = prod[63:0];

    logic signed [63:0] idx_r, t0, t2, wide, turn0, turn1;
    logic [31:0]        hi_r;
    logic [15:0]        sig_q;
    logic signed [31:0] sg_a;
    logic signed [16:0] sg_b;
    logic signed [48:0] sg_p;
    always_ff @(posedge clk) sg_p <= sg_a * sg_b;
    wire signed [63:0] silu     = rshift_rne(64'(sg_p), 7'd15);
    wire [63:0]        sw_small = 64'(rshift_rne(64'(swiglu_mult), 7'd16));
    wire signed [63:0] shifted  = rshift_rne(wide, mv[3] ? sh_r : swiglu_shift - 7'd16);

    always_ff @(posedge clk) begin
        out_valid <= 1'b0;
        rv <= {rv[6:1], 1'b0}; gv <= {gv[11:1], 1'b0}; mv <= {mv[2:1], 1'b0}; av <= 1'b0;
        if (rst) begin
            rv <= '0; gv <= '0; mv <= '0; av <= 1'b0; pair_i <= '0;
        end else begin
            if (op_start) pair_i <= '0;
            if (take) begin
                a_r <= a; b_r <= b; sh_r <= sh;
                {c_r, s_r} <= rope_rom[RW'(rope_base + 16'(pair_i))];
                ma <= 33'(a); mb <= {1'b0, (op == OP_SWIGLU) ? silu_mult : m};
                case (op)
                    OP_ROPE: begin
                        rv[1] <= 1'b1;
                        pair_i <= (pair_i + 1'b1 == rope_half) ? '0 : pair_i + 1'b1;
                    end
                    OP_SWIGLU:   gv[1] <= 1'b1;
                    OP_ADD:      av <= 1'b1;
                    default:     mv[1] <= 1'b1;
                endcase
            end

            // ---- ROPE: a*c, b*s, a*s, b*c in consecutive cycles ----
            if (rv[1]) begin ma <= 33'(a_r); mb <= 33'(c_r); end
            if (rv[2]) begin ma <= 33'(b_r); mb <= 33'(s_r); end
            if (rv[3]) begin ma <= 33'(a_r); mb <= 33'(s_r); t0 <= p; end
            if (rv[4]) begin ma <= 33'(b_r); mb <= 33'(c_r); turn0 <= t0 - p; end
            if (rv[5]) t0 <= p;
            if (rv[6]) turn1 <= t0 + p;

            // ---- SWIGLU ----
            if (gv[2]) idx_r <= rshift_rne(p, silu_shift);
            if (gv[3]) sig_q <= sig_rom[(idx_r < -64'sd512 || idx_r > 64'sd512) ? 11'd0 : 11'(idx_r + 64'sd512)];
            if (gv[4]) begin
                sg_a <= a_r;
                sg_b <= (idx_r < -64'sd512) ? 17'sd0 : (idx_r > 64'sd512) ? 17'sd32767 : {1'b0, sig_q};
                b_6  <= b_r;                                     // the next element replaces b_r one cycle later
            end
`ifdef VAF_MUT_H3
            if (gv[6]) begin ma <= 33'($signed(silu[31:0])); mb <= 33'(b_r); end
`else
            if (gv[6]) begin ma <= 33'($signed(silu[31:0])); mb <= 33'(b_6); end
`endif
`ifdef VAF_MUT_LO_SIGN
            if (gv[8]) begin ma <= 33'($signed(p[31:0])); mb <= 33'(sw_small); hi_r <= p[63:32]; end
`else
            if (gv[8]) begin ma <= {1'b0, p[31:0]}; mb <= 33'(sw_small); hi_r <= p[63:32]; end
`endif
            if (gv[9]) begin ma <= 33'($signed(hi_r)); mb <= 33'(sw_small); end
            if (gv[10]) t2 <= p;
`ifdef VAF_MUT_WRAP
            if (gv[11]) wide <= t2 + 64'($signed(p[30:0]) <<< 32);
`else
            if (gv[11]) wide <= t2 + (p <<< 32);                 // low 64 bits, like the original
`endif

            // ---- MULSHIFT ----
            if (mv[2]) wide <= p;

            // ---- results ----
            if (rv[7]) begin
                out0 <= 32'(rshift_rne(turn0, 7'd15)); out1 <= 32'(rshift_rne(turn1, 7'd15)); out_valid <= 1'b1;
            end
            if (gv[12] || mv[3]) begin out0 <= shifted[31:0]; out_valid <= 1'b1; end
            if (av) begin out0 <= a_r + b_r; out_valid <= 1'b1; end
        end
    end
endmodule
