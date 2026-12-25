module pair #(
    parameter int ROPE_DEPTH = 2048, parameter ROPE_CS = "rtl/decode/luts/rope_cs_q15_h8.mem"
) (
    input  logic         clk [2], rst [2], op_start [2], in_valid [2],
    input  logic [1:0]   op [2],
    input  logic [15:0]  rope_base [2],
    input  logic [5:0]   rope_half [2],
    input  logic [31:0]  silu_mult [2], swiglu_mult [2], m [2],
    input  logic [6:0]   silu_shift [2], swiglu_shift [2], sh [2],
    input  logic signed [31:0] a [2], b [2],
    output logic         in_ready [2], out_valid [2],
    output logic signed [31:0] out0 [2], out1 [2],
    output logic [31:0]  p_depth
);
    assign p_depth = ROPE_DEPTH;
    `define PORTS(i) .clk(clk[i]), .rst(rst[i]), .op(op[i]), .op_start(op_start[i]), .rope_base(rope_base[i]), .rope_half(rope_half[i]), \
        .silu_mult(silu_mult[i]), .silu_shift(silu_shift[i]), .swiglu_mult(swiglu_mult[i]), .swiglu_shift(swiglu_shift[i]), \
        .in_valid(in_valid[i]), .a(a[i]), .b(b[i]), .m(m[i]), .sh(sh[i]), .in_ready(in_ready[i]), .out_valid(out_valid[i]), \
        .out0(out0[i]), .out1(out1[i])
    vec_alu      #(.ROPE_DEPTH(ROPE_DEPTH), .ROPE_CS(ROPE_CS)) original (`PORTS(0));
    vec_alu_fast #(.ROPE_DEPTH(ROPE_DEPTH), .ROPE_CS(ROPE_CS)) fast (`PORTS(1));
endmodule
