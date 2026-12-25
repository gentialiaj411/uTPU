// decode_pkg::rshift_rne(x, s) in two registered stages plus an adder: y belongs to the x and s of two cycles earlier.
// Same result for every x and s, including s > 63, where the original function's masks overflow: s = 64 rounds against
// 2^63, and s > 64 gives sign(x). One barrel shifter and one 64-bit adder instead of two of each.
module rne_pipe (
    input  logic               clk,
    input  logic signed [63:0] x,
    input  logic [6:0]         s,
    output logic signed [63:0] y
);
    logic        neg1, neg2, inc2;
    logic [63:0] mag1, q2;
    logic [6:0]  s1;

    wire [64:0] t      = {mag1, 1'b0} >> s1;          // t[0] is the bit just below the result
    wire [63:0] below  = (s1 == 0) ? 64'd0 : (s1 > 7'd64) ? '1 : ((64'd1 << (s1 - 7'd1)) - 64'd1);
    wire        sticky = |(mag1 & below);
    wire        half   = (s1 > 7'd64) || t[0];

    always_ff @(posedge clk) begin
        neg1 <= x[63]; mag1 <= x[63] ? 64'(-x) : 64'(x); s1 <= s;
        neg2 <= neg1;  q2 <= t[64:1];
`ifdef RNE_MUT_TIES_UP
        inc2 <= half;
`else
        inc2 <= half && (sticky || t[1]);
`endif
    end
    // -(q + inc) == ~q + !inc
    assign y = $signed((neg2 ? ~q2 : q2) + 64'(neg2 ^ inc2));
endmodule
