module pair #(parameter int MAX_D = 512) (
    input  logic         clk [2], rst [2], in_valid [2], in_last [2],
    input  logic [32:0]  recip_d [2],
    input  logic [4:0]   gfb [2],
    input  logic [31:0]  mult [2],
    input  logic [6:0]   shift [2],
    input  logic signed [63:0] eps [2],
    input  logic signed [31:0] x_in [2],
    input  logic [15:0]  gamma_in [2],
    input  logic         gamma_keep [2],
    output logic         in_ready [2], out_valid [2], done [2],
    output logic signed [31:0] out [2],
    output logic [31:0]  p_max_d
);
    assign p_max_d = MAX_D;
    `define PORTS(i) .clk(clk[i]), .rst(rst[i]), .recip_d(recip_d[i]), .gfb(gfb[i]), .mult(mult[i]), .shift(shift[i]), .eps(eps[i]), \
        .in_valid(in_valid[i]), .in_last(in_last[i]), .x_in(x_in[i]), .gamma_in(gamma_in[i]), .gamma_keep(gamma_keep[i]), .in_ready(in_ready[i]), \
        .out_valid(out_valid[i]), .out(out[i]), .done(done[i])
    rmsnorm      #(.MAX_D(MAX_D)) original (`PORTS(0));
    rmsnorm_fast #(.MAX_D(MAX_D)) fast (`PORTS(1));
endmodule
