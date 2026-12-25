// Original (index 0) and fast (index 1) attention, each with its own clock and inputs, so each can run at its own pace.
module pair #(
    parameter int LAYERS = 5, MAX_SEQ = 64, KV_HEADS = 4, HS = 8, CB = 8, LANES = 8, SB = 24
) (
    input  logic         clk [2], rst [2], kv4 [2], kv_we [2], kv_is_v [2], start [2], err_clear [2],
    input  logic [31:0]  score_mult [2], kv_scale [2], q_scale [2],
    input  logic [6:0]   score_shift [2],
    input  logic [7:0]   kv_layer [2], kv_pos [2], kv_head [2], layer [2], head [2], pos [2],
    input  logic [383:0] kv_codes [2], q_codes [2],
    output logic         busy [2], out_valid [2], done [2], kv_scale_err [2],
    output logic signed [31:0] out [2],
    output logic [31:0]  p_layers, p_seq, p_heads, p_hs, p_cb
);
    assign p_layers = LAYERS; assign p_seq = MAX_SEQ; assign p_heads = KV_HEADS; assign p_hs = HS; assign p_cb = CB;
    localparam int L = $clog2(LAYERS), S = $clog2(MAX_SEQ), H = $clog2(KV_HEADS);
    `define PORTS(i) .clk(clk[i]), .rst(rst[i]), .score_mult(score_mult[i]), .score_shift(score_shift[i]), .kv4(kv4[i]), \
        .kv_we(kv_we[i]), .kv_is_v(kv_is_v[i]), .kv_layer(kv_layer[i][L-1:0]), .kv_pos(kv_pos[i][S-1:0]), .kv_head(kv_head[i][H-1:0]), \
        .kv_codes(kv_codes[i][HS*8-1:0]), .kv_scale(kv_scale[i]), .start(start[i]), .layer(layer[i][L-1:0]), .head(head[i][H-1:0]), \
        .pos(pos[i][S-1:0]), .q_codes(q_codes[i][HS*8-1:0]), .q_scale(q_scale[i]), .busy(busy[i]), .out_valid(out_valid[i]), \
        .out(out[i]), .done(done[i]), .err_clear(err_clear[i]), .kv_scale_err(kv_scale_err[i])
    attention      #(.LAYERS(LAYERS), .MAX_SEQ(MAX_SEQ), .KV_HEADS(KV_HEADS), .HS(HS), .CB(CB), .LANES(LANES), .SB(SB)) original (`PORTS(0));
    attention_fast #(.LAYERS(LAYERS), .MAX_SEQ(MAX_SEQ), .KV_HEADS(KV_HEADS), .HS(HS), .CB(CB), .LANES(LANES), .SB(SB)) fast (`PORTS(1));
endmodule
