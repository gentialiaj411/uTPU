// Scratch memory for the intermediate vectors: one write port, one read port, data one cycle after the address.
// Reading a word in the cycle it is written returns the old value.
//
// Built from explicit banks of 1,024 words, one 36 Kbit block RAM each at 32 bits. The last bank is trimmed to a power of two and
// takes half a block if 512 words are enough. Without this, Vivado rounds the whole depth up to a power of two (the KV cache in
// attention.sv is cut up for the same reason). The bank is chosen after the RAM's output register, so banking costs no cycle.
module scratch_ram #(
    parameter int DEPTH = 1824,
    parameter int WIDTH = 32
) (
    input  logic                     clk,
    input  logic                     we,
    input  logic [$clog2(DEPTH)-1:0] waddr,
    input  logic [WIDTH-1:0]         wdata,
    input  logic [$clog2(DEPTH)-1:0] raddr,
    output logic [WIDTH-1:0]         rdata
);
    localparam int BD  = 1024;
    localparam int NF  = DEPTH / BD;                     // full banks
    localparam int REM = DEPTH % BD;
    localparam int NB  = NF + (REM != 0 ? 1 : 0);
    logic [WIDTH-1:0] bq [NB];
    logic [21:0]      bank_r;                            // which bank the word on bq came from
    always_ff @(posedge clk) bank_r <= 22'(32'(raddr) >> 10);
    for (genvar b = 0; b < NB; b++) begin : g_b
        localparam int DB  = (b < NF) ? BD : (REM <= 2) ? 2 : (1 << $clog2(REM));
        localparam int DAW = $clog2(DB);
        (* ram_style = "block" *) logic [WIDTH-1:0] mem [DB];
        always_ff @(posedge clk) begin
            bq[b] <= mem[DAW'(raddr)];
            if (we && (32'(waddr) >> 10) == b) mem[DAW'(waddr)] <= wdata;
        end
    end
    assign rdata = bq[bank_r];
endmodule
