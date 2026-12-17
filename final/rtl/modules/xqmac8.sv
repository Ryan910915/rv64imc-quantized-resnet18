///////////////////////////////////////////
// xqmac8.sv
//
// Purpose: Custom instruction xqmac8 rd, rs1, rs2 (custom-0, funct3 = 0, funct7 = 0)
//          rd = rd + sum(i = 0..7) int8(rs1.byte[i]) * int8(rs2.byte[i])
//          Execute stage: eight products and their sum.  Memory stage: accumulate.
//
// SPDX-License-Identifier: Apache-2.0 WITH SHL-2.1
////////////////////////////////////////////////////////////////////////////////////////////////

module xqmac8 (
  input  logic        clk, reset,
  input  logic        StallM, FlushM,
  input  logic [63:0] SrcAE, SrcBE,     // eight packed signed bytes each
  input  logic [63:0] AccE,             // accumulator (old value of rd)
  output logic [63:0] ResultM
);

  logic signed [15:0] ProdE [7:0];      // |product| <= 2^14
  logic signed [18:0] SumE, SumM;       // |sum| <= 2^17
  logic        [63:0] AccM;

  for (genvar i = 0; i < 8; i++) begin : lane
    assign ProdE[i] = $signed(SrcAE[8*i +: 8]) * $signed(SrcBE[8*i +: 8]);
  end
  assign SumE = ProdE[0] + ProdE[1] + ProdE[2] + ProdE[3] + ProdE[4] + ProdE[5] + ProdE[6] + ProdE[7];

  flopenrc #(19) SumMReg(clk, reset, FlushM, ~StallM, SumE, SumM);
  flopenrc #(64) AccMReg(clk, reset, FlushM, ~StallM, AccE, AccM);

  assign ResultM = AccM + {{45{SumM[18]}}, SumM};
endmodule
