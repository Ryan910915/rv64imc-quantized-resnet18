///////////////////////////////////////////
// xqldmac.sv
//
// Purpose: Fused load and multiply-accumulate with a dedicated INT32 accumulator, acc
//          xqldmac imm(rs1), rs2   (custom-0, funct3 = 3, store format)
//              acc = acc + sum(i = 0..7) int8(mem64[rs1 + imm].byte[i]) * int8(rs2.byte[i])
//          xqacc rd, rs1           (custom-0, funct3 = 2, funct7 = 0, rs2 = x0)
//              rd = sign-extended acc;  acc = rs1[31:0]      (an atomic swap)
//
//          xqldmac is an ordinary doubleword load through Memory stage, including its exceptions: one that traps
//          never reaches Writeback, so acc is unchanged and the instruction can be restarted.  The loaded data is
//          multiplied and accumulated in Writeback.  acc is not in the register file, so no register file port is
//          used.  acc is architectural state: software that switches contexts saves and restores it with xqacc.
//
// SPDX-License-Identifier: Apache-2.0 WITH SHL-2.1
////////////////////////////////////////////////////////////////////////////////////////////////

module xqldmac (
  input  logic        clk, reset,
  input  logic        StallW, FlushW,
  input  logic        XldM, XqaccM,     // xqldmac, xqacc in Memory stage
  input  logic [63:0] PackedM,          // xqldmac rs2: eight packed signed bytes
  input  logic [31:0] NewAccM,          // xqacc rs1
  input  logic [63:0] ReadDataW,        // loaded data
  output logic [63:0] ResultM           // xqacc rd
);

  logic               XldW;
  logic        [63:0] PackedW;
  logic signed [15:0] ProdW [7:0];      // |product| <= 2^14
  logic signed [18:0] SumW;             // |sum| <= 2^17
  logic        [31:0] Acc, AccW, NextAcc;

  flopenrc #(1)  XldWReg   (clk, reset, FlushW, ~StallW, XldM, XldW);
  flopenr  #(64) PackedWReg(clk, reset, ~StallW & XldM, PackedM, PackedW);

  for (genvar i = 0; i < 8; i++) begin : lane
    assign ProdW[i] = $signed(ReadDataW[8*i +: 8]) * $signed(PackedW[8*i +: 8]);
  end
  assign SumW = ProdW[0] + ProdW[1] + ProdW[2] + ProdW[3] + ProdW[4] + ProdW[5] + ProdW[6] + ProdW[7];

  // Accumulator including the xqldmac now in Writeback, so that an xqacc right behind it needs no stall
  assign AccW    = XldW ? Acc + {{13{SumW[18]}}, SumW} : Acc;
  assign ResultM = {{32{AccW[31]}}, AccW};

  // Update once, as Writeback advances.  The xqacc in Memory is younger than the xqldmac in Writeback, and is
  // discarded if it traps.
  assign NextAcc = (XqaccM & ~FlushW) ? NewAccM : AccW;
  flopenr #(32) AccReg(clk, reset, ~StallW, NextAcc, Acc);
endmodule
