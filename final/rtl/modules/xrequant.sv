///////////////////////////////////////////
// xrequant.sv
//
// Purpose: Custom instruction xrequant rd, rs1, rs2 (custom-0, funct3 = 1, funct7 = 0)
//          rs1[31:0] = INT32 accumulator
//          rs2       = {act_max[7:0], act_min[7:0], zero_point[7:0], shift[7:0], multiplier[31:0]}, all signed
//          rd        = clamp(round(acc * 2^left * multiplier / 2^31) / 2^right + zero_point, act_min, act_max)
//          where left = max(shift, 0) and right = max(-shift, 0), with the two-stage rounding of nn_requantize().
//          Defined for -31 <= shift <= 31 when acc * 2^left fits in INT32.
//          Execute stage: shift and multiply.  Memory stage: round, shift, add zero point, clamp.
//
// SPDX-License-Identifier: Apache-2.0 WITH SHL-2.1
////////////////////////////////////////////////////////////////////////////////////////////////

module xrequant (
  input  logic        clk, reset,
  input  logic        StallM, FlushM,
  input  logic [31:0] AccE,
  input  logic [63:0] ParamE,
  output logic [63:0] ResultM
);

  // Execute stage
  logic        [4:0]  LeftE, RightE;
  logic signed [31:0] ShiftedE, MultE;
  logic signed [63:0] ProdE, ProdM;

  assign LeftE    = ParamE[39] ? 5'd0 : ParamE[36:32];
  assign RightE   = ParamE[39] ? (5'd0 - ParamE[36:32]) : 5'd0;
  assign ShiftedE = AccE << LeftE;
  assign MultE    = ParamE[31:0];
  assign ProdE    = ShiftedE * MultE;

  // Memory stage
  logic        [4:0]  RightM;
  logic signed [7:0]  ZpM, MinM, MaxM;
  logic        [63:0] NudgedM;
  logic signed [31:0] HighM;
  logic               RightNonzeroM;
  logic signed [33:0] RoundM, HalfM, ScaledM, OffsetM;

  flopenrc #(64) ProdMReg (clk, reset, FlushM, ~StallM, ProdE, ProdM);
  flopenrc #(5)  RightMReg(clk, reset, FlushM, ~StallM, RightE, RightM);
  flopenrc #(24) ParamMReg(clk, reset, FlushM, ~StallM, ParamE[63:40], {MaxM, MinM, ZpM});

  // round(product / 2^31): adding 2^30 and shifting arithmetically matches the sign-dependent nudge
  // and truncating division of the software reference for every product
  assign NudgedM = ProdM + 64'h0000_0000_4000_0000;
  assign HighM   = NudgedM[62:31];

  // rounding right shift, ties away from zero: add half, less one if negative
  assign RightNonzeroM = |RightM;
  assign HalfM   = (34'sd1 << RightM) >> 1;             // 2^(right-1), or 0 if right = 0
  assign RoundM  = {{2{HighM[31]}}, HighM} + HalfM - {33'b0, HighM[31] & RightNonzeroM};
  assign ScaledM = RoundM >>> RightM;
  assign OffsetM = ScaledM + {{26{ZpM[7]}}, ZpM};

  always_comb
    if      (OffsetM < $signed({{26{MinM[7]}}, MinM})) ResultM = {{56{MinM[7]}}, MinM};
    else if (OffsetM > $signed({{26{MaxM[7]}}, MaxM})) ResultM = {{56{MaxM[7]}}, MaxM};
    else                                               ResultM = {{56{OffsetM[7]}}, OffsetM[7:0]};
endmodule
