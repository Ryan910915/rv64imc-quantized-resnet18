# Design: custom instructions on CV-Wally (final stage)

This document describes the custom instructions, how they are implemented in the CV-Wally RTL, and the software
they run with. Results are in [EXPERIMENTS.md](EXPERIMENTS.md).

## 1. Configurations

All configurations run the same W8A8 ResNet-18 (INT8 activations, INT8 channel-wise weights, INT32 accumulation).

| Name | Hardware | Software |
|---|---|---|
| **B0** | Stock RV64IMC Wally | Midterm baseline code (`baseline/`) |
| **B1** | Stock RV64IMC Wally | Optimized kernels, no custom instructions |
| **X1** | B1 hardware + XQMAC8 | B1 kernels using XQMAC8 |
| **X2** | X1 + XREQUANT | X1 kernels using XREQUANT |
| **X3** | X2 + Fused Load + MAC (XQLDMAC, XQACC) | X2 kernels using XQLDMAC |

B1 has the same hardware as B0, so speedups of the custom instructions are reported against B1: comparing with B0
would count the software optimization as a hardware gain.

## 2. Instruction set

All four instructions use the custom-0 major opcode (`0001011`, 0x0B). The 64-bit registers hold eight signed
bytes, byte i in bits 8i+7..8i. Every product of two INT8 values fits in 15 bits and a sum of eight fits in 19 bits.

| Instruction | Format | funct3 | funct7 | Operation |
|---|---|---|---|---|
| `xqmac8 rd, rs1, rs2` | R | 000 | 0000000 | rd = rd + Σ(i=0..7) int8(rs1.byte[i]) × int8(rs2.byte[i]) |
| `xrequant rd, rs1, rs2` | R | 001 | 0000000 | rd = requantize(rs1[31:0]) with the parameters in rs2 (below) |
| `xqacc rd, rs1` | R, rs2 = x0 | 010 | 0000000 | rd = sign-extended acc; acc = rs1[31:0] (one atomic swap) |
| `xqldmac imm(rs1), rs2` | S | 011 | – | acc = acc + Σ(i=0..7) int8(mem64[rs1+imm].byte[i]) × int8(rs2.byte[i]) |

### XQMAC8

The sum of the eight products is sign-extended and added to the full 64-bit rd. Reading rd as a source makes
XQMAC8 the only instruction with three register operands.

### XREQUANT

rs2 packs all requantization parameters, each signed: multiplier in bits 31..0, shift in 39..32, zero point in
47..40, act_min in 55..48 and act_max in 63..56. With left = max(shift, 0) and right = max(−shift, 0):

1. p = (acc × 2^left) × multiplier, a 64-bit product
2. high = round(p / 2^31), computed as (p + 2^30) >>> 31
3. scaled = high / 2^right, rounded half away from zero: (high + 2^(right−1) − (high < 0)) >>> right
4. rd = clamp(scaled + zero point, act_min, act_max), sign-extended

This matches the two-stage rounding of the software reference `nn_requantize()` (TFLite's
MultiplyByQuantizedMultiplier). The shorter rounding formulas in steps 2 and 3 were checked against the reference on
about 195 million random inputs with no mismatch. The result is defined for −31 ≤ shift ≤ 31 when acc × 2^left
fits in INT32.

### Fused Load + MAC: XQLDMAC and XQACC

XQLDMAC loads one 8-byte doubleword of weights and multiply-accumulates it with eight activations in rs2 into a
dedicated 32-bit accumulator, `acc`. XQACC reads the accumulator into rd and sets it to a new value in the same
instruction, so one XQACC both ends one dot product and starts the next.

Architectural semantics:

- **Memory access**: XQLDMAC is an ordinary doubleword load. The address must be 8-byte aligned; a misaligned
  address or an access fault raises the same exception as `ld`.
- **Exceptions and interrupts**: the multiply-accumulate happens in Writeback, after the data returns. An
  instruction that traps never reaches Writeback, so `acc` is unchanged and the instruction can simply be restarted
  after the handler returns. An XQACC that traps does not change `acc` either.
- **Overflow**: `acc` wraps modulo 2^32, like INT32 accumulation in the reference.
- **State**: `acc` is architectural state, reset to 0. Software that switches contexts saves and restores it with
  XQACC (save: `xqacc t0, x0`; restore: `xqacc x0, t0`).
- **Ordering**: an XQACC right after an XQLDMAC sees that XQLDMAC's product, with no stall.

## 3. Microarchitecture

CV-Wally is a 5-stage in-order pipeline (Fetch, Decode, Execute, Memory, Writeback). Our configuration `rv64imc`
is Wally's rv64gc with F, D, A, B, K, S and U modes, virtual memory, PMP, misaligned access support (Zicclsm) and
CBO removed. It has 16 KB, 4-way instruction and data caches with 64-byte lines.

### XQMAC8 and XREQUANT in the multiply unit

Both instructions are placed in Wally's multiply-divide unit (MDU) and split across two stages exactly like a
multiply, so they reuse its one-cycle use stall and result path:

- **XQMAC8**: Execute computes the eight products and their sum; Memory adds the sum to the old rd.
- **XREQUANT**: Execute shifts and multiplies; Memory rounds, shifts, adds the zero point and clamps.

Changes outside the MDU:

- **Third register-file read port**: XQMAC8 reads rd as its accumulator. The register file gains a third read
  port addressed by the rd field in Decode, a pipeline register carries the value to Execute, and the forwarding
  logic gains a third source mux.
- **Hazards**: the third operand is forwarded from Memory and Writeback like rs1 and rs2. When it is produced by an
  instruction whose result is not ready yet (for example a load or another XQMAC8 just ahead), the pipeline stalls
  one cycle.
- **Decode**: custom-0 with funct3 = 000, 001 or 010 (funct7 = 0) is computed in the MDU; on B0 and B1 these are
  illegal instructions.

### Fused Load + MAC

XQLDMAC is decoded as a doubleword load that writes no register. It goes through the existing load/store unit, so
address generation, the data cache, misses and exceptions are unchanged; the load/store unit itself was not
modified. Its rs2 operand travels with it to Writeback, where eight multipliers, an adder tree and a 32-bit adder
update `acc`. XQACC reads `acc` in Memory, including the update of an XQLDMAC currently in Writeback, which removes
the stall between the last XQLDMAC of a dot product and the XQACC that reads it.

### Compile-time selection

One RTL tree builds all configurations: `+define+XQMAC8`, `+define+XREQUANT` and `+define+XQLDMAC` enable the
units (none for B0 and B1).

### Files

[final/rtl/xq.patch](../final/rtl/xq.patch) applies to CV-Wally commit `c78e9d24a5eb` (openhwgroup/cvw): 9 files
modified and 3 added, about 260 lines.

- Added: `src/mdu/xqmac8.sv`, `src/mdu/xrequant.sv`, `src/mdu/xqldmac.sv` (copies in
  [final/rtl/modules](../final/rtl/modules) for reading)
- `src/ieu/controller.sv`: decode, the third-operand forwarding and stall logic
- `src/ieu/regfile.sv`: third read port
- `src/ieu/datapath.sv`: third operand pipeline register and forwarding mux
- `src/mdu/mdu.sv`: XQMAC8 and XREQUANT units, result selection including XQACC
- `src/wally/wallypipelinedcore.sv`: Fused Load + MAC unit and its connections
- `src/ieu/ieu.sv`, `src/cvw.sv`, `config/shared/config-shared.vh`, `config/shared/parameter-defs.vh`: signals and
  the compile-time switches

## 4. Software

The optimized kernels are in [final/sw/src/nn_fast.c](../final/sw/src/nn_fast.c); B1, X1, X2 and X3 are built
from it with different switches, and B0 uses the midterm `baseline/`.

- **im2col window**: each 3×3×C input patch is built once, contiguous in memory.
- **Weight reuse**: a batch of output pixels is processed for each weight row, so a weight row is loaded once and
  used several times while it is in the cache (loop tiling).
- **Unrolled dot products**: 8-byte loads and unrolled inner loops reduce branches and address updates; X1 to X3
  use inline assembly for the custom instructions.
- **Zero-point folding**: the weight sums needed for the zero-point correction are precomputed per output channel.
- **Residual ADD** uses lookup tables (B1, X1) or XREQUANT (X2, X3).

## 5. Design decisions

- **Why the MDU**: XQMAC8 and XREQUANT have the same two-stage timing as a multiply, so the stall, flush and result
  logic already exists. The cost is a third register-file read port for XQMAC8.
- **Why Fused Load + MAC**: after X2, loads were 55% of the instructions, but data-cache stalls were only 6% of the
  cycles. The bottleneck was the number of load instructions, not memory latency, so an extension that removes load
  instructions was chosen over prefetching or a scratchpad, which could save at most 6%.
- **Why a hidden accumulator**: accumulating into a register would make XQLDMAC read three registers (address,
  activations, accumulator) and write one, and each XQLDMAC would depend on the previous one's result, which a
  load-based instruction can only satisfy with a stall. With a dedicated accumulator, XQLDMAC reads two registers
  like a store, writes none, and back-to-back XQLDMACs never stall on each other.
- **Why the MAC in Writeback**: all exceptions of the load are known before Writeback, so a trapping instruction
  never changes `acc`. This keeps precise exceptions without any rollback logic.
- **Why XREQUANT is the weakest feature**: it is the largest new unit and its path is the closest to the critical
  path, but requantization is a small part of ResNet-18's work. See EXPERIMENTS.md.
