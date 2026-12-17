# Experiments (final stage)

How to reproduce every result of the CV-Wally stage, and what the results are. The design is described in
[DESIGN.md](DESIGN.md); the raw logs are in [final/results](../final/results).

## Terms

- **B0, B1, X1, X2, X3**: the five configurations defined in DESIGN.md. B1 has the same hardware as B0 with
  optimized software, so it is the reference for the custom instructions.
- **MAC**: one multiply-accumulate. Full ResNet-18 has 1,814,073,344 MACs.
- **instret**: dynamic (executed) instructions. **CPI**: cycles per instruction.
- **Block**: a crop of the real ResNet-18 run on RTL: operators 5 and 6 (3×3 convolutions, 64 channels) and 7
  (residual ADD) on an 8×8 crop of the real activations, plus 64 of the 1000 FC outputs. All data are the real W8A8
  tensors; outputs are compared with the TFLite reference. 1,916,928 MACs.
- **D$ stall**: cycles the pipeline waits for the data cache.
- **Speedup** of A over B: cycles(B) / cycles(A). **Area ratio**: area(A) / area(B0) of the synthesized core.
  **Speedup/area**: speedup divided by area ratio.
- **Fmax**: 1 / (worst register-to-register path delay), with the cache arrays left out (see Synthesis).

## Tools

- RISC-V GCC 10.2.0 (`-O2`, `rv64imc`), Spike at commit in `final/sw/spike/base_spike_commit.txt` plus
  `x3_custom_isa.patch`.
- CV-Wally commit `c78e9d24a5eb` plus `final/rtl/xq.patch`; Synopsys VCS 2022.06 on the department server (ws34).
- Synopsys Design Compiler X-2025.06 with SAED32 RVT, typical corner (`saed32rvt_tt1p05v25c.db`).
- Main memory is the testbench's behavioral model with a fixed latency (`RAM_LATENCY = 0`) for every run.

## How to reproduce

**1. ISA level and RTL programs** (any machine with RISC-V GCC):

```bash
bash final/sw/1_build_spike.sh     # builds Spike with all custom instructions into ~/tools/spike-x3
bash final/sw/2_run.sh             # full ResNet-18 as B0..X3 on Spike; writes final/sw/out/summary.txt
                                   # and packs the RTL programs into final/sw/out/rtl_gcc.tar.gz
bash final/bench/1_build.sh        # microbenchmark program, packed into final/bench/bench_rtl.tar.gz
```

**2. RTL** (a machine with VCS). Put a CV-Wally clone at commit `c78e9d24a5eb` in a work folder as `cvw/`; the
scripts create a patched copy `cvw_x3/` next to it on first use. Source the VCS setup file, then in the work folder:

```bash
cp -r <repo>/final/rtl x3_rtl
bash x3_rtl/verify.sh                         # all verification tests, about 10 minutes
tar xzf rtl_gcc.tar.gz                        # from step 1
bash rtl_gcc/run_block.sh                     # block on B0..X3, about 25 minutes
bash rtl_gcc/sweep_gcc.sh                     # data-cache sweep (copy it into rtl_gcc first), about 20 minutes
nohup bash rtl_gcc/run_full.sh >& rtl_gcc/full.log &       # full model on X2 and X3, 11 to 15 hours
nohup bash rtl_gcc/run_full64.sh >& rtl_gcc/full64.log &   # full model on X3 with a 64 KB data cache, 10 hours
python peek.py                                # progress of the full-model runs
tar xzf bench_rtl.tar.gz && bash rtl_gcc/run_bench.sh      # microbenchmark, a few minutes
```

**3. Synthesis** (source the Design Compiler setup file; needs read access to SAED32):

```bash
nohup bash x3_rtl/synth.sh >& x3_rtl/synth.log &           # B0..X3 at 2 ns and 1 ns, about 40 minutes
WLM=auto bash x3_rtl/synth.sh                               # the pessimistic wire-load run
bash x3_rtl/syn_more.sh                                     # SRAM macro list and follow-up timing
```

Each script prints a SUMMARY and keeps its logs in a `build_*` folder.

## Results

### Functional verification

All tests pass in VCS with no failure (`final/results/verification`):

- The midterm test programs rerun on RTL: XQMAC8 (directed + 1,000 random cases) and XREQUANT (directed +
  10,000 random cases).
- Pipeline hazards: 36 cases for XQMAC8 and XREQUANT, about 30 for XQLDMAC/XQACC (back-to-back use, load-use,
  forwarding, branch flush, cache miss).
- Exceptions: custom instructions raise illegal instruction on B0; misaligned and access faults on XQLDMAC leave
  `acc` unchanged; 514 timer interrupts taken inside XQLDMAC loops with correct results.
- Six random programs, each with 3,300 register values compared with an instruction-set simulator.
- Real workload: the block on B0 to X3, and the full ResNet-18 on X2, X3 and X3 with a 64 KB data cache, all 37
  operators matching the TFLite reference. RTL instret equals Spike's except for 259 instructions, the
  counter reads around each operator.
- No floating-point instruction is needed: the hardware has no F or D extension, so any would trap.

### ISA level: full ResNet-18 (Spike, GCC 10.2)

| | B0 | B1 | X1 | X2 | X3 |
|---|---:|---:|---:|---:|---:|
| Dynamic instructions | 20,239,232,360 | 8,807,431,334 | 920,343,603 | 858,822,040 | 636,546,417 |
| MAC / instruction | 0.090 | 0.206 | 1.97 | 2.11 | 2.85 |
| Loads + stores per MAC | 4.88 | 2.03 | 0.265 | 0.263 | 0.263 |
| Custom instructions (% of all) | – | – | 24.9% | 27.0% | 37.2% |
| Code size (.text bytes) | 5,256 | 7,994 | 8,202 | 7,956 | 7,854 |

- B1 executes 2.30× fewer instructions than B0; X1 9.57× fewer than B1; X2 6.7% fewer than X1; X3 25.9% fewer
  than X2. X3 executes 13.8× fewer instructions than B1 and 31.8× fewer than B0.
- "Loads + stores per MAC" counts each XQLDMAC as a load. B0's instruction mix comes from the midterm run, because
  the bundled simulator stops counting the mix after 20 billion instructions.
- Code grows from B0 to B1 because of loop unrolling.

### RTL: one ResNet-18 block (GCC 10.2, `final/results/performance/block_summary.txt`)

| | B0 | B1 | X1 | X2 | X3 |
|---|---:|---:|---:|---:|---:|
| Cycles | 28,469,041 | 9,570,282 | 1,128,891 | 1,061,643 | 802,780 |
| Instructions | 22,220,413 | 9,463,910 | 1,025,228 | 944,595 | 711,589 |
| CPI | 1.281 | 1.011 | 1.101 | 1.124 | 1.128 |
| Speedup vs B1 | 0.34 | 1.00 | 8.48 | 9.01 | 11.92 |

- By operator, X1 is 8.8× faster than B1 on the first convolution (6,562,990 → 745,660 cycles) and executes 5.3×
  fewer instructions on FC (255,006 → 48,164).
- XREQUANT on the residual ADD (1,024 outputs): 43.3 → 24.8 cycles per output (X1 → X2).
- X3 is 1.32× faster than X2.

### RTL: microbenchmarks (X3 hardware, data in cache)

- Dot product of 4,096 INT8 pairs: unrolled scalar code 20,550 cycles; XQMAC8 2,387 cycles (8.6×); XQLDMAC
  1,278 cycles (16.1×). Part of the XQLDMAC gain comes from 512 load-use stall cycles in the compiler-scheduled
  XQMAC8 loop that the hand-written XQLDMAC loop does not have.
- Requantization of 1,024 values: software 33.6 cycles and 30.8 instructions per value; XREQUANT 8.1 cycles and 6.0
  instructions per value (4.2×).

### RTL: full ResNet-18

| | X2 | X3 | X3, 64 KB D$ |
|---|---:|---:|---:|
| Cycles | 994,759,674 | 765,784,823 | 729,844,200 |
| Instructions | 858,822,299 | 636,546,676 | 636,546,676 |
| CPI | 1.158 | 1.203 | 1.147 |
| MAC / cycle | 1.82 | 2.37 | 2.49 |
| D$ stall (% of cycles) | 9.4% | 12.2% | 7.8% |

- X3 is 1.30× faster than X2 on the full model (measured).
- ISA versus microarchitecture: X3 executes 25.9% fewer instructions than X2 but 23.0% fewer cycles, because CPI
  rises from 1.16 to 1.20. The deepest layers have up to 2.3 MB of weights; there D$ stalls reach 27% of X3's
  cycles, against 6% in the early layers.
- B0, B1 and X1 were too slow to run the full model on RTL. Their cycles are estimated as Spike instructions ×
  the block's CPI: B0 ≈ 25.9 billion, B1 ≈ 8.90 billion, X1 ≈ 1.01 billion. The same estimate for X2 gives 0.965
  billion, 3% below the measured value, so these estimates are probably about 3% optimistic. With them, X3 is about
  11.6× faster than B1 end to end.

### Data-cache design space (X3 hardware, block; `final/results/cache_sweep`)

Cycles of the block on X3 (thousands). "Weight reuse" is the shipped loop order; "original" processes one pixel at
a time.

| Data cache | Weight reuse | Original order |
|---|---:|---:|
| 4 KB, 4-way, 64 B | 1,128 | 1,073 |
| 8 KB, 4-way, 64 B | 1,086 | 1,072 |
| **16 KB, 4-way, 64 B (default)** | **803** | 1,072 |
| 32 KB, 4-way, 64 B | 782 | 973 |
| 64 KB, 4-way, 64 B | 762 | 766 |
| 16 KB, 1-way | 924 | 1,098 |
| 16 KB, 2-way | 821 | 1,077 |
| 16 KB, 8-way | 786 | 1,063 |
| 16 KB, 32 B lines | 806 | 1,136 |
| 16 KB, 128 B lines | 802 | 1,043 |
| 16 KB, memory latency 4 | 1,014 | 2,119 |
| 64 KB, memory latency 4 | 840 | 832 |

- At 16 KB the weight-reuse loop order is 34% faster than the original order; the original order needs 64 KB to
  match it. With a memory latency of 4 cycles the loop order is 2.1× faster.
- Associativity: 1-way → 4-way is 15% faster, 8-way 2% more. Line size changes cycles by less than 1%.
- Full model with a 64 KB data cache: 4.9% faster than 16 KB (D$ misses −37%, D$ stall 12.2% → 7.8%), mostly in
  the deepest layers (9.3% on the layer with the most weights).
- 64 KB needs about 1.18 mm² more SRAM (below), making the whole processor 73% larger: speedup/area 0.61. We keep
  16 KB, 4-way, 64 B lines.

### Synthesis: area and Fmax (`final/results/synthesis`)

The design is synthesized with the caches shrunk to a small flip-flop array (a real chip uses SRAM macros), and
Fmax is computed without paths that start or end in the cache arrays. Results with the smallest wire-load model
(`8000`, short wires, optimistic):

| | B0 | X1 | X2 | X3 |
|---|---:|---:|---:|---:|
| Core area at 2 ns (µm²) | 438,039 | 449,156 | 461,219 | 467,033 |
| Area vs B0 | – | +2.5% | +5.3% | +6.6% |
| Fmax, 1 ns target (MHz) | 310.6 | 311.9 | 305.4 | 311.1 |
| Fmax, 2 ns target (MHz) | 319.9 | 309.8 | 307.8 | 313.3 |

- Area of the new logic in X3 (µm²): XREQUANT 11,939; XQLDMAC unit 6,153; XQMAC8 5,461; third register-file read
  port 3,615 (register file 25,922 → 29,538); third-operand pipeline register and forwarding about 1,200.
- The critical path (3.21 ns in X3, 1 ns target) is in Wally's integer divider in all variants. Through the new
  units: XREQUANT 3.08 ns, XQMAC8 2.80 ns, XQLDMAC 2.46 ns. XREQUANT is within about 4% of the critical path.
- Fmax differences between variants (about ±2%) are within synthesis noise; tightening the target from 2 ns to
  1 ns does not raise Fmax.
- With the largest wire-load model (`540000`, chosen automatically by design area; `WLM=auto`), every net is
  treated as a chip-long wire: core areas are 445,494 / 457,667 / 471,988 / 479,927 µm² and Fmax is about 70 MHz
  for every variant (core paths 13.8 to 14.4 ns at a 2 ns target). Real post-layout timing lies between the two
  runs; the comparison between variants is the same in both.
- Dynamic power at the 2 ns constraint: 71.6 mW (B0) to 72.7 mW (X3), +1.5% (default switching activity, for
  comparison only).

### SRAM estimate for the caches

Cache arrays estimated with SAED32 SRAM macros (`saed32sram_tt1p05v25c`). SAED32 macros have no bit-write mask,
so the data cache, which needs byte writes, uses 8-bit-wide macros side by side:

- 16 KB data cache: per way 16 × SRAM1RW256x8 (data) + SRAM1RW64x34 and SRAM1RW64x32 (tags): 622,901 µm².
- 16 KB instruction cache: per way SRAM1RW256x128 + the same tags: 517,337 µm².
- 64 KB data cache: per way 16 × SRAM1RW1024x8 + SRAM1RW256x46: 1,801,935 µm².

With the 16 KB caches, X3's added logic (29,000 µm²) is about 2% of core plus cache SRAM.

### Performance versus cost

| | X1 | X2 | X3 |
|---|---:|---:|---:|
| Speedup vs B1 (block) | 8.48 | 9.01 | 11.92 |
| Area ratio vs B0/B1 | 1.025 | 1.053 | 1.066 |
| Speedup/area (block) | 8.27 | 8.56 | 11.18 |
| Speedup/area (full model, B1 estimated) | 8.57 | 8.50 | 10.91 |

- Fused Load + MAC: X3 over X2 is 1.30× (full model) for 1.3% more core area, speedup/area 1.28.
- XREQUANT: X2 over X1 is 1.063× on the block and 1.018× on the full model for 2.7% more core area, speedup/area
  1.04 and 0.99. It is the least cost-effective feature.

### Spec targets (Section 5)

- ≥2× fewer dynamic instructions on a GEMM/FC kernel: X1 vs B1 5.3× on FC, 9.57× on the full model.
- ≥2× kernel cycle speedup: X1 vs B1 8.8× on a convolution.
- ≥1.5× end-to-end: X3 vs B1 about 11.6× (B1 estimated as above).

### Next bottleneck

About 74% of X3's instructions are loads or XQLDMACs, and the core issues at most one memory access per cycle. In
the deepest layers the weights no longer fit in the cache and D$ stalls reach 27%. Branches are 7.6% and other ALU
instructions 15.9% of X3's instructions, so hardware loops could remove roughly 10% to 15% of the instructions
(estimate, not implemented).
