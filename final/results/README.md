# Results

| Folder | Run | Source |
|---|---|---|
| `isa/` | Full ResNet-18, B0–X3, Spike/GCC 10.2 (`spike_summary.txt`) | `final/sw/2_run.sh` |
| `verification/` | X1/X2 verification (first RTL version) and X3 verification, including the block | `rtl/verify.sh` |
| `performance/` | Block on B0–X3, microbenchmark, full model on X2/X3 and on X3 with a 64 KB data cache | `run_block.sh`, `run_bench.sh`, `run_full.sh`, `run_full64.sh` |
| `cache_sweep/` | Data-cache sweep on X3 (GCC, used in the report); an earlier clang-built sweep kept for reference | `sweep_gcc.sh`, `rtl/sweep.sh` |
| `synthesis/wlm_8000/` | Design Compiler, smallest wire-load model (reported numbers) | `rtl/synth.sh` |
| `synthesis/wlm_540000/` | Design Compiler, wire-load model chosen by area (pessimistic), plus follow-up core timing and the SAED32 SRAM list | first `synth.sh` run and `rtl/syn_more.sh` |

The constraint-violation reports (`violators.rpt`, about 2 MB each) are left out.
