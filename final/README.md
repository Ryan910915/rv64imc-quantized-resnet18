# Final stage: CV-Wally RTL, verification and PPA

This folder holds everything for the final stage; the midterm material elsewhere in the repository is unchanged.
Read [docs/DESIGN.md](../docs/DESIGN.md) for the design and [docs/EXPERIMENTS.md](../docs/EXPERIMENTS.md) for how to
reproduce the results and what they are. [docs/AI_USAGE.md](../docs/AI_USAGE.md) describes how AI was used.

| Folder | Contents | Name on the servers |
|---|---|---|
| `rtl/` | CV-Wally patch (`xq.patch`), the three new modules (`modules/`, copies for reading), configurations, verification programs (`src/`) and their prebuilt images (`tests/`), verification, cache-sweep and synthesis scripts | `x3_rtl` |
| `sw/` | Optimized kernels B1–X3 (`src/`), RTL test programs (`rtl/`), Spike patch (`spike/`), instruction-set simulator (`sim/`), Spike/GCC run scripts, and the RTL run scripts in `server/` | `final_sw`; `server/` becomes `rtl_gcc` |
| `bench/` | Microbenchmark (dot product, requantization) | `bench_gcc` |
| `results/` | Logs and summaries of every reported run: verification, performance, cache sweep, synthesis (two wire-load models) | – |

Configurations: **B0** midterm baseline, **B1** optimized software without custom instructions, **X1** + XQMAC8,
**X2** + XREQUANT, **X3** + Fused Load + MAC (XQLDMAC/XQACC).

Main results: on a real ResNet-18 block, X3 is 11.9× faster than B1 in cycles on RTL; on the full model X3 is 1.30×
faster than X2. X3 adds 6.6% core area and keeps Fmax at about 310 MHz (SAED32), giving a speedup/area of 11.2
over B1.

Wally itself is not included: apply `rtl/xq.patch` to openhwgroup/cvw at commit `c78e9d24a5eb`.
