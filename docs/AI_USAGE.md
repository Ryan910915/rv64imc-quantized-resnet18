# AI usage (final stage)

This stage of the project was done with the help of an AI assistant, Claude (Anthropic), used through claude.ai in
a chat session with a code workspace. This file says what it did and what the student did, so that the work can be
judged fairly.

## What the AI assistant did

- Planned the final stage with the student: scope, order of work and which spec items to cover.
- Wrote the CV-Wally changes in `final/rtl/xq.patch` (XQMAC8, XREQUANT and XQLDMAC/XQACC units, the third register
  file read port, forwarding and hazard logic, decoding and configuration switches).
- Wrote the optimized kernels (`final/sw/src/nn_fast.c`), the Spike patch for XQLDMAC/XQACC, the instruction-set
  simulator `rvsim.c`, the verification programs (hazard, fused, random-program generator), the microbenchmark and
  all run and synthesis scripts.
- Checked its programs and scripts in its own workspace before handing them over: the tests and workloads were run
  on Spike and `rvsim.c`, and the scripts were dry-run. It had no access to VCS, Design Compiler or SAED32, so every
  RTL simulation and synthesis run was done by the student.
- Analyzed the results the student ran, and drafted the progress summary, the slides and these documents.

## What the student did

- Defined the midterm instructions, the midterm baseline and test programs that this stage builds on.
- Set up the department server environment and obtained access to the SAED32 library.
- Ran every VCS simulation, synthesis run and Spike/GCC run reported here, on the department server (ws34) and on
  the student's own server; all numbers in this repository come from those runs (`final/results`).
- Reviewed the results and the analysis, and made the decisions on scope, the extension and what to report.

## Verification of AI-written code

AI-written code was not trusted on its own: every hardware change is covered by the directed, hazard, exception and
random tests in `final/rtl`, and by running the real ResNet-18 on RTL with outputs compared against the TFLite
reference (see EXPERIMENTS.md).
