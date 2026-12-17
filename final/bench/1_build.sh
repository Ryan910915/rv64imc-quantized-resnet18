#!/bin/bash
# Run on the server that has the RISC-V GCC 10.2 used for the other results.  Produces bench_rtl.tar.gz for ws34.
# Usage: bash final/bench/1_build.sh
HERE="$(cd "$(dirname "$0")" && pwd)"; export LC_ALL=C; S="$HERE/src"; W="$HERE/out"; T="$W/rtl_gcc/tests"
die() { echo "ERROR: $*"; exit 1; }
if [ -z "$CROSS" ]; then for c in riscv64-unknown-elf- riscv-none-elf-; do command -v ${c}gcc >/dev/null && ${c}gcc --version >/dev/null 2>&1 && { CROSS=$c; break; }; done; fi
[ -n "$CROSS" ] || die "no RISC-V GCC in PATH on $(hostname)"
mkdir -p "$T"; M=rv64imc_zicsr; echo 'int x;' > "$W/t.c"; ${CROSS}gcc -march=$M -mabi=lp64 -c "$W/t.c" -o "$W/t.o" 2>/dev/null || M=rv64imc
echo "host=$(hostname)  $(date '+%F %T')  $(${CROSS}gcc --version | head -1)"
CF="-O2 -std=gnu11 -march=$M -mabi=lp64 -mcmodel=medany -msmall-data-limit=0 -ffreestanding -fno-builtin -fno-tree-loop-distribute-patterns -fno-stack-protector -fno-pic -fno-pie -fno-asynchronous-unwind-tables -fno-unwind-tables"
for f in start.S bench.c memfn.c; do ${CROSS}gcc $CF -I"$S" -c "$S/$f" -o "$W/${f%.*}.o" || die "compile failed: $f"; done
${CROSS}gcc -march=$M -mabi=lp64 -mcmodel=medany -nostdlib -nostartfiles -static -fno-pic -no-pie -T "$S/link.ld" "$W"/{start,bench,memfn}.o -o "$W/bench.elf" || die "link failed"
${CROSS}objcopy -O binary "$W/bench.elf" "$T/bench.bin"
${CROSS}nm -n "$W/bench.elf" | awk 'NF==3 && $2 !~ /^[aAUvw]$/ && $3 !~ /^\.L/' > "$W/t.sym"
awk '{print $1}' "$W/t.sym" > "$T/bench.addr"; awk '{print $3}' "$W/t.sym" > "$T/bench.lab"; head -c 4096 "$W/bench.elf" > "$T/bench.elfhead"
gcc -std=gnu99 -O3 -w -o "$W/rvsim" "$S/rvsim.c" || die "host gcc failed"
"$W/rvsim" "$T/bench.bin" "$(awk '$3=="tohost"{print $1}' "$W/t.sym")" > "$W/sim.log" 2>&1; grep -q '^BENCH PASS' "$W/sim.log" || { tail -5 "$W/sim.log"; die "the program failed in the simulator"; }
echo "[PASS] simulator check"
cp "$HERE/server/run_bench.sh" "$W/rtl_gcc/"; tar czf "$HERE/bench_rtl.tar.gz" -C "$W" rtl_gcc && echo "packed: $HERE/bench_rtl.tar.gz"
