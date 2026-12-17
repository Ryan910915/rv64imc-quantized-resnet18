#!/bin/bash
# Works on any machine with a RISC-V GCC.  This folder must sit at final/sw inside the rv64imc-quantized-resnet18 clone.
#   1. full ResNet-18 as B0, B1, X1, X2, X3: built with GCC, checked and counted in the bundled simulator sim/rvsim.c
#      (same instruction counts as Spike), and on Spike too if ~/tools/spike-x3 or $SPIKE exists
#   2. GCC-built programs for the RTL, packed into rtl_gcc.tar.gz
# Usage: bash final/sw/2_run.sh
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="${REPO:-$(cd "$HERE/../.." && pwd)}"; export LC_ALL=C
if [ -z "$CROSS" ]; then
  for c in riscv64-unknown-elf- riscv-none-elf- /usr/cadtool/riscv-gnu-toolchain/bin/riscv-none-elf-; do
    command -v ${c}gcc >/dev/null && ${c}gcc --version >/dev/null 2>&1 && { CROSS=$c; break; }
  done
fi
SPIKE="${SPIKE:-$HOME/tools/spike-x3/bin/spike}"
die() { echo "ERROR: $*"; exit 1; }
[ -f "$REPO/optimized/generated/model.bin" ] || die "cannot find optimized/generated/model.bin under $REPO"
if [ -z "$CROSS" ]; then
  /usr/cadtool/riscv-gnu-toolchain/bin/riscv-none-elf-gcc --version
  die "no working RISC-V GCC on $(hostname). If the line above says GLIBC not found, this machine is too old: run the same command on a Rocky 8 machine (ws26, ws27, ws28)"
fi
W="$HERE/out"; mkdir -p "$W/log"; SUM="$W/summary.txt"; : > "$SUM"; say() { echo "$@" | tee -a "$SUM"; }
gcc -std=gnu99 -O3 -w -o "$W/rvsim" "$HERE/sim/rvsim.c" || die "host gcc failed"
say "host=$(hostname)"
M=rv64imc_zicsr; echo 'int x;' > "$W/t.c"; ${CROSS}gcc -march=$M -mabi=lp64 -c "$W/t.c" -o "$W/t.o" 2>/dev/null || M=rv64imc
say "$(date '+%F %T')  $(${CROSS}gcc --version | head -1)  -march=$M"
CF="-O2 -std=gnu11 -march=$M -mabi=lp64 -mcmodel=medany -msmall-data-limit=0 -ffreestanding -fno-builtin -fno-tree-loop-distribute-patterns -fno-stack-protector -fno-pic -fno-pie -fno-asynchronous-unwind-tables -fno-unwind-tables"
LF="-march=$M -mabi=lp64 -mcmodel=medany -nostdlib -nostartfiles -static -fno-pic -no-pie"
cc_() { ${CROSS}gcc $CF "$@" || die "compile failed: $*"; }
OPT="$REPO/optimized"; G="$OPT/generated"; O="$W/obj"; mkdir -p "$O"
flags() { case $1 in X1) echo -DUSE_XQMAC8;; X2) echo -DUSE_XQMAC8 -DUSE_XREQUANT;; X3) echo -DUSE_XQMAC8 -DUSE_XREQUANT -DUSE_XQLDMAC;; X3nb) echo -DUSE_XQMAC8 -DUSE_XREQUANT -DUSE_XQLDMAC -DNN_BATCH_BYTES=0;; esac; }

echo ">>> compiling ..."
for v in B0 B1 X1 X2 X3 X3nb; do
  if [ $v = B0 ]; then cc_ -I"$REPO/baseline/src" -c "$REPO/baseline/src/nn.c" -o "$O/nn_$v.o"
  else cc_ -I"$HERE/src" $(flags $v) -c "$HERE/src/nn_fast.c" -o "$O/nn_$v.o"; fi
done
cc_ -c "$HERE/rtl/memfn.c" -o "$O/memfn.o"
for f in main platform; do cc_ -DPROFILE=1 -I"$OPT/src" -I"$G" -c "$OPT/src/$f.c" -o "$O/s_$f.o"; done
cc_ -I"$OPT/src" -I"$G" -c "$G/model_data.c" -o "$O/data.o"
(cd "$OPT" && ${CROSS}gcc -march=$M -mabi=lp64 -c generated/model_blob.S -o "$O/blob.o") || die "model_blob.S"
cc_ -DPROFILE=1 -c "$OPT/src/start.S" -o "$O/s_start.o"
cc_ -c "$HERE/rtl/start.S" -o "$O/r_start.o"
cc_ -I"$HERE/rtl" -I"$HERE/src" -I"$G" -c "$HERE/rtl/full_main.c" -o "$O/r_full.o"
(cd "$HERE/rtl" && ${CROSS}gcc -march=$M -mabi=lp64 -c block_blob.S -o "$O/b_blob.o") || die "block_blob.S"
for f in block_main block_data; do cc_ -I"$HERE/rtl" -I"$HERE/src" -c "$HERE/rtl/$f.c" -o "$O/$f.o"; done
for v in B0 B1 X1 X2 X3; do ${CROSS}gcc $LF -T "$OPT/link.ld" "$O"/{s_start,s_main,s_platform,data,blob,memfn,nn_$v}.o -o "$W/spike_$v.elf" || die link; done

sym() { ${CROSS}nm "$1" | awk -v s=$2 '$3==s{print $1}'; }
echo ">>> full ResNet-18, 5 versions (B0 is the slowest, a few minutes) ..."
for v in B0 B1 X1 X2 X3; do ( ${CROSS}objcopy -O binary "$W/spike_$v.elf" "$W/spike_$v.bin"; "$W/rvsim" "$W/spike_$v.bin" "$(sym "$W/spike_$v.elf" tohost)" -mix "$W/mix_$v.csv" > "$W/log/rvsim_$v.log" 2>&1; echo "    $v: $(grep -c '^CHECK' "$W/log/rvsim_$v.log") operators checked" ) & done; wait
if [ -x "$SPIKE" ]; then echo ">>> the same on Spike ..."; for v in B0 B1 X1 X2 X3; do "$SPIKE" $SPIKE_FLAGS --isa=rv64imc_zicsr -m64 "$W/spike_$v.elf" > "$W/log/spike_$v.log" 2>&1 & done; wait; fi
result() { if grep -q '^PASS full_model' "$2"; then say "[PASS] $1 $3 $(grep -o 'checksum=.*' "$2") instret=$(sed -n 's/^PROFILE_SUM .*=//p' "$2") text=$(${CROSS}size -A "$W/spike_$3.elf" | awk '$1==".text"{print $2}')"; else say "[FAIL] $1 $3"; tail -3 "$2" | tee -a "$SUM"; fi; }
for v in B0 B1 X1 X2 X3; do result full-model "$W/log/rvsim_$v.log" $v; [ -x "$SPIKE" ] && result Spike "$W/log/spike_$v.log" $v; done
say "version load store alu mul div branch jump xqmac8 xrequant xqldmac xqacc other total"
for v in B0 B1 X1 X2 X3; do say "$v $(awk -F, 'NR>1{for(i=2;i<=13;i++){s[i]+=$i;t+=$i}}END{for(i=2;i<=13;i++)printf "%.0f ",s[i];printf "%.0f",t}' "$W/mix_$v.csv")"; done

echo ">>> packing programs for the RTL ..."
R="$W/rtl_gcc"; mkdir -p "$R/tests"; cp -r "$HERE"/server/* "$R/"
pack() { ${CROSS}objcopy -O binary "$1" "$R/tests/$2.bin"; ${CROSS}nm -n "$1" | awk 'NF==3 && $2 !~ /^[aAUvw]$/ && $3 !~ /^\.L/' > "$W/t.sym"
  awk '{print $1}' "$W/t.sym" > "$R/tests/$2.addr"; awk '{print $3}' "$W/t.sym" > "$R/tests/$2.lab"; head -c 4096 "$1" > "$R/tests/$2.elfhead"; }
for v in B0 B1 X1 X2 X3 X3nb; do ${CROSS}gcc $LF -T "$HERE/rtl/link.ld" "$O"/{r_start,block_main,block_data,b_blob,memfn,nn_$v}.o -o "$W/block_$v.elf" || die link; pack "$W/block_$v.elf" block_$v; done
for v in X2 X3; do ${CROSS}gcc $LF -T "$HERE/rtl/link.ld" "$O"/{r_start,r_full,data,blob,memfn,nn_$v}.o -o "$W/full_$v.elf" || die link; pack "$W/full_$v.elf" full_$v; done
for v in B0 B1 X1 X2 X3 X3nb; do "$W/rvsim" "$R/tests/block_$v.bin" "$(sym "$W/block_$v.elf" tohost)" > "$W/log/block_$v.log" 2>&1 && grep -q 'BLOCK PASS' "$W/log/block_$v.log" && say "[PASS] block $v instret=$(sed -n 's/^OP block .*instret=\([0-9]*\).*/\1/p' "$W/log/block_$v.log")" || say "[FAIL] block $v"; done
for v in X2 X3; do "$W/rvsim" "$R/tests/full_$v.bin" "$(sym "$W/full_$v.elf" tohost)" > "$W/log/full_$v.log" 2>&1 && grep -q 'FULL PASS' "$W/log/full_$v.log" && say "[PASS] full RTL program $v" || say "[FAIL] full RTL program $v"; done
tar czf "$W/rtl_gcc.tar.gz" -C "$W" rtl_gcc && say "packed: $W/rtl_gcc.tar.gz ($(du -h "$W/rtl_gcc.tar.gz" | cut -f1))"
echo; echo "================ SUMMARY ================"; cat "$SUM"
