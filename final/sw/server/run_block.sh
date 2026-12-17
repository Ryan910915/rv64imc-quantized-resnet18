#!/bin/bash
# Real ResNet-18 block on RTL, GCC-built: B0, B1, X1, X2, X3 (about 15 to 20 minutes; B0 is the slowest)
WANT='block_*'; . "$(dirname "$0")/common.sh"
CFG="$PKG/config/rv64imc"
echo ">>> compiling hardware ..."
compile B0 "$CFG" & compile X1 "$CFG" +define+XQMAC8 & compile X2 "$CFG" +define+XQMAC8 +define+XREQUANT & compile X3 "$CFG" +define+XQMAC8 +define+XREQUANT +define+XQLDMAC & wait
for n in B0 X1 X2 X3; do [ -x "$B/hw_$n/simv" ] || { fail "$n: VCS compile failed"; compile_error $n; }; done
L="B0:block_B0 B0:block_B1 X1:block_X1 X2:block_X2 X3:block_X3 X3:block_X3nb"
echo ">>> running ..."
for t in $L; do h=${t%:*}; [ -x "$B/hw_$h/simv" ] || continue; run "${t#*:}" $h ${t#*:} & done; wait
CSV="$B/results.csv"; echo "version,op,macs,cycles,instret,load_stall,dmiss,dstall,istall,brmiss" > "$CSV"
for t in $L; do p=${t#*:}; l="$B/run_$p/run.log"
  if grep -q 'All tests ran without failures' "$l" 2>/dev/null; then say "[PASS] $p ($(cat "$B/run_$p/time.txt")s)"; else fail "$p, see $l"; tail -8 "$l" 2>/dev/null | cut -c1-200 | tee -a "$SUM"; fi
  grep -a '^OP ' "$l" 2>/dev/null | sed -E 's/^OP //; s/ outputs=[0-9]+ wrong=[0-9]+//; s/ [a-z]+(_stall)?=/,/g' | sed "s/^/${p#block_},/" >> "$CSV"
done
say "version op cycles instret CPI load_stall dmiss dstall"; awk -F, 'NR>1{printf "%s %s %d %d %.3f %d %d %d\n",$1,$2,$4,$5,$4/$5,$6,$7,$8}' "$CSV" | tee -a "$SUM"
finish
