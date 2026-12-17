#!/bin/bash
# Complete ResNet-18 inference on RTL, X2 and X3.  Overnight (roughly 10 to 15 hours).  Run in the background:
#   nohup bash rtl_gcc/run_full.sh >& rtl_gcc/full.log &
# Progress:  bash rtl_gcc/progress.sh
WANT='full_*'; . "$(dirname "$0")/common.sh"; trap - INT
CFG="$PKG/config/rv64imc"; D="+define+XQMAC8 +define+XREQUANT"
compile X2 "$CFG" $D & compile X3 "$CFG" $D +define+XQLDMAC & wait
for n in X2 X3; do [ -x "$B/hw_$n/simv" ] || { fail "$n: VCS compile failed"; compile_error $n; }; done
echo ">>> running full ResNet-18 on X2 and X3 ..."
for v in X2 X3; do [ -x "$B/hw_$v/simv" ] && run "full_$v" $v full_$v & done; wait
for v in X2 X3; do l="$B/run_full_$v/run.log"
  if grep -q 'FULL PASS' "$l" 2>/dev/null && grep -q 'All tests ran without failures' "$l"; then say "[PASS] full_$v ($(cat "$B/run_full_$v/time.txt")s)"; else fail "full_$v, see $l"; tail -5 "$l" 2>/dev/null | cut -c1-200 | tee -a "$SUM"; fi
  grep -a '^OP ' "$l" 2>/dev/null | sed -E "s/^OP /$v /; s/ outputs=[0-9]+ wrong=[0-9]+//" | tee -a "$SUM"
done
finish
