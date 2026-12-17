#!/bin/bash
# Verify X2 (regression) and X3 (= X2 + fused load and MAC), then time the real ResNet-18 block on both.
# Usage: bash verify.sh    (after sourcing the VCS setup file)
. "$(dirname "$0")/common.sh"
CFG="$PKG/config/rv64imc"; D2="+define+XQMAC8 +define+XREQUANT"
echo ">>> compiling B0, X2, X3 ..."
compile B0 "$CFG" & compile X2 "$CFG" $D2 & compile X3 "$CFG" $D2 +define+XQLDMAC & wait
for n in B0 X2 X3; do [ -x "$B/hw_$n/simv" ] || { fail "$n: VCS compile failed"; compile_error $n; }; done
L="B0:illegal_xqmac8 B0:illegal_xrequant B0:illegal_xqldmac X2:illegal_xqldmac X2:hazard X2:rand1
   X3:fused X3:rand4 X3:rand5 X3:rand6 X3:hazard X3:rand1 X3:user_xqmac8 X3:user_xrequant X2:block_X2 X3:block_X3"
echo ">>> running $(echo $L | wc -w) tests, 8 at a time (a few minutes) ..."
for t in $L; do h=${t%:*}; p=${t#*:}; [ -x "$B/hw_$h/simv" ] || continue; throttle; run "${h}_$p" $h $p & done; wait
for t in $L; do h=${t%:*}; [ -x "$B/hw_$h/simv" ] && check "${h}_${t#*:}"; done
finish
