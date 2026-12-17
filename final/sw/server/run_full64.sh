#!/bin/bash
# Complete ResNet-18 on X3 with a 64 KB data cache (4 ways x 16 KB, 64 B lines), for comparison with the 16 KB run of
# run_full.sh.  Overnight (about 11 hours).  Put this file in rtl_gcc and run in the background:
#   nohup bash rtl_gcc/run_full64.sh >& rtl_gcc/full64.log &
# Progress:  python peek.py
WANT='full_X3'; . "$(dirname "$0")/common.sh"; trap - INT
c="$B/cfg_64K"; mkdir -p "$c"
sed -E "s/(DCACHE_NUMWAYS *= *)[^;]*;/\1 32'd4;/; s/(DCACHE_WAYSIZEINBYTES *= *)[^;]*;/\1 32'd16384;/; s/(DCACHE_LINELENINBITS *= *)[^;]*;/\1 32'd512;/" "$PKG/config/rv64imc/config.vh" > "$c/config.vh"
grep -E "DCACHE_(NUMWAYS|WAYSIZEINBYTES|LINELENINBITS)|RAM_LATENCY" "$c/config.vh" | tee -a "$SUM"
compile X3_64K "$c" +define+XQMAC8 +define+XREQUANT +define+XQLDMAC
[ -x "$B/hw_X3_64K/simv" ] || { fail "X3_64K: VCS compile failed"; compile_error X3_64K; finish; exit 1; }
echo ">>> running full ResNet-18 on X3 with a 64 KB data cache ..."
run full_X3_64K X3_64K full_X3; l="$B/run_full_X3_64K/run.log"
if grep -q 'FULL PASS' "$l" 2>/dev/null && grep -q 'All tests ran without failures' "$l"; then say "[PASS] full_X3_64K ($(cat "$B/run_full_X3_64K/time.txt")s)"; else fail "full_X3_64K, see $l"; tail -5 "$l" 2>/dev/null | cut -c1-200 | tee -a "$SUM"; fi
grep -a '^OP ' "$l" 2>/dev/null | sed -E "s/^OP /X3_64K /; s/ outputs=[0-9]+ wrong=[0-9]+//" | tee -a "$SUM"
finish
