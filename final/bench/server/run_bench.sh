#!/bin/bash
# Microbenchmark on the X3 RTL, GCC-built (a few minutes).   Usage: bash rtl_gcc/run_bench.sh
WANT='bench'; . "$(dirname "$0")/common.sh"
echo ">>> compiling hardware ..."
compile X3 "$PKG/config/rv64imc" +define+XQMAC8 +define+XREQUANT +define+XQLDMAC
[ -x "$B/hw_X3/simv" ] || { fail "X3: VCS compile failed"; compile_error X3; finish; exit 1; }
echo ">>> running ..."; run bench X3 bench; l="$B/run_bench/run.log"
if grep -q 'All tests ran without failures' "$l" 2>/dev/null && grep -aq '^BENCH PASS' "$l"; then say "[PASS] bench ($(cat "$B/run_bench/time.txt")s)"; else fail "bench, see $l"; tail -8 "$l" 2>/dev/null | cut -c1-200 | tee -a "$SUM"; fi
grep -a '^BENCH [a-z]' "$l" 2>/dev/null | tee -a "$SUM"
finish
