#!/bin/bash
# Area / Fmax / power of B0, X1, X2 and X3 with Design Compiler and SAED32.
# Usage: bash synth.sh [period_ns ...]      WLM=auto bash synth.sh ... repeats the first run's wire load setting
# Needs the patched ~/CA/cvw_xq made by verify.sh, and the synthesis setup file sourced.
export PKG="$(cd "$(dirname "$0")" && pwd)"
export WXQ="${WXQ:-$(cd "$PKG/.." && pwd)/cvw_x3}" LC_ALL=C
EDK="${EDK:-/usr/cadtool/ee6455/SAED32_EDK}"
export LIBDB="${LIBDB:-$EDK/lib/stdcell_rvt/db_nldm/saed32rvt_tt1p05v25c.db}"
command -v dc_shell >/dev/null || { echo "dc_shell not found: source the setup file first"; exit 1; }
[ -f "$WXQ/src/mdu/xqldmac.sv" ] || { echo "Cannot find the patched Wally at $WXQ"; exit 1; }
[ -r "$LIBDB" ] || { echo "Cannot read $LIBDB"; echo "Your groups: $(groups)"; exit 1; }
export WLM="${WLM:-8000}"
PERIODS=("$@"); [ ${#PERIODS[@]} -eq 0 ] && PERIODS=(2.0 1.0)
B="$PKG/build_synth_$(date +%m%d_%H%M%S)"; mkdir -p "$B"; SUM="$B/summary.txt"; NFAIL=0
say() { echo "$@" | tee -a "$SUM"; }
say "host=$(hostname)  $(date '+%F %T')  lib=$(basename "$LIBDB")  wire_load_model=$WLM"
one() { local v=$1 t=$2 d="$B/$1_$2" t0=$SECONDS; mkdir -p "$d"; cd "$d" || return
  VARIANT=$v PERIOD=$t timeout 28800 dc_shell -f "$PKG/synth.tcl" > dc.log 2>&1 < /dev/null
  grep -q '^SYN_OK' dc.log && echo "    $v at $t ns done after $((SECONDS-t0))s" || echo "    $v at $t ns FAILED after $((SECONDS-t0))s: $(grep -m1 -E '^SYN_FAIL|^Error' dc.log)"; }
trap 'kill 0' INT
for t in "${PERIODS[@]}"; do
  echo ">>> synthesizing B0, X1, X2, X3 at $t ns ..."
  for v in B0 X1 X2 X3; do one $v $t & done; wait
done
say "variant period_ns area_um2 core_period_ns core_fmax_MHz limiting_edges wire_load dynamic_power leakage"
for t in "${PERIODS[@]}"; do for v in B0 X1 X2 X3; do d="$B/${v}_$t"
  if grep -q '^SYN_OK' "$d/dc.log" 2>/dev/null; then
    say "$(grep '^SYN_RESULT' "$d/dc.log" | cut -d' ' -f2-) $(awk -F= '/Total Dynamic Power/{split($2,a," ");print a[1] a[2]}' "$d/power.rpt") $(awk -F= '/Cell Leakage Power/{split($2,a," ");print a[1] a[2]}' "$d/power.rpt")"
  else NFAIL=$((NFAIL+1)); say "$v $t FAILED, see $d/dc.log"; grep -n -E '^SYN_FAIL|^Error|[Ll]icense' "$d/dc.log" | head -8 | cut -c1-220 | tee -a "$SUM"; fi
done; done
say "--- worst paths (core: cache arrays left out)"
for t in "${PERIODS[@]}"; do for v in B0 X1 X2 X3; do sed -n "s/^SYN_PATH/$v $t/p" "$B/${v}_$t/dc.log" 2>/dev/null | cut -c1-230 | tee -a "$SUM"; done; done
say "--- area by unit at ${PERIODS[0]} ns (um2)"
for v in B0 X1 X2 X3; do say "[$v]"
  awk '$2+0>0 && ($1 ~ /^dut(\/[^\/ ]+)?$/ || ($1 ~ /^dut\// && $1 ~ /(xq|regf|mdu)[^\/]*$/)) {print "  " $1, $2}' "$B/${v}_${PERIODS[0]}/area.rpt" 2>/dev/null | tee -a "$SUM"
done
say "FAILURES=$NFAIL   reports: $B"
echo; echo "================ SUMMARY ================"; cat "$SUM"
