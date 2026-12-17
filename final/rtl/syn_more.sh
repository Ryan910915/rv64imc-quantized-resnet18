#!/bin/bash
# Extra numbers from a finished synthesis run, without synthesizing again (about 10 to 20 minutes):
# total area, area of each unit, the clock period of the core logic without the cache arrays, the paths
# through the custom units, and the SAED32 SRAM macro areas.
# Usage: bash x3_rtl/syn_more.sh [build_synth folder]      default: the newest one.  Needs dc_shell (source the setup file).
PKG="$(cd "$(dirname "$0")" && pwd)"; export LC_ALL=C
EDK="${EDK:-/usr/cadtool/ee6455/SAED32_EDK}"
export LIBDB="${LIBDB:-$EDK/lib/stdcell_rvt/db_nldm/saed32rvt_tt1p05v25c.db}"
export SRAMDB="${SRAMDB:-$EDK/lib/sram/db_nldm/saed32sram_tt1p05v25c.db}"
B="${1:-$(ls -d "$PKG"/build_synth_* 2>/dev/null | tail -1)}"
command -v dc_shell >/dev/null || { echo "dc_shell not found: source the setup file first"; exit 1; }
[ -d "$B" ] || { echo "No synthesis results found in $PKG"; exit 1; }
export B="$(cd "$B" && pwd)"; O="$B/more_$(date +%m%d_%H%M%S)"; mkdir -p "$O"; S="$O/summary.txt"
say() { echo "$@" | tee -a "$S"; }
say "host=$(hostname)  $(date '+%F %T')  results=$(basename "$B")"
say "--- area at 2.0 ns (um2)"
for v in B0 X1 X2 X3; do r="$B/${v}_2.0/area.rpt"
  say "$v $(awk -F: '/^Total cell area/{t=$2} /^Combinational area/{c=$2} /^Noncombinational area/{n=$2} END{printf "total=%.0f combinational=%.0f sequential=%.0f", t, c, n}' "$r" 2>/dev/null)"
done
say "--- area by unit at 2.0 ns (um2)"
for v in B0 X1 X2 X3; do say "[$v]"
  awk '$2+0>0 && ($1 ~ /^dut(\/[^\/ ]+)?$/ || ($1 ~ /^dut\// && $1 ~ /(xq|regf|mdu)[^\/]*$/)) {print "  " $1, $2}' "$B/${v}_2.0/area.rpt" 2>/dev/null | tee -a "$S"
done
say "--- why the first summary had no area column (last errors in dc.log)"
grep -n '^Error' "$B/X3_2.0/dc.log" 2>/dev/null | tail -3 | cut -c1-200 | tee -a "$S"
echo ">>> reading the synthesized netlists in Design Compiler ..."
( cd "$O" && timeout 7200 dc_shell -f "$PKG/syn_more.tcl" > dc.log 2>&1 < /dev/null )
if grep -q '^MORE ' "$O/dc.log"; then grep '^MORE ' "$O/dc.log" | cut -c6- | cut -c1-260 | tee -a "$S"
else say "Design Compiler step failed:"; grep -n -E '^Error|[Ll]icense' "$O/dc.log" | head -8 | cut -c1-200 | tee -a "$S"; fi
say "reports: $O"
echo; echo "================ SUMMARY ================"; cat "$S"
