#!/bin/bash
# Data cache design-space exploration on the real ResNet-18 block (X3 hardware).
#   block_X3   : reuses each weight row across pixels      block_X3nb : original loop order, one pixel at a time
# GCC-built programs. Put this file in rtl_gcc and run:  bash rtl_gcc/sweep_gcc.sh
WANT="block_X3*"; export JOBS="${JOBS:-6}"
. "$(dirname "$0")/common.sh"
D="+define+XQMAC8 +define+XREQUANT +define+XQLDMAC"
#      name            ways  way_bytes  line_bits  ram_latency
CFGS="04K_4w_64B       4     1024       512        0
08K_4w_64B       4     2048       512        0
16K_4w_64B       4     4096       512        0
32K_4w_64B       4     8192       512        0
64K_4w_64B       4     16384      512        0
16K_1w_64B       1     16384      512        0
16K_2w_64B       2     8192       512        0
16K_8w_64B       8     2048       512        0
16K_4w_32B       4     4096       256        0
16K_4w_128B      4     4096       1024       0
16K_4w_64B_lat4  4     4096       512        4
64K_4w_64B_lat4  4     16384      512        4"
NAMES=$(echo "$CFGS" | awk '{print $1}')
echo ">>> compiling $(echo "$NAMES" | wc -l) cache configurations ..."
while read n w wb lb lat; do
  c="$B/cfg_$n"; mkdir -p "$c"
  sed -E "s/(DCACHE_NUMWAYS *= *)[^;]*;/\1 32'd$w;/; s/(DCACHE_WAYSIZEINBYTES *= *)[^;]*;/\1 32'd$wb;/; s/(DCACHE_LINELENINBITS *= *)[^;]*;/\1 32'd$lb;/; s/(RAM_LATENCY *= *)[^;]*;/\1 32'd$lat;/" "$PKG/config/rv64imc/config.vh" > "$c/config.vh"
  throttle; compile "$n" "$c" $D &
done <<< "$CFGS"; wait
for n in $NAMES; do [ -x "$B/hw_$n/simv" ] || { fail "$n: VCS compile failed"; compile_error $n | head -8; }; done
echo ">>> running, 6 at a time ..."
for n in $NAMES; do for p in block_X3 block_X3nb; do [ -x "$B/hw_$n/simv" ] || continue; throttle; run "${n}__$p" $n $p & done; done; wait
CSV="$B/sweep.csv"; echo "cache,program,cycles,instret,CPI,dmiss,dstall" > "$CSV"
for n in $NAMES; do for p in block_X3 block_X3nb; do l="$B/run_${n}__$p/run.log"; [ -x "$B/hw_$n/simv" ] || continue
  grep -q 'All tests ran without failures' "$l" 2>/dev/null || { fail "$n $p, see $l"; tail -5 "$l" 2>/dev/null | cut -c1-160 | tee -a "$SUM"; continue; }
  grep -a '^OP block' "$l" | sed -E 's/.* cycles=([0-9]+) instret=([0-9]+).* dmiss=([0-9]+) dstall=([0-9]+).*/\1 \2 \3 \4/' | awk -v n=$n -v p=$p '{printf "%s,%s,%d,%d,%.3f,%d,%d\n",n,p,$1,$2,$1/$2,$3,$4}' >> "$CSV"
done; done
tr ',' ' ' < "$CSV" | tee -a "$SUM"
finish
