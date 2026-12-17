# shared by run_block.sh and run_full.sh; WANT is a shell pattern of the programs to prepare
export PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ORIG="${ORIG:-$(cd "$PKG/.." && pwd)/cvw}"
export WXQ="${WXQ:-$(cd "$PKG/.." && pwd)/cvw_x3}"
export WALLY="$WXQ" RISCV="${RISCV:-/nonexistent}" LC_ALL=C
command -v vcs >/dev/null || { echo "vcs not found: source the setup file first"; exit 1; }
if [ ! -d "$WXQ" ]; then
  echo ">>> Creating patched copy $WXQ"
  cp -r "$ORIG" "$WXQ" && (cd "$WXQ" && patch -p1 -s < "$PKG/xq.patch") || { echo "Could not create or patch $WXQ"; exit 1; }
fi
[ -f "$WXQ/src/mdu/xqldmac.sv" ] || { echo "$WXQ exists but is not patched; rename it and rerun"; exit 1; }
B="$PKG/build_$(basename "$0" .sh)_$(date +%m%d_%H%M%S)"; mkdir -p "$B/prog"; SUM="$B/summary.txt"; NFAIL=0
say() { echo "$@" | tee -a "$SUM"; }
fail() { NFAIL=$((NFAIL+1)); say "[FAIL] $*"; }
say "host=$(hostname)  $(date '+%F %T')  patch=$(md5sum < "$PKG/xq.patch" | cut -c1-8)"
for b in "$PKG"/tests/*.bin; do n=$(basename "$b" .bin); case $n in $WANT) ;; *) continue;; esac
  cp "$PKG/tests/$n.elfhead" "$B/prog/$n.elf"; touch -d 2020-01-01 "$B/prog/$n.elf"; od -An -v -tx8 -w8 "$b" | tr -d " " > "$B/prog/$n.elf.memfile"
  cp "$PKG/tests/$n.addr" "$B/prog/$n.elf.objdump.addr"; cp "$PKG/tests/$n.lab" "$B/prog/$n.elf.objdump.lab"; done
find "$WXQ/src" -name '*.sv' ! -name cvw.sv ! -name rom1p1r_128x64.sv ! -name ram2p1r1wbe_128x64.sv \
  ! -name rom1p1r_128x32.sv ! -name ram2p1r1wbe_2048x64.sv | sort > "$B/src.f"
find "$WXQ/testbench/common" -name '*.sv' | sort >> "$B/src.f"
compile() {   # name, config dir, defines...
  local n=$1 cfg=$2; shift 2; mkdir -p "$B/hw_$n"; cd "$B/hw_$n" || return 1
  timeout 3600 vcs -full64 -sverilog -lca -ntb_opts sensitive_dyn +vc -Mupdate -suppress +warn -top testbench "$@" \
    +incdir+"$cfg" +incdir+"$WXQ/config/shared" +incdir+"$WXQ/tests" +incdir+"$WXQ/testbench" +incdir+"$WXQ/src" \
    "$WXQ/src/cvw.sv" "$WXQ/testbench/testbench.sv" -f "$B/src.f" -o simv -l compile.log > stdout.log 2>&1 < /dev/null
  [ -x simv ]
}
compile_error() { cat "$B/hw_$1/compile.log" "$B/hw_$1/stdout.log" 2>/dev/null | grep -A8 -m4 -E '^Error|fatal error|undefined reference|[Ll]icense' | head -40 | tee -a "$SUM"; }
run() {       # run name, hardware, program
  local d="$B/run_$1" t0=$SECONDS; mkdir -p "$d"; cd "$d" || return
  timeout 259200 "$B/hw_$2/simv" +TEST="$3" +ElfFile="$B/prog/$3.elf" -no_save +vcs+lic+wait -l run.log > stdout.log 2>&1 < /dev/null
  echo $((SECONDS-t0)) > time.txt
}
check() {     # run name -> PASS/FAIL line and any result lines
  local l="$B/run_$1/run.log"
  if grep -q 'All tests ran without failures' "$l" 2>/dev/null; then say "[PASS] $1 ($(cat "$B/run_$1/time.txt")s)"
  else fail "$1, see $l"; tail -12 "$l" 2>/dev/null | cut -c1-200 | tee -a "$SUM"; fi
  grep -a -h -E '^(hazard:|random:|fused:|OP )' "$l" 2>/dev/null | sed 's/ outputs=[0-9]*//; s/ wrong=0//' | tee -a "$SUM"
}
throttle() { while [ "$(jobs -rp | wc -l)" -ge "${JOBS:-8}" ]; do sleep 1; done; }
trap 'kill 0' INT
finish() { say "FAILURES=$NFAIL   logs: $B"; echo; echo "================ SUMMARY ================"; cat "$SUM"; }
