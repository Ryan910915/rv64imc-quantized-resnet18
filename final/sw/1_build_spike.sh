#!/bin/bash
# Build Spike with all custom instructions (xqmac8, xrequant, xqldmac, xqacc).  10 to 20 minutes.
# Usage: bash final/sw/1_build_spike.sh       Installs to ~/tools/spike-x3; your existing Spike is not touched.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="${SPIKE_SRC:-$HOME/tools/src/spike-x3}"; OUT="${SPIKE_OUT:-$HOME/tools/spike-x3}"
if [ ! -f "$SRC/riscv/insns/xqldmac.h" ]; then
  mkdir -p "$SRC"; cd "$SRC"; git init -q .
  git fetch -q --depth 1 https://github.com/riscv-software-src/riscv-isa-sim "$(cat "$HERE/spike/base_spike_commit.txt")"
  git checkout -q FETCH_HEAD; git apply "$HERE/spike/x3_custom_isa.patch"
fi
mkdir -p "$SRC/build"; cd "$SRC/build"
[ -f Makefile ] || ../configure --prefix="$OUT" > configure.log
make -j"${JOBS:-4}" > make.log 2>&1 || { tail -20 make.log; exit 1; }
make install > install.log 2>&1
echo "OK: $OUT/bin/spike"
