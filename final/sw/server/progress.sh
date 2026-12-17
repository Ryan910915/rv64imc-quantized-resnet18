#!/bin/bash
# How far has run_full.sh got?  (37 operators in all)
cd "$(dirname "$0")" || exit 1
for l in build_run_full_*/run_full_*/run.log; do [ -f "$l" ] && echo "$l: $(grep -ac '^OP [0-9]' "$l")/37 operators, last: $(grep -a '^OP ' "$l" | tail -1 | cut -c1-90)"; done
