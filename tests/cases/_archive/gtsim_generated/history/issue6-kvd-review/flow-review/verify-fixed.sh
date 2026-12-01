#!/usr/bin/env bash
set -euo pipefail
root=/mnt/e/ppu/issue6-kvd-review/flow-review
mkdir -p "$root/fixed"
sed 's|#include "memory.h"|#include "/mnt/e/ppu/GTSim-ppu/include/memory.h"|' \
    "$root/repeat_eviction.cpp" > "$root/fixed/repeat_eviction.cpp"
g++ -std=c++17 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
    "$root/fixed/repeat_eviction.cpp" -o "$root/fixed/repeat_eviction"
"$root/fixed/repeat_eviction" > "$root/fixed/repeat_eviction.txt"
grep '^RESULT' "$root/fixed/repeat_eviction.txt"
g++ -std=c++17 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
    "$root/fixed/stress.cpp" -o "$root/fixed/stress"
"$root/fixed/stress" | tee "$root/fixed/stress.txt"
