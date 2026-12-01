#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0

source=/mnt/e/ppu/GTSim-ppu
result=/mnt/e/ppu/bm-gtsim-review-20261127/kvd-effective-validation
mkdir -p "$result/tmp"
export TMPDIR="$result/tmp" PYTHONDONTWRITEBYTECODE=1
cmake -S "$source" -B "$result/build" -DCMAKE_BUILD_TYPE=Release > "$result/self-review-configure.log"
if [[ ${1:-} == reproduce ]]; then
    cmake --build "$result/build" --target portability_tests -j4 > "$result/self-review-build.log" 2>&1
    ctest --test-dir "$result/build" -R '^(global_payload_replay|partial_writeback)$' --output-on-failure \
        | tee "$result/self-review-before.log"
else
    cmake --build "$result/build" -j4 > "$result/self-review-build.log" 2>&1
    ctest --test-dir "$result/build" -j4 --output-on-failure | tee "$result/self-review-ctest.log"
fi
