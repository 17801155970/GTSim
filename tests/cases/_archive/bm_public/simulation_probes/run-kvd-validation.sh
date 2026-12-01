#!/usr/bin/env bash
set -euo pipefail

source=/mnt/e/ppu/GTSim-ppu
input=/mnt/e/ppu/bm-gtsim-review-20261127
result=$input/kvd-validation
mkdir -p "$result/profile/ppu15"
cmake -S "$source" -B "$result/build" -DCMAKE_BUILD_TYPE=Release > "$result/configure.log"
cmake --build "$result/build" --target gtsim_ir -j4 > "$result/build.log" 2>&1
sed 's/^local_cache_bytes=1572864$/local_cache_bytes=655360/' "$source/configs/ppu15/device.cfg" \
    > "$result/profile/ppu15/device.cfg"

for size in 64 128 192; do
    GTSIM_CONFIG_DIR="$source/configs" "$result/build/gtsim_ir" \
        --residency "$result/default-$size.residency.tsv" < "$input/cache-$size.dag" > "$result/default-$size.log"
    GTSIM_CONFIG_DIR="$result/profile" "$result/build/gtsim_ir" \
        --residency "$result/ce640-$size.residency.tsv" < "$input/cache-$size.dag" > "$result/ce640-$size.log"
done

for log in "$result"/default-*.log "$result"/ce640-*.log; do
    echo "${log##*/}"
    grep -E '^(KVD cache [0-3] request|Local cache 0 request|Device cache request|Finished:)' "$log"
done
