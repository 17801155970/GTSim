#!/usr/bin/env bash
set -euo pipefail

source=/mnt/e/ppu/GTSim-ppu
input=/mnt/e/ppu/bm-gtsim-review-20261127
result=$input/kvd-effective-validation
probe=/mnt/e/ppu/issue6-kvd-review
mkdir -p "$result/profile/ppu15" "$result/tmp"
export TMPDIR="$result/tmp" PYTHONDONTWRITEBYTECODE=1
cmake -S "$source" -B "$result/build" -DCMAKE_BUILD_TYPE=Release > "$result/configure.log"
cmake --build "$result/build" -j4 > "$result/build.log" 2>&1
sed 's/^local_cache_bytes=1572864$/local_cache_bytes=655360/' "$source/configs/ppu15/device.cfg" \
    > "$result/profile/ppu15/device.cfg"

for name in cold_read store_read; do
    "$result/build/gtsim_ir" < "$probe/$name.dag" > "$result/$name.log"
done

(ctest --test-dir "$result/build" --output-on-failure -j4 | tee "$result/ctest.log") &
test_pid=$!
for size in 64 128 192; do
    GTSIM_CONFIG_DIR="$source/configs" "$result/build/gtsim_ir" \
        < "$input/cache-$size.dag" > "$result/default-$size.log"
    GTSIM_CONFIG_DIR="$result/profile" "$result/build/gtsim_ir" \
        < "$input/cache-$size.dag" > "$result/ce640-$size.log"
done
for mode in aiu_on aiu_off; do
    gzip -dc "$source/tests/data/tilelang/$mode.json.gz" > "$result/$mode.json"
    python3 "$source/scripts/gtsim_tilelang.py" "$result/$mode.json" --sim "$result/build/gtsim_ir" \
        --report "$result/$mode.report.json" --timeline "$result/$mode.tsv" > "$result/$mode.log"
done
wait "$test_pid"
