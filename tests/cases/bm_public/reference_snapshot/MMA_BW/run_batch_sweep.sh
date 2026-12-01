#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEVICE="${DEVICE:-5}"
DTYPE="${DTYPE:-fp16}"
M="${M:-64}"
N="${N:-64}"
K="${K:-16384}"
BATCHES="${BATCHES:-1,2,4,8,16,32,64,128,256,512}"
LAYOUTS="${LAYOUTS:-rr}"
WARMUP_SEC="${WARMUP_SEC:-2.0}"
MEASURE_TARGET_SEC="${MEASURE_TARGET_SEC:-0.5}"
PYTHON="${PYTHON:-python3}"
PPU_SMI_BIN="${PPU_SMI_BIN:-ppu-smi}"

STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_NAME="sweep_${DTYPE}_m${M}_n${N}_k${K}_card${DEVICE}_${STAMP}"
RUN_DIR="${ROOT_DIR}/results/${RUN_NAME}"
LOG_DIR="${RUN_DIR}/logs"
SNAPSHOT_DIR="${RUN_DIR}/snapshot"
mkdir -p "${LOG_DIR}" "${SNAPSHOT_DIR}"

cp -a \
    "${ROOT_DIR}/mma_bandwidth.py" \
    "${ROOT_DIR}/mma_batch_sweep.py" \
    "${ROOT_DIR}/run_batch_sweep.sh" \
    "${SNAPSHOT_DIR}/"

RUN_LOG="${LOG_DIR}/sweep.log"
MONITOR_LOG="${LOG_DIR}/ppu_smi_card${DEVICE}_pucv.log"
JSON_OUTPUT="${RUN_DIR}/sweep_results.json"
META_LOG="${RUN_DIR}/run_metadata.txt"

{
    echo "run_name=${RUN_NAME}"
    echo "run_dir=${RUN_DIR}"
    echo "device=${DEVICE}"
    echo "dtype=${DTYPE}"
    echo "shape=${M}x${N}x${K}"
    echo "batches=${BATCHES}"
    echo "layouts=${LAYOUTS}"
    echo "warmup_sec=${WARMUP_SEC}"
    echo "start_time=$(date '+%F %T %z')"
    sha256sum \
        "${ROOT_DIR}/mma_bandwidth.py" \
        "${ROOT_DIR}/mma_batch_sweep.py" \
        "${ROOT_DIR}/run_batch_sweep.sh"
} > "${META_LOG}"

MONITOR_PID=""
cleanup_monitor() {
    if [[ -n "${MONITOR_PID}" ]] && kill -0 "${MONITOR_PID}" 2>/dev/null; then
        kill "${MONITOR_PID}" 2>/dev/null || true
        wait "${MONITOR_PID}" 2>/dev/null || true
    fi
}
trap cleanup_monitor EXIT INT TERM

"${PPU_SMI_BIN}" dmon \
    -i "${DEVICE}" -s pucv -d 1 -o DT -f "${MONITOR_LOG}" \
    >/dev/null 2>&1 &
MONITOR_PID=$!
sleep 1

"${PYTHON}" -u "${ROOT_DIR}/mma_batch_sweep.py" \
    --device "${DEVICE}" \
    --m "${M}" --n "${N}" --k "${K}" \
    --dtype "${DTYPE}" \
    --batches "${BATCHES}" \
    --layouts "${LAYOUTS}" \
    --warmup-sec "${WARMUP_SEC}" \
    --measure-target-sec "${MEASURE_TARGET_SEC}" \
    --json-output "${JSON_OUTPUT}" \
    2>&1 | tee "${RUN_LOG}"

sleep 2
cleanup_monitor
MONITOR_PID=""
trap - EXIT INT TERM

{
    echo "end_time=$(date '+%F %T %z')"
    echo "json=${JSON_OUTPUT}"
} >> "${META_LOG}"

find "${RUN_DIR}" -type f ! -name checksums.sha256 -print0 \
    | sort -z \
    | xargs -0 sha256sum > "${RUN_DIR}/checksums.sha256"

echo "[DONE] RUN_DIR=${RUN_DIR}"
