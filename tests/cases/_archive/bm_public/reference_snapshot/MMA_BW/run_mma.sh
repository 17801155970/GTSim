#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

DEVICE="${DEVICE:-5}"
DTYPE="${DTYPE:-fp16}"
M="${M:-64}"
N="${N:-64}"
K="${K:-16384}"
BATCH="${BATCH:-1}"
A_LAYOUT="${A_LAYOUT:-row}"
B_LAYOUT="${B_LAYOUT:-row}"
WARMUP_SEC="${WARMUP_SEC:-2.0}"
MEASURE_ITERS="${MEASURE_ITERS:-1000}"
PYTHON="${PYTHON:-python3}"
ACU_BIN="${ACU_BIN:-acu}"
PPU_SMI_BIN="${PPU_SMI_BIN:-ppu-smi}"

STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_NAME="mma_${DTYPE}_m${M}_n${N}_k${K}_b${BATCH}_layout${A_LAYOUT}_${B_LAYOUT}_card${DEVICE}_${STAMP}"
RUN_DIR="${ROOT_DIR}/results/${RUN_NAME}"
ACU_DIR="${RUN_DIR}/acu"
CSV_DIR="${RUN_DIR}/csv"
LOG_DIR="${RUN_DIR}/logs"
SNAPSHOT_DIR="${RUN_DIR}/snapshot"

mkdir -p "${ACU_DIR}" "${CSV_DIR}" "${LOG_DIR}" "${SNAPSHOT_DIR}"
cp -a "${ROOT_DIR}/mma_bandwidth.py" "${ROOT_DIR}/run_mma.sh" "${SNAPSHOT_DIR}/"

BENCH_LOG="${LOG_DIR}/benchmark.log"
ACU_LOG="${LOG_DIR}/acu.log"
CONVERT_LOG="${LOG_DIR}/acu_convert.log"
MONITOR_LOG="${LOG_DIR}/ppu_smi_card${DEVICE}_pucv.log"
META_LOG="${RUN_DIR}/run_metadata.txt"
ACU_OUTPUT="${ACU_DIR}/PPU_${RUN_NAME}"

COMMON_ARGS=(
    --device "${DEVICE}"
    --m "${M}"
    --n "${N}"
    --k "${K}"
    --batch "${BATCH}"
    --a-layout "${A_LAYOUT}"
    --b-layout "${B_LAYOUT}"
    --dtype "${DTYPE}"
    --warmup-sec "${WARMUP_SEC}"
)

{
    echo "run_name=${RUN_NAME}"
    echo "run_dir=${RUN_DIR}"
    echo "device=${DEVICE}"
    echo "dtype=${DTYPE}"
    echo "shape=${M}x${N}x${K}"
    echo "batch=${BATCH}"
    echo "a_layout=${A_LAYOUT}"
    echo "b_layout=${B_LAYOUT}"
    echo "warmup_sec=${WARMUP_SEC}"
    echo "start_time=$(date '+%F %T %z')"
    echo "acu_clock_control=none"
    sha256sum "${ROOT_DIR}/mma_bandwidth.py" "${ROOT_DIR}/run_mma.sh"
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
    -i "${DEVICE}" \
    -s pucv \
    -d 1 \
    -o DT \
    -f "${MONITOR_LOG}" \
    >/dev/null 2>&1 &
MONITOR_PID=$!
sleep 1

if ! kill -0 "${MONITOR_PID}" 2>/dev/null; then
    echo "[ERROR] ppu-smi monitor failed to start" | tee "${BENCH_LOG}"
    exit 1
fi

echo "[INFO] Ordinary benchmark on physical card ${DEVICE}" | tee "${BENCH_LOG}"
"${PYTHON}" "${ROOT_DIR}/mma_bandwidth.py" \
    "${COMMON_ARGS[@]}" \
    --measure-iters "${MEASURE_ITERS}" \
    2>&1 | tee -a "${BENCH_LOG}"

echo "[INFO] ACU profiling exactly one formal GEMM operation" | tee "${ACU_LOG}"
"${ACU_BIN}" \
    --devices "${DEVICE}" \
    --clock-control none \
    --profile-from-start off \
    --set=full \
    --target-processes all \
    -o "${ACU_OUTPUT}" \
    -f \
    "${PYTHON}" "${ROOT_DIR}/mma_bandwidth.py" \
    "${COMMON_ARGS[@]}" \
    --measure-iters 0 \
    --profile \
    2>&1 | tee -a "${ACU_LOG}"
ACU_STATUS=${PIPESTATUS[0]}
ACU_END_TIME="$(date '+%F %T %z')"

sleep 5
cleanup_monitor
MONITOR_PID=""
trap - EXIT INT TERM

CONVERT_STATUS=0
REPORT="${ACU_OUTPUT}.acurep"
CSV_PATH="${CSV_DIR}/PPU_${RUN_NAME}_raw.csv"
if [[ ! -f "${REPORT}" ]]; then
    echo "[ERROR] Missing ACU report: ${REPORT}" | tee "${CONVERT_LOG}"
    CONVERT_STATUS=1
else
    echo "[INFO] Converting ${REPORT} -> ${CSV_PATH}" | tee "${CONVERT_LOG}"
    if ! "${ACU_BIN}" -i "${REPORT}" --page raw --csv --csv-file "${CSV_PATH}" \
        2>&1 | tee -a "${CONVERT_LOG}"; then
        CONVERT_STATUS=1
    fi
fi

{
    echo "acu_end_time=${ACU_END_TIME}"
    echo "monitor_end_time=$(date '+%F %T %z')"
    echo "acu_exit_status=${ACU_STATUS}"
    echo "convert_exit_status=${CONVERT_STATUS}"
    echo "report=${REPORT}"
    echo "csv=${CSV_PATH}"
} >> "${META_LOG}"

find "${RUN_DIR}" -type f ! -name checksums.sha256 -print0 \
    | sort -z \
    | xargs -0 sha256sum > "${RUN_DIR}/checksums.sha256"

echo "[DONE] RUN_DIR=${RUN_DIR}"
if (( ACU_STATUS != 0 )); then
    exit "${ACU_STATUS}"
fi
exit "${CONVERT_STATUS}"
