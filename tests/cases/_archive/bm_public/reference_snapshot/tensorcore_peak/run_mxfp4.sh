#!/usr/bin/env bash
set -uo pipefail

DEVICE="${DEVICE:-7}"
ARCH="${ARCH:-sm_89}"

NVCC="${NVCC:-nvcc}"
PPU_SMI_BIN="${PPU_SMI_BIN:-ppu-smi}"
ACU_BIN="${ACU_BIN:-acu}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${ROOT_DIR}/build"
RESULT_DIR="${ROOT_DIR}/results_v2"

mkdir -p "${BUILD_DIR}" "${RESULT_DIR}"

EXE="${BUILD_DIR}/mxfp4_peak"
RESULT_LOG="${RESULT_DIR}/mxfp4_result.log"
PPU_SMI_LOG="${RESULT_DIR}/ppu_smi_device${DEVICE}.log"
ACU_PREFIX="${RESULT_DIR}/mxfp4_acu"
ACU_LOG="${RESULT_DIR}/mxfp4_acu.log"

echo "========================================"
echo "MXFP4 TensorCore Peak"
echo "Physical DEVICE=${DEVICE}"
echo "ARCH=${ARCH}"
echo "========================================"

export CUDA_VISIBLE_DEVICES="${DEVICE}"

echo
echo "[BUILD] mxfp4_peak.cu"

"${NVCC}" \
    -O3 \
    -std=c++17 \
    -arch="${ARCH}" \
    "${ROOT_DIR}/mxfp4_peak.cu" \
    -o "${EXE}"

if [[ $? -ne 0 ]]; then
    echo "[ERROR] build failed"
    exit 1
fi

echo "[BUILD] success: ${EXE}"

rm -f "${PPU_SMI_LOG}"

echo
echo "[PPU-SMI] monitoring physical PPU ${DEVICE}"
echo "[PPU-SMI] log: ${PPU_SMI_LOG}"

env -u CUDA_VISIBLE_DEVICES \
    "${PPU_SMI_BIN}" dmon \
    -i "${DEVICE}" \
    -s pucv \
    -d 1 \
    -o DT \
    -f "${PPU_SMI_LOG}" \
    >/dev/null 2>&1 &

PPU_SMI_PID=$!

cleanup() {
    if kill -0 "${PPU_SMI_PID}" 2>/dev/null; then
        kill "${PPU_SMI_PID}" 2>/dev/null || true
        wait "${PPU_SMI_PID}" 2>/dev/null || true
    fi
}

trap cleanup EXIT INT TERM

sleep 2

echo
echo "========================================"
echo "[BENCHMARK START] $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"

"${EXE}" 2>&1 | tee "${RESULT_LOG}"
bench_status=${PIPESTATUS[0]}

echo
echo "========================================"
echo "[BENCHMARK END] $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"

if [[ ${bench_status} -ne 0 ]]; then
    echo "[ERROR] benchmark failed"
    exit ${bench_status}
fi

sleep 2

echo
echo "[ACU] collecting one-kernel detailed report"

if command -v "${ACU_BIN}" >/dev/null 2>&1; then

    rm -f "${ACU_LOG}"

    ACU_EXTRA_ARGS="${ACU_EXTRA_ARGS:---set=detailed --page raw}"

    # shellcheck disable=SC2086
    ACU_MODE=1 \
    "${ACU_BIN}" \
        -o "${ACU_PREFIX}" \
        -f \
        ${ACU_EXTRA_ARGS} \
        "${EXE}" \
        2>&1 | tee "${ACU_LOG}"

else
    echo "[WARN] ACU not found: ${ACU_BIN}" | tee "${ACU_LOG}"
fi

sleep 2

cleanup
trap - EXIT INT TERM

echo
echo "========================================"
echo "DONE"
echo "Result    : ${RESULT_LOG}"
echo "PPU-SMI   : ${PPU_SMI_LOG}"
echo "ACU log   : ${ACU_LOG}"
echo "ACU prefix: ${ACU_PREFIX}"
echo "========================================"
