#!/usr/bin/env bash
set -uo pipefail

DEVICE="${DEVICE:-7}"
ARCH="${ARCH:-sm_89}"
NVCC="${NVCC:-nvcc}"
ACU_BIN="${ACU_BIN:-acu}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${ROOT_DIR}/build_v3"
RESULT_DIR="${ROOT_DIR}/results_v3/int16_mma"

mkdir -p "${BUILD_DIR}" "${RESULT_DIR}"

export CUDA_VISIBLE_DEVICES="${DEVICE}"

SRC="${ROOT_DIR}/mma_int16_probe.cu"
EXE="${BUILD_DIR}/mma_int16_probe"
BUILD_LOG="${RESULT_DIR}/build.log"
RUN_LOG="${RESULT_DIR}/result.log"

echo "========================================"
echo "INT16 MMA probe"
echo "DEVICE=${DEVICE}"
echo "ARCH=${ARCH}"
echo "========================================"

echo
echo "[1/3] Build candidate INT16 MMA"

set +e
"${NVCC}" \
    -O3 \
    -std=c++17 \
    -arch="${ARCH}" \
    -keep \
    "${SRC}" \
    -o "${EXE}" \
    2>&1 | tee "${BUILD_LOG}"
BUILD_STATUS=${PIPESTATUS[0]}
set -e

if [[ ${BUILD_STATUS} -ne 0 ]]; then
    echo
    echo "========================================"
    echo "RESULT: INT16 MMA candidate rejected at compile stage"
    echo "See: ${BUILD_LOG}"
    echo "========================================"
    exit 2
fi

echo
echo "[2/3] Run"

"${EXE}" 2>&1 | tee "${RUN_LOG}"
RUN_STATUS=${PIPESTATUS[0]}

if [[ ${RUN_STATUS} -ne 0 ]]; then
    echo
    echo "========================================"
    echo "RESULT: compiled, but failed at runtime"
    echo "See: ${RUN_LOG}"
    echo "========================================"
    exit "${RUN_STATUS}"
fi

echo
echo "[3/3] ACU"

if command -v "${ACU_BIN}" >/dev/null 2>&1; then
    "${ACU_BIN}" \
        -o "${RESULT_DIR}/int16_mma" \
        -f \
        --set=detailed \
        --page raw \
        "${EXE}" \
        2>&1 | tee "${RESULT_DIR}/acu.log"
else
    echo "[WARN] acu not found, skip ACU."
fi

echo
echo "========================================"
echo "DONE"
echo "Check assembly in:"
echo "  ${RESULT_DIR}"
echo
echo "Key question:"
echo "  Is there a real PPU MMA / TC instruction,"
echo "  or is it lowered into vector integer ops?"
echo "========================================"
