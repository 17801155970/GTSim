#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# User configurable
# ============================================================

PYTHON="${PYTHON:-python3}"

# PyTorch 在容器中看到的逻辑 device
CUDA_DEVICE="${CUDA_DEVICE:-0}"

# ppu-smi 实际监控的 device
PPU_SMI_DEVICE="${PPU_SMI_DEVICE:-7}"

PPU_SMI_BIN="${PPU_SMI_BIN:-ppu-smi}"
ACU_BIN="${ACU_BIN:-acu}"

# run: 普通 benchmark
# acu: benchmark + ACU
MODE="${MODE:-run}"

CASE_IDX="${CASE_IDX:--1}"

WARMUP="${WARMUP:-10}"
ITERS="${ITERS:-10}"

# 为避免 FA 太短导致 ppu-smi 采不到，
# 每个 case 至少持续这么久。
MIN_RUNTIME_SEC="${MIN_RUNTIME_SEC:-2}"

MAX_ITERS="${MAX_ITERS:-200000}"


# ============================================================
# Paths
# ============================================================

ROOT_DIR="$(
    cd "$(dirname "${BASH_SOURCE[0]}")"
    pwd
)"

TEST_SCRIPT="${ROOT_DIR}/test_flash_attention_fa3.py"

LOG_DIR="${ROOT_DIR}/logs/fa3"
ACU_DIR="${ROOT_DIR}/acu_fa3"

mkdir -p \
    "${LOG_DIR}" \
    "${ACU_DIR}"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

SMI_LOG="${LOG_DIR}/ppu_smi_fa3_dev${PPU_SMI_DEVICE}_${TIMESTAMP}.log"


# ============================================================
# Start ppu-smi
# ============================================================

echo "============================================================"
echo "FA3 Benchmark"
echo "============================================================"
echo "MODE             : ${MODE}"
echo "CUDA device      : ${CUDA_DEVICE}"
echo "PPU-SMI device   : ${PPU_SMI_DEVICE}"
echo "PPU-SMI log      : ${SMI_LOG}"
echo "Warmup           : ${WARMUP}"
echo "Iters            : ${ITERS}"
echo "Min runtime      : ${MIN_RUNTIME_SEC}s"
echo "============================================================"


"${PPU_SMI_BIN}" dmon \
    -i "${PPU_SMI_DEVICE}" \
    -s pucv \
    -d 1 \
    -o DT \
    -f "${SMI_LOG}" &

SMI_PID=$!


# ============================================================
# Cleanup
# ============================================================

cleanup() {
    if kill -0 "${SMI_PID}" 2>/dev/null; then
        kill "${SMI_PID}" 2>/dev/null || true
        wait "${SMI_PID}" 2>/dev/null || true
    fi
}

trap cleanup EXIT INT TERM


# 先让 ppu-smi 至少写入一条 idle 数据
sleep 1

if ! kill -0 "${SMI_PID}" 2>/dev/null; then
    echo "[ERROR] ppu-smi dmon failed to start."
    exit 1
fi


# ============================================================
# Python arguments
# ============================================================

ARGS=(
    --device "${CUDA_DEVICE}"
    --warmup "${WARMUP}"
    --iters "${ITERS}"
    --min-runtime-sec "${MIN_RUNTIME_SEC}"
    --max-iters "${MAX_ITERS}"
)

if [[ "${CASE_IDX}" -ge 0 ]]; then
    ARGS+=(
        --case-idx "${CASE_IDX}"
    )
fi


# ============================================================
# Run
# ============================================================

if [[ "${MODE}" == "run" ]]; then

    "${PYTHON}" \
        "${TEST_SCRIPT}" \
        "${ARGS[@]}"

elif [[ "${MODE}" == "acu" ]]; then

    ACU_OUTPUT="${ACU_DIR}/PPU_FA3_${TIMESTAMP}"

    echo "ACU output       : ${ACU_OUTPUT}"
    echo "============================================================"

    "${ACU_BIN}" \
        --profile-from-start off \
        --set=full \
        --target-processes all \
        -o "${ACU_OUTPUT}" \
        -f \
        "${PYTHON}" \
        "${TEST_SCRIPT}" \
        "${ARGS[@]}" \
        --profile

else

    echo "[ERROR] Unknown MODE=${MODE}"
    echo "Supported MODE: run / acu"
    exit 1

fi


echo
echo "============================================================"
echo "FA3 benchmark finished"
echo "PPU-SMI log:"
echo "${SMI_LOG}"
echo "============================================================"