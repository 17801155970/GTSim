#!/usr/bin/env bash
set -uo pipefail

# ============================================================
# Config
# ============================================================

# 默认使用物理 PPU 7
# 换卡：
#   DEVICE=3 ./run_all.sh
DEVICE="${DEVICE:-7}"

ARCH="${ARCH:-sm_89}"
NVCC="${NVCC:-nvcc}"
PYTHON="${PYTHON:-python3}"
PPU_SMI_BIN="${PPU_SMI_BIN:-ppu-smi}"
ACU_BIN="${ACU_BIN:-acu}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${ROOT_DIR}/build"
RESULT_DIR="${ROOT_DIR}/results"

mkdir -p "${BUILD_DIR}" "${RESULT_DIR}"

# benchmark 只使用指定物理 PPU
export CUDA_VISIBLE_DEVICES="${DEVICE}"

CASES=(
  "fp16:TEST_FP16"
  "bf16:TEST_BF16"
  "tf32:TEST_TF32"
  "fp8_e4m3:TEST_FP8_E4M3"
  "fp8_e5m2:TEST_FP8_E5M2"
  "int8:TEST_INT8"
)

echo "========================================"
echo "TensorCore Peak Benchmark"
echo "Physical PPU DEVICE=${DEVICE}"
echo "ARCH=${ARCH}"
echo "ROOT=${ROOT_DIR}"
echo "========================================"


# ============================================================
# Start ONE global PPU-SMI monitor
# ============================================================

PPU_SMI_LOG="${RESULT_DIR}/ppu_smi_device${DEVICE}.log"

rm -f "${PPU_SMI_LOG}"

echo
echo "[PPU-SMI] Start monitoring physical PPU ${DEVICE}"
echo "[PPU-SMI] Log: ${PPU_SMI_LOG}"

# 清除 CUDA_VISIBLE_DEVICES：
# ppu-smi 使用真实物理设备编号
env -u CUDA_VISIBLE_DEVICES \
    "${PPU_SMI_BIN}" dmon \
    -i "${DEVICE}" \
    -s pucv \
    -d 1 \
    -o DT \
    -f "${PPU_SMI_LOG}" \
    >/dev/null 2>&1 &

PPU_SMI_PID=$!

echo "[PPU-SMI] PID=${PPU_SMI_PID}"


# ============================================================
# Cleanup
# 无论正常退出还是 Ctrl+C，都停止 ppu-smi
# ============================================================

cleanup() {

    echo
    echo "[PPU-SMI] stopping..."

    if kill -0 "${PPU_SMI_PID}" 2>/dev/null; then
        kill "${PPU_SMI_PID}" 2>/dev/null || true
        wait "${PPU_SMI_PID}" 2>/dev/null || true
    fi

    echo "[PPU-SMI] stopped"
}

trap cleanup EXIT INT TERM


# 先采几秒 idle
sleep 2


# ============================================================
# Build
# ============================================================

for item in "${CASES[@]}"; do

    name="${item%%:*}"
    macro="${item##*:}"

    echo
    echo "========================================"
    echo "[BUILD] ${name}"
    echo "========================================"

    "${NVCC}" \
        -O3 \
        -std=c++17 \
        -arch="${ARCH}" \
        -D"${macro}" \
        "${ROOT_DIR}/tensor_peak.cu" \
        -o "${BUILD_DIR}/tensor_peak_${name}"

    if [[ $? -ne 0 ]]; then
        echo "[ERROR] Build failed: ${name}"
        exit 1
    fi

done


# ============================================================
# ACU
# ============================================================

run_acu() {

    local out_prefix="$1"
    shift

    local logfile="${out_prefix}_acu.log"

    if ! command -v "${ACU_BIN}" >/dev/null 2>&1; then

        echo "[WARN] ACU not found: ${ACU_BIN}" \
            | tee "${logfile}"

        return 0
    fi

    echo
    echo "[ACU] $*" | tee "${logfile}"

    local extra="${ACU_EXTRA_ARGS:---set=detailed --page raw}"

    # shellcheck disable=SC2086
    ACU_MODE=1 \
    "${ACU_BIN}" \
        -o "${out_prefix}" \
        -f \
        ${extra} \
        "$@" \
        2>&1 | tee -a "${logfile}"
}


# ============================================================
# CUDA TensorCore cases
# ============================================================

run_cuda_case() {

    local name="$1"

    local exe="${BUILD_DIR}/tensor_peak_${name}"
    local dir="${RESULT_DIR}/${name}"

    mkdir -p "${dir}"

    echo
    echo "############################################################"
    echo "CASE START: ${name}"
    echo "TIME: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "############################################################"

    "${exe}" \
        2>&1 | tee "${dir}/result.log"

    bench_status=${PIPESTATUS[0]}

    echo
    echo "CASE END: ${name}"
    echo "TIME: $(date '+%Y-%m-%d %H:%M:%S')"

    if [[ ${bench_status} -ne 0 ]]; then
        echo "[ERROR] benchmark failed: ${name}"
        return "${bench_status}"
    fi

    # ACU 单独执行
    run_acu \
        "${dir}/${name}" \
        "${exe}"

    # case 之间留一点时间，方便看功耗下降
    sleep 2
}


# ============================================================
# Run CUDA cases
# ============================================================

for item in "${CASES[@]}"; do

    name="${item%%:*}"

    run_cuda_case "${name}"

done


# ============================================================
# MXFP4
# ============================================================

name="mxfp4"
dir="${RESULT_DIR}/${name}"

mkdir -p "${dir}"

echo
echo "############################################################"
echo "CASE START: MXFP4"
echo "TIME: $(date '+%Y-%m-%d %H:%M:%S')"
echo "############################################################"

"${PYTHON}" \
    "${ROOT_DIR}/mxfp4_peak.py" \
    2>&1 | tee "${dir}/result.log"

bench_status=${PIPESTATUS[0]}

echo
echo "CASE END: MXFP4"
echo "TIME: $(date '+%Y-%m-%d %H:%M:%S')"


if [[ ${bench_status} -ne 0 ]]; then

    echo "[ERROR] MXFP4 benchmark failed"

else

    run_acu \
        "${dir}/${name}" \
        "${PYTHON}" \
        "${ROOT_DIR}/mxfp4_peak.py"

fi


# 最后再记录几秒 idle
sleep 3


echo
echo "========================================"
echo "ALL DONE"
echo "Benchmark results:"
echo "${RESULT_DIR}"
echo
echo "PPU-SMI:"
echo "${PPU_SMI_LOG}"
echo "========================================"