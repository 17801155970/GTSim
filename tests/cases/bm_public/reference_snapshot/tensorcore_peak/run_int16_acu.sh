#!/usr/bin/env bash
set -uo pipefail

# ============================================================
# Config
# ============================================================

DEVICE="${DEVICE:-7}"
ARCH="${ARCH:-sm_89}"
NVCC="${NVCC:-nvcc}"
PPU_SMI_BIN="${PPU_SMI_BIN:-ppu-smi}"
ACU_BIN="${ACU_BIN:-acu}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${ROOT_DIR}/build_v3"
RESULT_DIR="${ROOT_DIR}/results_v3"

mkdir -p "${BUILD_DIR}" "${RESULT_DIR}"

# CUDA sees physical PPU ${DEVICE} as logical device 0.
export CUDA_VISIBLE_DEVICES="${DEVICE}"

CASES=(
  "int16_mul:TEST_INT16_MUL"
  "int16xint8_dp2a:TEST_DP2A"
)

echo "========================================"
echo "INT16 / Mixed-Integer Benchmark"
echo "Physical PPU DEVICE=${DEVICE}"
echo "ARCH=${ARCH}"
echo "ROOT=${ROOT_DIR}"
echo "RESULT=${RESULT_DIR}"
echo "========================================"

# ============================================================
# Start ONE global PPU-SMI monitor
# ============================================================

PPU_SMI_LOG="${RESULT_DIR}/ppu_smi_device${DEVICE}.log"
rm -f "${PPU_SMI_LOG}"

PPU_SMI_PID=""

if command -v "${PPU_SMI_BIN}" >/dev/null 2>&1; then
    echo
    echo "[PPU-SMI] Start monitoring physical PPU ${DEVICE}"
    echo "[PPU-SMI] Log: ${PPU_SMI_LOG}"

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
else
    echo "[WARN] ppu-smi not found; skip power/clock monitor."
fi

cleanup() {
    if [[ -n "${PPU_SMI_PID}" ]]; then
        echo
        echo "[PPU-SMI] stopping..."
        if kill -0 "${PPU_SMI_PID}" 2>/dev/null; then
            kill "${PPU_SMI_PID}" 2>/dev/null || true
            wait "${PPU_SMI_PID}" 2>/dev/null || true
        fi
        echo "[PPU-SMI] stopped"
    fi
}
trap cleanup EXIT INT TERM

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
        "${ROOT_DIR}/int16_mixed_peak.cu" \
        -o "${BUILD_DIR}/${name}"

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
        echo "[WARN] ACU not found: ${ACU_BIN}" | tee "${logfile}"
        return 0
    fi

    echo
    echo "[ACU] $*" | tee "${logfile}"

    local extra="${ACU_EXTRA_ARGS:---set=detailed --page raw}"

    # One kernel launch only, so raw assembly/counters are easy to inspect.
    # shellcheck disable=SC2086
    ACU_MODE=1 \
    "${ACU_BIN}" \
        -o "${out_prefix}" \
        -f \
        ${extra} \
        "$@" \
        2>&1 | tee -a "${logfile}"

    return ${PIPESTATUS[0]}
}

# ============================================================
# Run
# ============================================================

run_case() {
    local name="$1"
    local exe="${BUILD_DIR}/${name}"
    local dir="${RESULT_DIR}/${name}"

    mkdir -p "${dir}"

    echo
    echo "############################################################"
    echo "CASE START: ${name}"
    echo "TIME: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "############################################################"

    "${exe}" 2>&1 | tee "${dir}/result.log"
    local bench_status=${PIPESTATUS[0]}

    echo
    echo "CASE END: ${name}"
    echo "TIME: $(date '+%Y-%m-%d %H:%M:%S')"

    if [[ ${bench_status} -ne 0 ]]; then
        echo "[ERROR] benchmark failed: ${name}"
        return "${bench_status}"
    fi

    run_acu "${dir}/${name}" "${exe}"

    sleep 2
}

for item in "${CASES[@]}"; do
    name="${item%%:*}"
    run_case "${name}" || exit $?
done

sleep 3

echo
echo "========================================"
echo "ALL DONE"
echo "Results:"
echo "  ${RESULT_DIR}"
echo
echo "Expected directories:"
echo "  ${RESULT_DIR}/int16_mul/"
echo "  ${RESULT_DIR}/int16xint8_dp2a/"
echo
echo "PPU-SMI:"
echo "  ${PPU_SMI_LOG}"
echo "========================================"
