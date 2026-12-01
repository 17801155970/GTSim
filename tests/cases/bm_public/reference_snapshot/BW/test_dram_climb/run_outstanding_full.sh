#!/usr/bin/env bash
set -euo pipefail

# Full PPU outstanding/MLP sweep.
#
# Every MLP parameter combination is first run normally for timing, then run
# again under ACU as exactly one profiled kernel.  Each case gets its own full
# .acurep and raw CSV so rows cannot be confused across ILP/warp settings.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CARD="${CARD:-7}"
ARCH="${ARCH:-sm_89}"
NVCC="${NVCC:-nvcc}"
ACU_BIN="${ACU_BIN:-acu}"
PPU_SMI_BIN="${PPU_SMI_BIN:-ppu-smi}"

# Use a working set well above cache capacity when the goal is DRAM
# outstanding.  Reduce this for L2/LLC experiments.
WORKING_SET_MIB="${WORKING_SET_MIB:-1024}"
PASSES="${PASSES:-8}"
ACU_PASSES="${ACU_PASSES:-1}"
WARMUP_PASSES="${WARMUP_PASSES:-1}"

# One block/SM makes warps_per_block approximately the active warp count per
# SM.  Additional BPSM values can be supplied to probe aggregate per-SM limits.
BLOCKS_PER_SM_LIST="${BLOCKS_PER_SM_LIST:-1}"
WARPS_PER_BLOCK_LIST="${WARPS_PER_BLOCK_LIST:-1 2 4 8 16 32}"
ILP_LIST="${ILP_LIST:-1 2 4 8 12 16 24 32}"
CACHE_POLICIES="${CACHE_POLICIES:-cg}"

LATENCY_STEPS="${LATENCY_STEPS:-1048576}"
PROFILE_LATENCY="${PROFILE_LATENCY:-1}"
PROFILE_ALL="${PROFILE_ALL:-1}"
ACU_CACHE_CONTROL="${ACU_CACHE_CONTROL:-all}"
ACU_EXTRA_ARGS="${ACU_EXTRA_ARGS:-}"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
OUTDIR="${OUTDIR:-${ROOT_DIR}/results/outstanding_card${CARD}_${TIMESTAMP}}"
BUILD_DIR="${OUTDIR}/build"
SNAPSHOT_DIR="${OUTDIR}/snapshot"
LOG_DIR="${OUTDIR}/logs"
CASE_ROOT="${OUTDIR}/cases"

mkdir -p "${BUILD_DIR}" "${SNAPSHOT_DIR}" "${LOG_DIR}" "${CASE_ROOT}"

SOURCE="${ROOT_DIR}/outstanding_probe.cu"
EXE="${BUILD_DIR}/outstanding_probe"
SUMMARY="${OUTDIR}/summary.csv"
EVENTS="${OUTDIR}/case_events.tsv"
METADATA="${OUTDIR}/run_metadata.txt"
PPU_SMI_LOG="${LOG_DIR}/ppu_smi_card${CARD}_pucv.log"
SUMMARIZER="${ROOT_DIR}/summarize_outstanding_acu.py"

cp -a "${SOURCE}" "${SNAPSHOT_DIR}/"
cp -a "${BASH_SOURCE[0]}" "${SNAPSHOT_DIR}/"
cp -a "${SUMMARIZER}" "${SNAPSHOT_DIR}/"
cp -a "${ROOT_DIR}/README.md" "${SNAPSHOT_DIR}/"

cat >"${METADATA}" <<EOF
run_name=$(basename "${OUTDIR}")
start_time=$(date '+%Y-%m-%d %H:%M:%S %z')
host=$(hostname)
card=${CARD}
arch=${ARCH}
working_set_mib=${WORKING_SET_MIB}
passes=${PASSES}
acu_passes=${ACU_PASSES}
warmup_passes=${WARMUP_PASSES}
blocks_per_sm_list=${BLOCKS_PER_SM_LIST}
warps_per_block_list=${WARPS_PER_BLOCK_LIST}
ilp_list=${ILP_LIST}
cache_policies=${CACHE_POLICIES}
latency_steps=${LATENCY_STEPS}
profile_all=${PROFILE_ALL}
profile_latency=${PROFILE_LATENCY}
acu_cache_control=${ACU_CACHE_CONTROL}
nvcc=${NVCC}
acu=${ACU_BIN}
ppu_smi=${PPU_SMI_BIN}
EOF

{
  "${NVCC}" --version || true
  "${ACU_BIN}" --version || true
  "${PPU_SMI_BIN}" --version || true
} >"${LOG_DIR}/tool_versions.log" 2>&1

echo "[BUILD] ${SOURCE}"
"${NVCC}" -O3 -std=c++17 -lineinfo -arch="${ARCH}" \
  "${SOURCE}" -o "${EXE}" 2>&1 | tee "${LOG_DIR}/build.log"

printf '%s\n' \
  'mode,policy,requested_mib,actual_bytes,passes_or_steps,sm_count,blocks_per_sm,blocks,warps_per_block,ilp,threads,bytes_read,elapsed_ms,requested_GBps,cycles,cycles_per_load,event_ns_per_load,case_dir' \
  >"${SUMMARY}"
printf 'event\ttime\tcase\n' >"${EVENTS}"

PPU_SMI_PID=""
if command -v "${PPU_SMI_BIN}" >/dev/null 2>&1; then
  env -u CUDA_VISIBLE_DEVICES "${PPU_SMI_BIN}" dmon \
    -i "${CARD}" -s pucv -d 1 -o DT -f "${PPU_SMI_LOG}" \
    >"${LOG_DIR}/ppu_smi_stdout.log" 2>"${LOG_DIR}/ppu_smi_stderr.log" &
  PPU_SMI_PID=$!
fi

cleanup() {
  if [[ -n "${PPU_SMI_PID}" ]] && kill -0 "${PPU_SMI_PID}" 2>/dev/null; then
    kill "${PPU_SMI_PID}" 2>/dev/null || true
    wait "${PPU_SMI_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

export CUDA_VISIBLE_DEVICES="${CARD}"
sleep 2

record_event() {
  local event="$1"
  local case_name="$2"
  printf '%s\t%s\t%s\n' "${event}" "$(date '+%Y-%m-%d %H:%M:%S.%N %z')" \
    "${case_name}" | tee -a "${EVENTS}"
}

run_acu() {
  local case_dir="$1"
  shift

  if [[ "${PROFILE_ALL}" != "1" ]]; then
    return 0
  fi
  if ! command -v "${ACU_BIN}" >/dev/null 2>&1; then
    echo "[WARN] ACU not found; skipping full profile" | \
      tee "${case_dir}/acu_skipped.log"
    return 0
  fi

  local report="${case_dir}/acu_full"
  local raw_csv="${case_dir}/acu_raw.csv"
  local command_file="${case_dir}/acu_command.sh"

  {
    echo '#!/usr/bin/env bash'
    echo 'set -euo pipefail'
    printf 'CUDA_VISIBLE_DEVICES=%q ACU_MODE=1 %q ' "${CARD}" "${ACU_BIN}"
    printf '%q ' --clock-control none --cache-control \
      "${ACU_CACHE_CONTROL}" --profile-from-start off --target-processes all \
      --set=full --page raw --csv-file "${raw_csv}" -o "${report}" -f
    if [[ -n "${ACU_EXTRA_ARGS}" ]]; then
      printf '%s ' "${ACU_EXTRA_ARGS}"
    fi
    printf '%q ' "$@"
    printf '\n'
  } >"${command_file}"
  chmod +x "${command_file}"

  # ACU_EXTRA_ARGS intentionally undergoes shell word splitting so users can
  # pass additional profiler flags in the same style as the existing scripts.
  # shellcheck disable=SC2086
  ACU_MODE=1 "${ACU_BIN}" \
    --clock-control none \
    --cache-control "${ACU_CACHE_CONTROL}" \
    --profile-from-start off \
    --target-processes all \
    --set=full \
    --page raw \
    --csv-file "${raw_csv}" \
    -o "${report}" \
    -f \
    ${ACU_EXTRA_ARGS} \
    "$@" \
    >"${case_dir}/acu_stdout.log" \
    2>"${case_dir}/acu_stderr.log"
}

append_mlp_summary() {
  local case_dir="$1"
  local result_line="$2"
  local payload="${result_line#RESULT_CSV,}"
  # RESULT_CSV MLP fields end at requested_GBps.
  printf '%s,,,,%s\n' "${payload}" "${case_dir}" >>"${SUMMARY}"
}

append_latency_summary() {
  local case_dir="$1"
  local result_line="$2"
  IFS=',' read -r _ mode policy requested actual steps cycles cycles_per_load \
    event_ns final_index <<<"${result_line}"
  printf '%s,%s,%s,%s,%s,,,,,,,,,,%s,%s,%s,%s\n' \
    "${mode}" "${policy}" "${requested}" "${actual}" "${steps}" \
    "${cycles}" "${cycles_per_load}" "${event_ns}" "${case_dir}" \
    >>"${SUMMARY}"
  printf '%s\n' "${final_index}" >"${case_dir}/latency_final_index.txt"
}

for policy in ${CACHE_POLICIES}; do
  latency_case="latency_${policy}_ws${WORKING_SET_MIB}mib"
  latency_dir="${CASE_ROOT}/${latency_case}"
  mkdir -p "${latency_dir}"
  latency_cmd=("${EXE}" latency "${WORKING_SET_MIB}" "${LATENCY_STEPS}" "${policy}")
  printf '%q ' "${latency_cmd[@]}" >"${latency_dir}/run_command.sh"
  printf '\n' >>"${latency_dir}/run_command.sh"
  record_event RUN_START "${latency_case}"
  "${latency_cmd[@]}" 2>&1 | tee "${latency_dir}/run.log"
  record_event RUN_END "${latency_case}"
  latency_result="$(grep '^RESULT_CSV,' "${latency_dir}/run.log" | tail -n 1)"
  append_latency_summary "${latency_dir}" "${latency_result}"
  if [[ "${PROFILE_LATENCY}" == "1" && "${PROFILE_ALL}" == "1" ]]; then
    record_event ACU_START "${latency_case}"
    run_acu "${latency_dir}" "${latency_cmd[@]}"
    record_event ACU_END "${latency_case}"
  fi
done

for policy in ${CACHE_POLICIES}; do
  for blocks_per_sm in ${BLOCKS_PER_SM_LIST}; do
    for warps in ${WARPS_PER_BLOCK_LIST}; do
      if (( warps * 32 > 1024 )); then
        echo "[SKIP] warps/block=${warps} exceeds 1024 threads"
        continue
      fi
      for ilp in ${ILP_LIST}; do
        case_name="mlp_${policy}_ws${WORKING_SET_MIB}mib_p${PASSES}_bpsm${blocks_per_sm}_w${warps}_ilp${ilp}"
        case_dir="${CASE_ROOT}/${case_name}"
        mkdir -p "${case_dir}"

        run_cmd=("${EXE}" mlp "${WORKING_SET_MIB}" "${PASSES}" \
          "${blocks_per_sm}" "${warps}" "${ilp}" "${policy}" \
          "${WARMUP_PASSES}")
        acu_cmd=("${EXE}" mlp "${WORKING_SET_MIB}" "${ACU_PASSES}" \
          "${blocks_per_sm}" "${warps}" "${ilp}" "${policy}" 1)

        printf '%q ' "${run_cmd[@]}" >"${case_dir}/run_command.sh"
        printf '\n' >>"${case_dir}/run_command.sh"
        record_event RUN_START "${case_name}"
        "${run_cmd[@]}" 2>&1 | tee "${case_dir}/run.log"
        record_event RUN_END "${case_name}"
        result_line="$(grep '^RESULT_CSV,' "${case_dir}/run.log" | tail -n 1)"
        append_mlp_summary "${case_dir}" "${result_line}"
        if [[ "${PROFILE_ALL}" == "1" ]]; then
          record_event ACU_START "${case_name}"
          run_acu "${case_dir}" "${acu_cmd[@]}"
          record_event ACU_END "${case_name}"
        fi
      done
    done
  done
done

sleep 2
cleanup
PPU_SMI_PID=""

if [[ "${PROFILE_ALL}" == "1" ]]; then
  python3 "${SUMMARIZER}" "${OUTDIR}" \
    >"${LOG_DIR}/summarize_acu.log" 2>&1 || true
fi

{
  echo "end_time=$(date '+%Y-%m-%d %H:%M:%S %z')"
  echo "exit_status=0"
} >>"${METADATA}"

if command -v sha256sum >/dev/null 2>&1; then
  (
    cd "${OUTDIR}"
    find snapshot -type f -print0 | sort -z | xargs -0 sha256sum
  ) >"${OUTDIR}/checksums.sha256"
fi

echo "============================================================"
echo "Outstanding sweep complete"
echo "Result directory: ${OUTDIR}"
echo "Summary         : ${SUMMARY}"
echo "Case events     : ${EVENTS}"
echo "PPU-SMI         : ${PPU_SMI_LOG}"
echo "ACU key metrics : ${OUTDIR}/acu_key_metrics.csv"
echo "============================================================"
