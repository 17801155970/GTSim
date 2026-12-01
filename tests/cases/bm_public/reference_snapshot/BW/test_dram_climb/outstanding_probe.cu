#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace {

constexpr int kWarpSize = 32;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "[CUDA ERROR] %s: %s\n", what,
                     cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

long long parse_positive(const char* text, const char* name) {
    char* end = nullptr;
    const long long value = std::strtoll(text, &end, 10);
    if (!text[0] || !end || *end != '\0' || value <= 0) {
        std::fprintf(stderr, "%s must be a positive integer, got %s\n", name,
                     text);
        std::exit(EXIT_FAILURE);
    }
    return value;
}

bool env_enabled(const char* name) {
    const char* value = std::getenv(name);
    return value && std::atoi(value) != 0;
}

enum class CachePolicy { kCa, kCg };

CachePolicy parse_policy(const char* text) {
    if (std::strcmp(text, "ca") == 0 ||
        std::strcmp(text, "ld.global.ca") == 0) {
        return CachePolicy::kCa;
    }
    if (std::strcmp(text, "cg") == 0 ||
        std::strcmp(text, "ld.global.cg") == 0) {
        return CachePolicy::kCg;
    }
    std::fprintf(stderr, "cache policy must be ca or cg, got %s\n", text);
    std::exit(EXIT_FAILURE);
}

const char* policy_name(CachePolicy policy) {
    return policy == CachePolicy::kCa ? "ca" : "cg";
}

template <bool UseCa>
__device__ __forceinline__ uint32_t load_u32(const uint32_t* ptr) {
    uint32_t value;
    if constexpr (UseCa) {
        asm volatile("ld.global.ca.u32 %0, [%1];"
                     : "=r"(value)
                     : "l"(ptr)
                     : "memory");
    } else {
        asm volatile("ld.global.cg.u32 %0, [%1];"
                     : "=r"(value)
                     : "l"(ptr)
                     : "memory");
    }
    return value;
}

__global__ void init_payload_kernel(uint32_t* data, size_t elements) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x +
                       threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < elements; i += stride) {
        data[i] = static_cast<uint32_t>(i * 1664525ULL + 1013904223ULL);
    }
}

__global__ void init_pointer_ring_kernel(uint32_t* data, size_t elements,
                                         uint32_t ring_stride) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x +
                       threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t mask = elements - 1;
    for (size_t i = tid; i < elements; i += stride) {
        data[i] = static_cast<uint32_t>((i + ring_stride) & mask);
    }
}

// Each loop iteration has two deliberately separated phases:
//   1. issue ILP independent, coalesced warp loads;
//   2. consume all returned values.
// This gives the hardware an opportunity to keep ILP warp-load instructions
// in flight at once. Check final SASS before interpreting ILP as an exact
// issued-load count, since the backend scheduler is still architecture-specific.
template <int Ilp, bool UseCa>
__global__ void outstanding_mlp_kernel(const uint32_t* __restrict__ data,
                                       uint32_t* __restrict__ sink,
                                       size_t group_count, int passes) {
    const int lane = threadIdx.x & (kWarpSize - 1);
    const size_t warps_per_block = blockDim.x / kWarpSize;
    const size_t warp_in_block = threadIdx.x / kWarpSize;
    const size_t global_warp =
        static_cast<size_t>(blockIdx.x) * warps_per_block + warp_in_block;
    const size_t total_warps =
        static_cast<size_t>(gridDim.x) * warps_per_block;

    uint32_t acc[Ilp];
#pragma unroll
    for (int k = 0; k < Ilp; ++k) {
        acc[k] = static_cast<uint32_t>(k + 1 + lane);
    }

    for (int pass = 0; pass < passes; ++pass) {
        for (size_t group = global_warp; group < group_count;
             group += total_warps) {
            const size_t base = group * static_cast<size_t>(Ilp) * kWarpSize +
                                static_cast<size_t>(lane);
            uint32_t value[Ilp];

            // Issue phase: no loaded value is consumed here.
#pragma unroll
            for (int k = 0; k < Ilp; ++k) {
                value[k] = load_u32<UseCa>(
                    data + base + static_cast<size_t>(k) * kWarpSize);
            }

            asm volatile("" ::: "memory");

            // Consume phase: closes all outstanding dependencies as a batch.
#pragma unroll
            for (int k = 0; k < Ilp; ++k) {
                acc[k] += value[k];
            }
        }
    }

    uint32_t sum = 0;
#pragma unroll
    for (int k = 0; k < Ilp; ++k) {
        sum ^= acc[k] + static_cast<uint32_t>(k * 0x9e3779b9U);
    }
    const size_t out = static_cast<size_t>(blockIdx.x) * blockDim.x +
                       threadIdx.x;
    sink[out] = sum;
}

template <bool UseCa>
__global__ void outstanding_latency_kernel(const uint32_t* __restrict__ next,
                                           uint64_t steps,
                                           uint64_t* __restrict__ cycles_out,
                                           uint32_t* __restrict__ index_out) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }

    uint32_t index = 0;
    const uint64_t start = clock64();
    for (uint64_t i = 0; i < steps; ++i) {
        index = load_u32<UseCa>(next + index);
    }
    const uint64_t end = clock64();
    cycles_out[0] = end - start;
    index_out[0] = index;
}

template <int Ilp, bool UseCa>
void launch_mlp(const uint32_t* data, uint32_t* sink, size_t group_count,
                int passes, int blocks, int threads) {
    outstanding_mlp_kernel<Ilp, UseCa><<<blocks, threads>>>(
        data, sink, group_count, passes);
}

template <bool UseCa>
void dispatch_mlp_ilp(int ilp, const uint32_t* data, uint32_t* sink,
                      size_t group_count, int passes, int blocks, int threads) {
#define DISPATCH_ILP(N)                                                       \
    case N:                                                                  \
        launch_mlp<N, UseCa>(data, sink, group_count, passes, blocks,         \
                             threads);                                       \
        break
    switch (ilp) {
        DISPATCH_ILP(1);
        DISPATCH_ILP(2);
        DISPATCH_ILP(4);
        DISPATCH_ILP(8);
        DISPATCH_ILP(12);
        DISPATCH_ILP(16);
        DISPATCH_ILP(24);
        DISPATCH_ILP(32);
        DISPATCH_ILP(48);
        DISPATCH_ILP(64);
        default:
            std::fprintf(stderr,
                         "unsupported ILP=%d; choose 1,2,4,8,12,16,24,32,48,64\n",
                         ilp);
            std::exit(EXIT_FAILURE);
    }
#undef DISPATCH_ILP
}

void dispatch_mlp(CachePolicy policy, int ilp, const uint32_t* data,
                  uint32_t* sink, size_t group_count, int passes, int blocks,
                  int threads) {
    if (policy == CachePolicy::kCa) {
        dispatch_mlp_ilp<true>(ilp, data, sink, group_count, passes, blocks,
                               threads);
    } else {
        dispatch_mlp_ilp<false>(ilp, data, sink, group_count, passes, blocks,
                                threads);
    }
}

size_t highest_power_of_two(size_t value) {
    if (value == 0) return 0;
    size_t power = 1;
    while (power <= value / 2) power <<= 1;
    return power;
}

void print_device(const cudaDeviceProp& prop, int device) {
    std::printf("Device              : %d\n", device);
    std::printf("Name                : %s\n", prop.name);
    std::printf("Compute capability  : %d.%d\n", prop.major, prop.minor);
    std::printf("CU/SM count         : %d\n", prop.multiProcessorCount);
    std::printf("Reported clock      : %d kHz\n", prop.clockRate);
}

int run_mlp(int argc, char** argv, const cudaDeviceProp& prop, int device) {
    if (argc != 9) {
        std::fprintf(stderr,
                     "Usage: %s mlp <working_set_mib> <passes> "
                     "<blocks_per_sm> <warps_per_block> <ilp> <ca|cg> "
                     "<warmup_passes>\n",
                     argv[0]);
        return EXIT_FAILURE;
    }

    const size_t requested_mib =
        static_cast<size_t>(parse_positive(argv[2], "working_set_mib"));
    const int passes = static_cast<int>(parse_positive(argv[3], "passes"));
    const int blocks_per_sm =
        static_cast<int>(parse_positive(argv[4], "blocks_per_sm"));
    const int warps_per_block =
        static_cast<int>(parse_positive(argv[5], "warps_per_block"));
    const int ilp = static_cast<int>(parse_positive(argv[6], "ilp"));
    const CachePolicy policy = parse_policy(argv[7]);
    const int warmup_passes =
        static_cast<int>(parse_positive(argv[8], "warmup_passes"));

    const int threads = warps_per_block * kWarpSize;
    if (threads > prop.maxThreadsPerBlock) {
        std::fprintf(stderr, "threads/block=%d exceeds device limit %d\n",
                     threads, prop.maxThreadsPerBlock);
        return EXIT_FAILURE;
    }
    const int blocks = prop.multiProcessorCount * blocks_per_sm;

    const size_t requested_bytes = requested_mib * 1024ULL * 1024ULL;
    const size_t bytes_per_group =
        static_cast<size_t>(ilp) * kWarpSize * sizeof(uint32_t);
    const size_t group_count = requested_bytes / bytes_per_group;
    if (group_count == 0) {
        std::fprintf(stderr, "working set is smaller than one ILP group\n");
        return EXIT_FAILURE;
    }
    const size_t actual_bytes = group_count * bytes_per_group;
    const size_t elements = actual_bytes / sizeof(uint32_t);
    if (actual_bytes > std::numeric_limits<size_t>::max() /
                           static_cast<size_t>(passes)) {
        std::fprintf(stderr, "byte-count overflow\n");
        return EXIT_FAILURE;
    }
    const size_t bytes_read = actual_bytes * static_cast<size_t>(passes);

    uint32_t* data = nullptr;
    uint32_t* sink = nullptr;
    check(cudaMalloc(&data, actual_bytes), "cudaMalloc(data)");
    check(cudaMalloc(&sink, static_cast<size_t>(blocks) * threads *
                                sizeof(uint32_t)),
          "cudaMalloc(sink)");

    const int init_threads = 256;
    const int init_blocks = std::min(
        65535, std::max(1, prop.multiProcessorCount * 32));
    init_payload_kernel<<<init_blocks, init_threads>>>(data, elements);
    check(cudaGetLastError(), "init_payload_kernel launch");
    check(cudaDeviceSynchronize(), "init_payload_kernel sync");

    const bool acu_mode = env_enabled("ACU_MODE");
    if (!acu_mode) {
        dispatch_mlp(policy, ilp, data, sink, group_count, warmup_passes,
                     blocks, threads);
        check(cudaGetLastError(), "warmup launch");
        check(cudaDeviceSynchronize(), "warmup sync");
    }

    cudaEvent_t start, end;
    check(cudaEventCreate(&start), "cudaEventCreate(start)");
    check(cudaEventCreate(&end), "cudaEventCreate(end)");

    if (acu_mode) check(cudaProfilerStart(), "cudaProfilerStart");
    check(cudaEventRecord(start), "cudaEventRecord(start)");
    dispatch_mlp(policy, ilp, data, sink, group_count, passes, blocks,
                 threads);
    check(cudaGetLastError(), "outstanding_mlp_kernel launch");
    check(cudaEventRecord(end), "cudaEventRecord(end)");
    check(cudaEventSynchronize(end), "cudaEventSynchronize(end)");
    if (acu_mode) check(cudaProfilerStop(), "cudaProfilerStop");

    float elapsed_ms = 0.0f;
    check(cudaEventElapsedTime(&elapsed_ms, start, end),
          "cudaEventElapsedTime");
    const double gbps = static_cast<double>(bytes_read) /
                        (static_cast<double>(elapsed_ms) * 1.0e6);

    std::printf("============================================================\n");
    std::printf("PPU outstanding / memory-level parallelism probe\n");
    print_device(prop, device);
    std::printf("Mode                : mlp\n");
    std::printf("Cache policy        : ld.global.%s\n", policy_name(policy));
    std::printf("Requested WS        : %zu MiB\n", requested_mib);
    std::printf("Actual WS           : %.3f MiB\n",
                actual_bytes / 1048576.0);
    std::printf("Passes              : %d\n", passes);
    std::printf("Blocks              : %d (%d/SM)\n", blocks,
                blocks_per_sm);
    std::printf("Threads/block       : %d\n", threads);
    std::printf("Warps/block         : %d\n", warps_per_block);
    std::printf("Independent loads   : %d / warp batch\n", ilp);
    std::printf("Bytes/warp load     : %zu requested bytes\n",
                static_cast<size_t>(kWarpSize) * sizeof(uint32_t));
    std::printf("Elapsed             : %.6f ms\n", elapsed_ms);
    std::printf("Requested bandwidth : %.3f GB/s\n", gbps);
    std::printf("ACU mode            : %d\n", acu_mode ? 1 : 0);
    std::printf("============================================================\n");
    std::printf(
        "RESULT_CSV,mlp,%s,%zu,%zu,%d,%d,%d,%d,%d,%d,%zu,%.6f,%.6f\n",
        policy_name(policy), requested_mib, actual_bytes, passes,
        prop.multiProcessorCount, blocks_per_sm, blocks, warps_per_block, ilp,
        threads, bytes_read, elapsed_ms, gbps);

    cudaEventDestroy(start);
    cudaEventDestroy(end);
    cudaFree(sink);
    cudaFree(data);
    return EXIT_SUCCESS;
}

template <bool UseCa>
void launch_latency(const uint32_t* data, uint64_t steps,
                    uint64_t* cycles_out, uint32_t* index_out) {
    outstanding_latency_kernel<UseCa><<<1, 1>>>(data, steps, cycles_out,
                                                index_out);
}

int run_latency(int argc, char** argv, const cudaDeviceProp& prop,
                int device) {
    if (argc != 5) {
        std::fprintf(stderr,
                     "Usage: %s latency <working_set_mib> <steps> <ca|cg>\n",
                     argv[0]);
        return EXIT_FAILURE;
    }

    const size_t requested_mib =
        static_cast<size_t>(parse_positive(argv[2], "working_set_mib"));
    const uint64_t steps =
        static_cast<uint64_t>(parse_positive(argv[3], "steps"));
    const CachePolicy policy = parse_policy(argv[4]);

    const size_t requested_elements =
        requested_mib * 1024ULL * 1024ULL / sizeof(uint32_t);
    const size_t elements = highest_power_of_two(requested_elements);
    if (elements < 2 || elements > std::numeric_limits<uint32_t>::max()) {
        std::fprintf(stderr,
                     "latency working set must contain 2..2^32 uint32 values\n");
        return EXIT_FAILURE;
    }
    const size_t actual_bytes = elements * sizeof(uint32_t);
    // elements is a power of two; any odd stride forms a full-cycle ring.
    // A golden-ratio-derived stride avoids the especially predictable
    // half-array alternating pattern of elements/2+1.
    uint32_t ring_stride =
        static_cast<uint32_t>(0x9e3779b1ULL & (elements - 1));
    ring_stride |= 1U;

    uint32_t* data = nullptr;
    uint64_t* cycles_out = nullptr;
    uint32_t* index_out = nullptr;
    check(cudaMalloc(&data, actual_bytes), "cudaMalloc(data)");
    check(cudaMalloc(&cycles_out, sizeof(uint64_t)),
          "cudaMalloc(cycles_out)");
    check(cudaMalloc(&index_out, sizeof(uint32_t)),
          "cudaMalloc(index_out)");

    const int init_threads = 256;
    const int init_blocks = std::min(
        65535, std::max(1, prop.multiProcessorCount * 32));
    init_pointer_ring_kernel<<<init_blocks, init_threads>>>(
        data, elements, ring_stride);
    check(cudaGetLastError(), "init_pointer_ring_kernel launch");
    check(cudaDeviceSynchronize(), "init_pointer_ring_kernel sync");

    cudaEvent_t start, end;
    check(cudaEventCreate(&start), "cudaEventCreate(start)");
    check(cudaEventCreate(&end), "cudaEventCreate(end)");

    const bool acu_mode = env_enabled("ACU_MODE");
    if (acu_mode) check(cudaProfilerStart(), "cudaProfilerStart");
    check(cudaEventRecord(start), "cudaEventRecord(start)");
    if (policy == CachePolicy::kCa) {
        launch_latency<true>(data, steps, cycles_out, index_out);
    } else {
        launch_latency<false>(data, steps, cycles_out, index_out);
    }
    check(cudaGetLastError(), "outstanding_latency_kernel launch");
    check(cudaEventRecord(end), "cudaEventRecord(end)");
    check(cudaEventSynchronize(end), "cudaEventSynchronize(end)");
    if (acu_mode) check(cudaProfilerStop(), "cudaProfilerStop");

    float elapsed_ms = 0.0f;
    uint64_t cycles = 0;
    uint32_t final_index = 0;
    check(cudaEventElapsedTime(&elapsed_ms, start, end),
          "cudaEventElapsedTime");
    check(cudaMemcpy(&cycles, cycles_out, sizeof(cycles),
                     cudaMemcpyDeviceToHost),
          "cudaMemcpy(cycles)");
    check(cudaMemcpy(&final_index, index_out, sizeof(final_index),
                     cudaMemcpyDeviceToHost),
          "cudaMemcpy(index)");

    const double cycles_per_load = static_cast<double>(cycles) / steps;
    const double event_ns_per_load =
        static_cast<double>(elapsed_ms) * 1.0e6 / steps;

    std::printf("============================================================\n");
    std::printf("PPU dependent-load latency probe\n");
    print_device(prop, device);
    std::printf("Mode                : latency\n");
    std::printf("Cache policy        : ld.global.%s\n", policy_name(policy));
    std::printf("Requested WS        : %zu MiB\n", requested_mib);
    std::printf("Actual WS           : %.3f MiB\n",
                actual_bytes / 1048576.0);
    std::printf("Ring stride         : %u elements\n", ring_stride);
    std::printf("Dependent loads     : %llu\n",
                static_cast<unsigned long long>(steps));
    std::printf("Cycles/load         : %.6f\n", cycles_per_load);
    std::printf("Event ns/load       : %.6f\n", event_ns_per_load);
    std::printf("Final index         : %u\n", final_index);
    std::printf("ACU mode            : %d\n", acu_mode ? 1 : 0);
    std::printf("============================================================\n");
    std::printf(
        "RESULT_CSV,latency,%s,%zu,%zu,%llu,%llu,%.6f,%.6f,%u\n",
        policy_name(policy), requested_mib, actual_bytes,
        static_cast<unsigned long long>(steps),
        static_cast<unsigned long long>(cycles), cycles_per_load,
        event_ns_per_load, final_index);

    cudaEventDestroy(start);
    cudaEventDestroy(end);
    cudaFree(index_out);
    cudaFree(cycles_out);
    cudaFree(data);
    return EXIT_SUCCESS;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "Usage:\n"
                     "  %s mlp <working_set_mib> <passes> <blocks_per_sm> "
                     "<warps_per_block> <ilp> <ca|cg> <warmup_passes>\n"
                     "  %s latency <working_set_mib> <steps> <ca|cg>\n",
                     argv[0], argv[0]);
        return EXIT_FAILURE;
    }

    int device = 0;
    check(cudaGetDevice(&device), "cudaGetDevice");
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");

    if (std::strcmp(argv[1], "mlp") == 0) {
        return run_mlp(argc, argv, prop, device);
    }
    if (std::strcmp(argv[1], "latency") == 0) {
        return run_latency(argc, argv, prop, device);
    }

    std::fprintf(stderr, "unknown mode %s; expected mlp or latency\n", argv[1]);
    return EXIT_FAILURE;
}
