#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <algorithm>

#ifndef M_DIM
#define M_DIM 4096
#endif
#ifndef N_DIM
#define N_DIM 4096
#endif
#ifndef K_DIM
#define K_DIM 4096
#endif

static constexpr int M = M_DIM;
static constexpr int N = N_DIM;
static constexpr int K = K_DIM;
static constexpr int THREADS = 256;          // 8 warps / block
static constexpr int WARPS_PER_BLOCK = THREADS / 32;
static constexpr int ACC_GROUPS = 8;         // 8 independent accumulator groups
static constexpr int BLOCKS_PER_SM = 4;

#if defined(TEST_INT8)
using OutT = int;
static constexpr const char* CASE_NAME = "INT8";
static constexpr double MMA_OPS = 2.0 * 16.0 * 8.0 * 16.0;
#elif defined(TEST_TF32)
using OutT = float;
static constexpr const char* CASE_NAME = "TF32";
static constexpr double MMA_OPS = 2.0 * 16.0 * 8.0 * 8.0;
#elif defined(TEST_FP8_E4M3)
using OutT = float;
static constexpr const char* CASE_NAME = "FP8_E4M3";
static constexpr double MMA_OPS = 2.0 * 16.0 * 8.0 * 32.0;
#elif defined(TEST_FP8_E5M2)
using OutT = float;
static constexpr const char* CASE_NAME = "FP8_E5M2";
static constexpr double MMA_OPS = 2.0 * 16.0 * 8.0 * 32.0;
#elif defined(TEST_BF16)
using OutT = float;
static constexpr const char* CASE_NAME = "BF16";
static constexpr double MMA_OPS = 2.0 * 16.0 * 8.0 * 16.0;
#else
using OutT = float;
static constexpr const char* CASE_NAME = "FP16";
static constexpr double MMA_OPS = 2.0 * 16.0 * 8.0 * 16.0;
#endif

__device__ __forceinline__ void mma_once(
#if defined(TEST_INT8)
    int &d0, int &d1, int &d2, int &d3
#else
    float &d0, float &d1, float &d2, float &d3
#endif
) {
#if defined(TEST_FP16)
    const uint32_t a0 = 0x3c003c00, a1 = 0x3c003c00;
    const uint32_t a2 = 0x3c003c00, a3 = 0x3c003c00;
    const uint32_t b0 = 0x3c003c00, b1 = 0x3c003c00;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));

#elif defined(TEST_BF16)
    const uint32_t a0 = 0x3f803f80, a1 = 0x3f803f80;
    const uint32_t a2 = 0x3f803f80, a3 = 0x3f803f80;
    const uint32_t b0 = 0x3f803f80, b1 = 0x3f803f80;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));

#elif defined(TEST_TF32)
    const uint32_t a0 = 0x3f800000, a1 = 0x3f800000;
    const uint32_t a2 = 0x3f800000, a3 = 0x3f800000;
    const uint32_t b0 = 0x3f800000, b1 = 0x3f800000;
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));

#elif defined(TEST_FP8_E4M3)
    const uint32_t a0 = 0x38383838, a1 = 0x38383838;
    const uint32_t a2 = 0x38383838, a3 = 0x38383838;
    const uint32_t b0 = 0x38383838, b1 = 0x38383838;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));

#elif defined(TEST_FP8_E5M2)
    const uint32_t a0 = 0x3c3c3c3c, a1 = 0x3c3c3c3c;
    const uint32_t a2 = 0x3c3c3c3c, a3 = 0x3c3c3c3c;
    const uint32_t b0 = 0x3c3c3c3c, b1 = 0x3c3c3c3c;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e5m2.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));

#elif defined(TEST_INT8)
    const uint32_t a0 = 0x01010101, a1 = 0x01010101;
    const uint32_t b0 = 0x01010101;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
#endif
}

__global__ void tensor_peak_kernel(OutT* sink, int inner_loops) {
#if defined(TEST_INT8)
    int a0=0,a1=0,a2=0,a3=0;
    int b0=0,b1=0,b2=0,b3=0;
    int c0=0,c1=0,c2=0,c3=0;
    int d0=0,d1=0,d2=0,d3=0;
    int e0=0,e1=0,e2=0,e3=0;
    int f0=0,f1=0,f2=0,f3=0;
    int g0=0,g1=0,g2=0,g3=0;
    int h0=0,h1=0,h2=0,h3=0;
#else
    float a0=0,a1=0,a2=0,a3=0;
    float b0=0,b1=0,b2=0,b3=0;
    float c0=0,c1=0,c2=0,c3=0;
    float d0=0,d1=0,d2=0,d3=0;
    float e0=0,e1=0,e2=0,e3=0;
    float f0=0,f1=0,f2=0,f3=0;
    float g0=0,g1=0,g2=0,g3=0;
    float h0=0,h1=0,h2=0,h3=0;
#endif

    #pragma unroll 1
    for (int i = 0; i < inner_loops; ++i) {
        mma_once(a0,a1,a2,a3);
        mma_once(b0,b1,b2,b3);
        mma_once(c0,c1,c2,c3);
        mma_once(d0,d1,d2,d3);
        mma_once(e0,e1,e2,e3);
        mma_once(f0,f1,f2,f3);
        mma_once(g0,g1,g2,g3);
        mma_once(h0,h1,h2,h3);
    }

    if ((threadIdx.x & 31) == 0) {
        const int warp = threadIdx.x >> 5;
        const int idx = blockIdx.x * WARPS_PER_BLOCK + warp;
        sink[idx] = (OutT)(a0+b0+c0+d0+e0+f0+g0+h0);
    }
}

static void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "[CUDA ERROR] %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

static float run_batch(OutT* sink, int blocks, int inner_loops, int launches) {
    cudaEvent_t st, ed;
    check(cudaEventCreate(&st), "cudaEventCreate(start)");
    check(cudaEventCreate(&ed), "cudaEventCreate(end)");
    check(cudaEventRecord(st), "cudaEventRecord(start)");
    for (int i = 0; i < launches; ++i)
        tensor_peak_kernel<<<blocks, THREADS>>>(sink, inner_loops);
    check(cudaGetLastError(), "kernel launch");
    check(cudaEventRecord(ed), "cudaEventRecord(end)");
    check(cudaEventSynchronize(ed), "cudaEventSynchronize");
    float ms = 0.0f;
    check(cudaEventElapsedTime(&ms, st, ed), "cudaEventElapsedTime");
    cudaEventDestroy(st);
    cudaEventDestroy(ed);
    return ms;
}

int main() {
    int dev = 0;
    check(cudaGetDevice(&dev), "cudaGetDevice");
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");

    const int blocks = std::max(1, prop.multiProcessorCount * BLOCKS_PER_SM);
    const double target_ops = 2.0 * (double)M * (double)N * (double)K;
    const double ops_per_inner_loop =
        (double)blocks * WARPS_PER_BLOCK * ACC_GROUPS * MMA_OPS;
    const int inner_loops = std::max(1, (int)std::ceil(target_ops / ops_per_inner_loop));
    const double actual_ops = ops_per_inner_loop * inner_loops;

    OutT* sink = nullptr;
    check(cudaMalloc(&sink, sizeof(OutT) * blocks * WARPS_PER_BLOCK), "cudaMalloc");

    const char* acu = std::getenv("ACU_MODE");
    const bool acu_mode = acu && std::atoi(acu) != 0;

    std::printf("========================================\n");
    std::printf("Case                : %s\n", CASE_NAME);
    std::printf("Device              : %d\n", dev);
    std::printf("Name                : %s\n", prop.name);
    std::printf("Compute Capability  : %d.%d\n", prop.major, prop.minor);
    std::printf("SM count            : %d\n", prop.multiProcessorCount);
    std::printf("Shape               : M=N=K=%d\n", M);
    std::printf("Blocks              : %d\n", blocks);
    std::printf("Threads/block       : %d\n", THREADS);
    std::printf("Warps/block         : %d\n", WARPS_PER_BLOCK);
    std::printf("Accumulator groups  : %d\n", ACC_GROUPS);
    std::printf("Inner loops         : %d\n", inner_loops);
    std::printf("Target ops/launch   : %.0f\n", target_ops);
    std::printf("Actual ops/launch   : %.0f\n", actual_ops);
    std::printf("========================================\n");

    if (acu_mode) {
        tensor_peak_kernel<<<blocks, THREADS>>>(sink, inner_loops);
        check(cudaGetLastError(), "ACU kernel launch");
        check(cudaDeviceSynchronize(), "ACU cudaDeviceSynchronize");
        std::printf("[ACU_MODE] exactly 1 kernel launch completed.\n");
        cudaFree(sink);
        return 0;
    }

    // Warmup.
    for (int i = 0; i < 20; ++i)
        tensor_peak_kernel<<<blocks, THREADS>>>(sink, inner_loops);
    check(cudaDeviceSynchronize(), "warmup");

    // Calibrate with 20 launches, then choose enough launches for ~8 s.
    const int calib_launches = 20;
    const float calib_ms = run_batch(sink, blocks, inner_loops, calib_launches);
    const double one_ms = std::max(0.001, (double)calib_ms / calib_launches);
    int repeats = (int)std::ceil(8000.0 / one_ms);
    repeats = std::max(200, std::min(repeats, 1000000));

    const float total_ms = run_batch(sink, blocks, inner_loops, repeats);
    const double avg_ms = (double)total_ms / repeats;
    const double tops = actual_ops / (avg_ms * 1e-3) / 1e12;
    const double logical_tops = target_ops / (avg_ms * 1e-3) / 1e12;

    std::printf("Calibration         : %.6f ms/launch\n", one_ms);
    std::printf("Repeat              : %d\n", repeats);
    std::printf("Total time          : %.3f ms\n", total_ms);
    std::printf("Average time        : %.6f ms\n", avg_ms);
    std::printf("Measured throughput : %.3f TOPS (actual issued MMA ops)\n", tops);
    std::printf("4096^3-equivalent   : %.3f TOPS\n", logical_tops);

    cudaFree(sink);
    return 0;
}
