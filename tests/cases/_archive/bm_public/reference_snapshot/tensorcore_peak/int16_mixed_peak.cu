#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#ifndef INNER_LOOPS
#define INNER_LOOPS 1024
#endif

#ifndef BLOCKS_PER_SM
#define BLOCKS_PER_SM 4
#endif

static constexpr int THREADS = 256;
static constexpr int WARPS_PER_BLOCK = THREADS / 32;
static constexpr int ILP = 8;

#if defined(TEST_INT16_MUL)

static constexpr const char* CASE_NAME = "INT16_MUL";
static constexpr double OPS_PER_INST = 1.0;   // one integer multiply
using OutT = int;

__device__ __forceinline__ int mul_wide_s16(short a, short b) {
    int out;
    asm volatile(
        "mul.wide.s16 %0, %1, %2;\n"
        : "=r"(out)
        : "h"(a), "h"(b)
    );
    return out;
}

__global__ void peak_kernel(OutT* sink, int inner_loops) {
    const short x0 = (short)(101 + (threadIdx.x & 15));
    const short x1 = (short)(103 + (threadIdx.x & 15));
    const short x2 = (short)(107 + (threadIdx.x & 15));
    const short x3 = (short)(109 + (threadIdx.x & 15));
    const short x4 = (short)(113 + (threadIdx.x & 15));
    const short x5 = (short)(127 + (threadIdx.x & 15));
    const short x6 = (short)(131 + (threadIdx.x & 15));
    const short x7 = (short)(137 + (threadIdx.x & 15));

    const short y0 = (short)(-31 - (threadIdx.x & 7));
    const short y1 = (short)( 37 + (threadIdx.x & 7));
    const short y2 = (short)(-41 - (threadIdx.x & 7));
    const short y3 = (short)( 43 + (threadIdx.x & 7));
    const short y4 = (short)(-47 - (threadIdx.x & 7));
    const short y5 = (short)( 53 + (threadIdx.x & 7));
    const short y6 = (short)(-59 - (threadIdx.x & 7));
    const short y7 = (short)( 61 + (threadIdx.x & 7));

    int d0=0,d1=0,d2=0,d3=0,d4=0,d5=0,d6=0,d7=0;

    #pragma unroll 1
    for (int i = 0; i < inner_loops; ++i) {
        // 8 independent mul.wide.s16 instructions per thread per iteration.
        d0 = mul_wide_s16(x0, y0);
        d1 = mul_wide_s16(x1, y1);
        d2 = mul_wide_s16(x2, y2);
        d3 = mul_wide_s16(x3, y3);
        d4 = mul_wide_s16(x4, y4);
        d5 = mul_wide_s16(x5, y5);
        d6 = mul_wide_s16(x6, y6);
        d7 = mul_wide_s16(x7, y7);
    }

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    sink[idx] = d0+d1+d2+d3+d4+d5+d6+d7;
}

#elif defined(TEST_DP2A)

static constexpr const char* CASE_NAME = "INT16xINT8_DP2A";
static constexpr double OPS_PER_INST = 4.0;   // 2 mul + 2 add
using OutT = int;

__global__ void peak_kernel(OutT* sink, int inner_loops) {
    const int t = threadIdx.x;

    const short2 A0 = make_short2((short)(  3 + (t & 7)), (short)( -5 - (t & 7)));
    const short2 A1 = make_short2((short)(  7 + (t & 7)), (short)( 11 + (t & 7)));
    const short2 A2 = make_short2((short)(-13 - (t & 7)), (short)( 17 + (t & 7)));
    const short2 A3 = make_short2((short)( 19 + (t & 7)), (short)(-23 - (t & 7)));

    const char4 B0 = make_char4( 2, -3,  5, -7);
    const char4 B1 = make_char4(-2,  3, -5,  7);
    const char4 B2 = make_char4( 4,  1, -6,  3);
    const char4 B3 = make_char4(-4, -1,  6, -3);

    int d0=1,d1=2,d2=3,d3=4,d4=5,d5=6,d6=7,d7=8;

    #pragma unroll 1
    for (int i = 0; i < inner_loops; ++i) {
        // 4x lo + 4x hi, so ACU can expose both forms.
        d0 = __dp2a_lo(A0, B0, d0);
        d1 = __dp2a_lo(A1, B1, d1);
        d2 = __dp2a_lo(A2, B2, d2);
        d3 = __dp2a_lo(A3, B3, d3);

        d4 = __dp2a_hi(A0, B0, d4);
        d5 = __dp2a_hi(A1, B1, d5);
        d6 = __dp2a_hi(A2, B2, d6);
        d7 = __dp2a_hi(A3, B3, d7);
    }

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    sink[idx] = d0+d1+d2+d3+d4+d5+d6+d7;
}

#else
#error "Define TEST_INT16_MUL or TEST_DP2A"
#endif

static void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "[CUDA ERROR] %s: %s\n",
                     what, cudaGetErrorString(e));
        std::exit(1);
    }
}

static float run_batch(OutT* sink,
                       int blocks,
                       int inner_loops,
                       int launches) {
    cudaEvent_t st, ed;
    check(cudaEventCreate(&st), "cudaEventCreate(start)");
    check(cudaEventCreate(&ed), "cudaEventCreate(end)");

    check(cudaEventRecord(st), "cudaEventRecord(start)");

    for (int i = 0; i < launches; ++i) {
        peak_kernel<<<blocks, THREADS>>>(sink, inner_loops);
    }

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
    const int inner_loops = INNER_LOOPS;

    OutT* sink = nullptr;
    const size_t sink_elems = (size_t)blocks * THREADS;
    check(cudaMalloc(&sink, sink_elems * sizeof(OutT)), "cudaMalloc");

    const double inst_per_launch =
        (double)blocks *
        (double)THREADS *
        (double)ILP *
        (double)inner_loops;

    const double arithmetic_ops_per_launch = inst_per_launch * OPS_PER_INST;

    const char* acu = std::getenv("ACU_MODE");
    const bool acu_mode = acu && std::atoi(acu) != 0;

    std::printf("========================================\n");
    std::printf("Case                : %s\n", CASE_NAME);
    std::printf("Device              : %d\n", dev);
    std::printf("Name                : %s\n", prop.name);
    std::printf("Compute Capability  : %d.%d\n", prop.major, prop.minor);
    std::printf("SM count            : %d\n", prop.multiProcessorCount);
    std::printf("Blocks              : %d (%d/SM)\n", blocks, BLOCKS_PER_SM);
    std::printf("Threads/block       : %d\n", THREADS);
    std::printf("ILP                 : %d instructions/thread/loop\n", ILP);
    std::printf("Inner loops         : %d\n", inner_loops);
    std::printf("Instructions/launch : %.0f\n", inst_per_launch);
    std::printf("Ops/instruction     : %.1f\n", OPS_PER_INST);
    std::printf("Arithmetic ops      : %.0f / launch\n", arithmetic_ops_per_launch);
    std::printf("========================================\n");

    if (acu_mode) {
        peak_kernel<<<blocks, THREADS>>>(sink, inner_loops);
        check(cudaGetLastError(), "ACU kernel launch");
        check(cudaDeviceSynchronize(), "ACU cudaDeviceSynchronize");
        std::printf("[ACU_MODE] exactly 1 kernel launch completed.\n");
        cudaFree(sink);
        return 0;
    }

    // Warmup.
    for (int i = 0; i < 10; ++i) {
        peak_kernel<<<blocks, THREADS>>>(sink, inner_loops);
    }
    check(cudaDeviceSynchronize(), "warmup");

    // Calibrate, then run for roughly 5 seconds.
    const int calib_launches = 5;
    const float calib_ms = run_batch(sink, blocks, inner_loops, calib_launches);
    const double one_ms = std::max(0.001, (double)calib_ms / calib_launches);

    int repeats = (int)std::ceil(5000.0 / one_ms);
    repeats = std::max(20, std::min(repeats, 100000));

    const float total_ms = run_batch(sink, blocks, inner_loops, repeats);
    const double avg_ms = (double)total_ms / repeats;
    const double sec = avg_ms * 1e-3;

    const double ginst_s = inst_per_launch / sec / 1e9;
    const double tops = arithmetic_ops_per_launch / sec / 1e12;

    std::printf("Calibration         : %.6f ms/launch\n", one_ms);
    std::printf("Repeat              : %d\n", repeats);
    std::printf("Total time          : %.3f ms\n", total_ms);
    std::printf("Average time        : %.6f ms\n", avg_ms);
    std::printf("Instruction rate    : %.3f GInst/s\n", ginst_s);
    std::printf("Arithmetic throughput: %.3f TOPS\n", tops);

#if defined(TEST_DP2A)
    std::printf("DP2A MAC throughput : %.3f TMAC/s\n",
                (inst_per_launch * 2.0) / sec / 1e12);
    std::printf("Note                : DP2A TOPS counts 2 mul + 2 add = 4 ops/instruction.\n");
#else
    std::printf("Note                : INT16 MUL TOPS counts 1 multiply = 1 op/instruction.\n");
#endif

    cudaFree(sink);
    return 0;
}
