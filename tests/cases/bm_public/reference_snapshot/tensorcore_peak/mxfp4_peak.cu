#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <algorithm>

static constexpr int THREADS = 256;
static constexpr int WARPS_PER_BLOCK = THREADS / 32;
static constexpr int ACC_GROUPS = 4;
static constexpr int BLOCKS_PER_SM = 4;

// MXFP4 MMA: m16n16k64
// OPS = 2 * 16 * 16 * 64 = 32768
static constexpr double MMA_OPS = 32768.0;

__device__ __forceinline__
void mma_mxfp4(
    float &d0, float &d1, float &d2, float &d3,
    float &d4, float &d5, float &d6, float &d7)
{
    const uint32_t a0 = 0x22222222;
    const uint32_t a1 = 0x22222222;
    const uint32_t a2 = 0x22222222;
    const uint32_t a3 = 0x22222222;

    const uint32_t b0 = 0x22222222;
    const uint32_t b1 = 0x22222222;
    const uint32_t b2 = 0x22222222;
    const uint32_t b3 = 0x22222222;

    const uint32_t s0 = 0x7f7f7f7f;
    const uint32_t s1 = 0x7f7f7f7f;
    const uint32_t s2 = 0x00000000;
    const uint32_t s3 = 0x00000000;

    float c0 = d0, c1 = d1, c2 = d2, c3 = d3;
    float c4 = d4, c5 = d5, c6 = d6, c7 = d7;

    asm volatile(
        "ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, "
        "{%8,%9,%10,%11}, "
        "{%12,%13,%14,%15}, "
        "{%16,%17,%18,%19,%20,%21,%22,%23}, "
        "{%24,%25}, %26, %27, 0;"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3),
          "=r"(d4), "=r"(d5), "=r"(d6), "=r"(d7)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1), "r"(b2), "r"(b3),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3),
          "r"(c4), "r"(c5), "r"(c6), "r"(c7),
          "r"(s0), "r"(s1), "r"(s2), "r"(s3)
    );
}

__global__ void mxfp4_peak_kernel(float* sink, int inner_loops)
{
    float a0=0.f,a1=0.f,a2=0.f,a3=0.f,a4=0.f,a5=0.f,a6=0.f,a7=0.f;
    float b0=0.f,b1=0.f,b2=0.f,b3=0.f,b4=0.f,b5=0.f,b6=0.f,b7=0.f;
    float c0=0.f,c1=0.f,c2=0.f,c3=0.f,c4=0.f,c5=0.f,c6=0.f,c7=0.f;
    float d0=0.f,d1=0.f,d2=0.f,d3=0.f,d4=0.f,d5=0.f,d6=0.f,d7=0.f;

    #pragma unroll 1
    for (int i = 0; i < inner_loops; ++i) {
        mma_mxfp4(a0,a1,a2,a3,a4,a5,a6,a7);
        mma_mxfp4(b0,b1,b2,b3,b4,b5,b6,b7);
        mma_mxfp4(c0,c1,c2,c3,c4,c5,c6,c7);
        mma_mxfp4(d0,d1,d2,d3,d4,d5,d6,d7);
    }

    if ((threadIdx.x & 31) == 0) {
        int warp = threadIdx.x >> 5;
        int idx = blockIdx.x * WARPS_PER_BLOCK + warp;
        sink[idx] =
            a0+a1+a2+a3+a4+a5+a6+a7 +
            b0+b1+b2+b3+b4+b5+b6+b7 +
            c0+c1+c2+c3+c4+c5+c6+c7 +
            d0+d1+d2+d3+d4+d5+d6+d7;
    }
}

static void check(cudaError_t err, const char* what)
{
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[CUDA ERROR] %s: %s\n",
                     what, cudaGetErrorString(err));
        std::exit(1);
    }
}

static float run_batch(float* sink, int blocks, int inner_loops, int launches)
{
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start), "cudaEventCreate(start)");
    check(cudaEventCreate(&stop),  "cudaEventCreate(stop)");

    check(cudaEventRecord(start), "cudaEventRecord(start)");

    for (int i = 0; i < launches; ++i)
        mxfp4_peak_kernel<<<blocks, THREADS>>>(sink, inner_loops);

    check(cudaGetLastError(), "kernel launch");
    check(cudaEventRecord(stop), "cudaEventRecord(stop)");
    check(cudaEventSynchronize(stop), "cudaEventSynchronize(stop)");

    float ms = 0.0f;
    check(cudaEventElapsedTime(&ms, start, stop), "cudaEventElapsedTime");

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ms;
}

int main()
{
    int dev = 0;
    check(cudaGetDevice(&dev), "cudaGetDevice");

    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");

    const int blocks = std::max(1, prop.multiProcessorCount * BLOCKS_PER_SM);

    const double target_ops =
        2.0 * 4096.0 * 4096.0 * 4096.0;

    const double ops_per_inner_loop =
        (double)blocks *
        WARPS_PER_BLOCK *
        ACC_GROUPS *
        MMA_OPS;

    const int inner_loops =
        std::max(1, (int)std::ceil(target_ops / ops_per_inner_loop));

    const double actual_ops =
        ops_per_inner_loop * inner_loops;

    float* sink = nullptr;
    check(cudaMalloc(&sink, sizeof(float) * blocks * WARPS_PER_BLOCK),
          "cudaMalloc");

    std::printf("========================================\n");
    std::printf("MXFP4 TensorCore Peak\n");
    std::printf("Device              : %d\n", dev);
    std::printf("Name                : %s\n", prop.name);
    std::printf("Compute Capability  : %d.%d\n", prop.major, prop.minor);
    std::printf("SM count            : %d\n", prop.multiProcessorCount);
    std::printf("MMA                 : m16n16k64\n");
    std::printf("MMA OPS             : %.0f\n", MMA_OPS);
    std::printf("Blocks              : %d\n", blocks);
    std::printf("Threads/block       : %d\n", THREADS);
    std::printf("Warps/block         : %d\n", WARPS_PER_BLOCK);
    std::printf("Accumulator groups  : %d\n", ACC_GROUPS);
    std::printf("Inner loops         : %d\n", inner_loops);
    std::printf("Target ops/launch   : %.0f\n", target_ops);
    std::printf("Actual ops/launch   : %.0f\n", actual_ops);
    std::printf("========================================\n");

    const char* acu_env = std::getenv("ACU_MODE");
    const bool acu_mode = acu_env && std::atoi(acu_env) != 0;

    if (acu_mode) {
        mxfp4_peak_kernel<<<blocks, THREADS>>>(sink, inner_loops);
        check(cudaGetLastError(), "ACU kernel launch");
        check(cudaDeviceSynchronize(), "ACU synchronize");
        std::printf("[ACU_MODE] exactly 1 MXFP4 kernel launch completed.\n");
        cudaFree(sink);
        return 0;
    }

    for (int i = 0; i < 50; ++i)
        mxfp4_peak_kernel<<<blocks, THREADS>>>(sink, inner_loops);

    check(cudaDeviceSynchronize(), "warmup");

    const int calib_launches = 50;
    const float calib_ms =
        run_batch(sink, blocks, inner_loops, calib_launches);

    const double one_ms =
        std::max(0.001, (double)calib_ms / calib_launches);

    const double target_runtime_ms = 20000.0;

    int repeats =
        (int)std::ceil(target_runtime_ms / one_ms);

    repeats =
        std::max(200, std::min(repeats, 1000000));

    const float total_ms =
        run_batch(sink, blocks, inner_loops, repeats);

    const double avg_ms =
        (double)total_ms / repeats;

    const double tops =
        actual_ops / (avg_ms * 1e-3) / 1e12;

    std::printf("Calibration         : %.6f ms/launch\n", one_ms);
    std::printf("Repeat              : %d\n", repeats);
    std::printf("Total time          : %.3f ms\n", total_ms);
    std::printf("Average time        : %.6f ms\n", avg_ms);
    std::printf("MXFP4 throughput    : %.3f TOPS\n", tops);

    cudaFree(sink);
    return 0;
}
