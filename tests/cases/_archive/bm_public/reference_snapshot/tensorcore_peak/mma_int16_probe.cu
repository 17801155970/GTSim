#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

static void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "[CUDA ERROR] %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__global__ void mma_int16_kernel(int* out) {
    // Candidate layout:
    // m16n8k8, S16 x S16 -> S32
    //
    // A fragment: 8 x s16  -> 4 x b32 regs
    // B fragment: 4 x s16  -> 2 x b32 regs
    // C/D:        4 x s32  -> 4 x b32 regs
    //
    // Pack all input elements as 1.
    uint32_t a0 = 0x00010001u;
    uint32_t a1 = 0x00010001u;
    uint32_t a2 = 0x00010001u;
    uint32_t a3 = 0x00010001u;

    uint32_t b0 = 0x00010001u;
    uint32_t b1 = 0x00010001u;

    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;

    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.s32.s16.s16.s32 "
        "{%0,%1,%2,%3}, "
        "{%4,%5,%6,%7}, "
        "{%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1)
    );

    if ((threadIdx.x & 31) == 0) {
        const int warp = threadIdx.x >> 5;
        out[blockIdx.x * (blockDim.x / 32) + warp] = d0 + d1 + d2 + d3;
    }
}

int main() {
    int dev = 0;
    check(cudaGetDevice(&dev), "cudaGetDevice");

    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");

    std::printf("Device              : %d\n", dev);
    std::printf("Name                : %s\n", prop.name);
    std::printf("Compute Capability  : %d.%d\n", prop.major, prop.minor);
    std::printf("Probe               : mma.sync m16n8k8 s32.s16.s16.s32\n");

    int* d = nullptr;
    check(cudaMalloc(&d, sizeof(int) * 8), "cudaMalloc");

    mma_int16_kernel<<<1, 32>>>(d);
    check(cudaGetLastError(), "kernel launch");
    check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    int h = 0;
    check(cudaMemcpy(&h, d, sizeof(int), cudaMemcpyDeviceToHost), "cudaMemcpy");
    std::printf("Kernel completed. Sample result = %d\n", h);

    cudaFree(d);
    return 0;
}
