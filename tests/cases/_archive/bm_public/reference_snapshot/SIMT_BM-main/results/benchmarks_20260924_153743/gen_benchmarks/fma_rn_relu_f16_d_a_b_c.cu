
#include <stdio.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#include <cuda_bf16.h>
#endif

#define CHECK(call) \
{ \
    const cudaError_t error = call; \
    if (error != cudaSuccess) \
    { \
        printf("Error: %s:%d, ", __FILE__, __LINE__); \
        printf("code:%d, reason: %s\n", error, cudaGetErrorString(error)); \
        exit(1); \
    } \
}

// 注意：这里 r0-r7 使用目标类型 (DST_TYPE)，val 使用源类型 (SRC_TYPE)
// 约束符也分开了：DST_CONSTRAINT 和 SRC_CONSTRAINT
#define OP_ASM \
    asm volatile ("fma.rn.relu.f16 %0, %0, %1, %1;" : "+h"(r0) : "h"(val) ); \
    asm volatile ("fma.rn.relu.f16 %0, %0, %1, %1;" : "+h"(r1) : "h"(val) ); \
    asm volatile ("fma.rn.relu.f16 %0, %0, %1, %1;" : "+h"(r2) : "h"(val) ); \
    asm volatile ("fma.rn.relu.f16 %0, %0, %1, %1;" : "+h"(r3) : "h"(val) ); \
    asm volatile ("fma.rn.relu.f16 %0, %0, %1, %1;" : "+h"(r4) : "h"(val) ); \
    asm volatile ("fma.rn.relu.f16 %0, %0, %1, %1;" : "+h"(r5) : "h"(val) ); \
    asm volatile ("fma.rn.relu.f16 %0, %0, %1, %1;" : "+h"(r6) : "h"(val) ); \
    asm volatile ("fma.rn.relu.f16 %0, %0, %1, %1;" : "+h"(r7) : "h"(val) );

#define OP_32    OP_ASM OP_ASM OP_ASM OP_ASM
#define OP_128   OP_32 OP_32 OP_32 OP_32
#define OP_512   OP_128 OP_128 OP_128 OP_128
#define OP_1024  OP_512 OP_512

// 输出指针使用 DST_TYPE
__global__ void benchmark_ops_per_cycle(int iterations, long long *duration_cycles, unsigned short *output) {
    // 初始化源数据 (使用 SRC_TYPE)
    // 引入虚假依赖，防止编译器优化
    unsigned short val = (unsigned short)1; 
    if (output != nullptr) {
        val = val + (unsigned short)((unsigned long long)output & 1);
    }
    
    // 初始化目标寄存器 (使用 DST_TYPE)
    unsigned short r0 = (unsigned short)threadIdx.x;
    unsigned short r1 = r0 + (unsigned short)1;
    unsigned short r2 = r0 + (unsigned short)2;
    unsigned short r3 = r0 + (unsigned short)3;
    unsigned short r4 = r0 + (unsigned short)4;
    unsigned short r5 = r0 + (unsigned short)5;
    unsigned short r6 = r0 + (unsigned short)6;
    unsigned short r7 = r0 + (unsigned short)7;

    asm volatile("bar.sync 0;"); 

    long long start_clock = 0;
    if (threadIdx.x == 0) {
        start_clock = clock64();
    }

    asm volatile("":::"memory");

    #pragma unroll 1
    for (int i = 0; i < iterations; ++i) {
        OP_1024
    }

    asm volatile("":::"memory");

    if (threadIdx.x == 0) {
        long long end_clock = clock64();
        *duration_cycles = (end_clock - start_clock);
    }

    output[threadIdx.x] = (unsigned short)(r0 + r1 + r2 + r3 + r4 + r5 + r6 + r7);
}

int main(int argc, char **argv) {
    int dev = 0;
    CHECK(cudaSetDevice(dev));
    
    long long ops_per_loop = 1024; 
    int iterations = 10000; 
    int threads_per_block = 256;
    int blocks = 1;

    long long *d_duration;
    unsigned short *d_output; // 输出 Buffer 使用 DST_TYPE
    CHECK(cudaMalloc(&d_duration, sizeof(long long)));
    CHECK(cudaMalloc(&d_output, sizeof(unsigned short) * threads_per_block * blocks));

    benchmark_ops_per_cycle<<<blocks, threads_per_block>>>(100, d_duration, d_output);
    CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    CHECK(cudaEventRecord(start));
    benchmark_ops_per_cycle<<<blocks, threads_per_block>>>(iterations, d_duration, d_output);
    CHECK(cudaEventRecord(stop));
    
    CHECK(cudaEventSynchronize(stop));

    float milliseconds = 0;
    CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    double seconds = milliseconds / 1000.0;

    long long h_duration_cycles;
    CHECK(cudaMemcpy(&h_duration_cycles, d_duration, sizeof(long long), cudaMemcpyDeviceToHost));

    long long total_ops_in_block = (long long)threads_per_block * ops_per_loop * iterations;
    double tflops = (double)total_ops_in_block / seconds / 1e12;
    double ops_per_cycle = 0;
    if (h_duration_cycles > 0) {
         ops_per_cycle = (double)total_ops_in_block / (double)h_duration_cycles;
    }
    
    printf("DATA|%d|%d|%lld|%lld|%lld|%lld|%.6f|%.4f\n", 
        threads_per_block * blocks, 
        iterations, 
        ops_per_loop, 
        total_ops_in_block,
        h_duration_cycles, 
        h_duration_cycles, 
        tflops, 
        ops_per_cycle
    );
    
    cudaFree(d_duration);
    cudaFree(d_output);
    return 0;
}
