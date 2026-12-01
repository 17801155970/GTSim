#include <cstdio>
#include <cuda_runtime.h>

__device__ __forceinline__
int mul_s16_wide(short a, short b)
{
    int out;
    asm volatile(
        "mul.wide.s16 %0, %1, %2;"
        : "=r"(out)
        : "h"(a), "h"(b)
    );
    return out;
}

__global__ void test_kernel(int *out)
{
    // 1. 强制 INT16 * INT16 -> INT32
    short a = 123;
    short b = -45;
    out[0] = mul_s16_wide(a, b);

    // 2. INT16 * INT8 混合精度 dot product
    short2 A = make_short2(100, -20);
    char4  B = make_char4(3, 4, 5, 6);

    out[1] = __dp2a_lo(A, B, 7);
    out[2] = __dp2a_hi(A, B, 7);
}

int main()
{
    int *d;
    int h[3] = {};

    cudaMalloc(&d, sizeof(h));

    test_kernel<<<1,1>>>(d);

    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("kernel error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);

    printf("INT16 * INT16       = %d (expect %d)\n",
           h[0], 123 * -45);

    printf("INT16 * INT8 dp2a.lo = %d (expect %d)\n",
           h[1], 100*3 + (-20)*4 + 7);

    printf("INT16 * INT8 dp2a.hi = %d (expect %d)\n",
           h[2], 100*5 + (-20)*6 + 7);

    cudaFree(d);
}