#include <cuda_runtime.h>
#include <stdio.h>

__global__ void test(int *p) {
    if (threadIdx.x == 0)
        p[0] = 123;
}

int main() {
    int *d;
    cudaError_t e;

    e = cudaMalloc(&d, sizeof(int));
    printf("malloc: %s\n", cudaGetErrorString(e));

    test<<<1, 32>>>(d);

    e = cudaGetLastError();
    printf("launch: %s\n", cudaGetErrorString(e));

    e = cudaDeviceSynchronize();
    printf("sync: %s\n", cudaGetErrorString(e));

    return 0;
}