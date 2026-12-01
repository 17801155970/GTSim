#include <cuda_runtime.h>
#include <cuda_profiler_api.h>

#include <cstdio>
#include <cstdlib>
#include <string>

#include "cutlass/cutlass.h"
#include "cutlass/half.h"
#include "cutlass/layout/matrix.h"
#include "cutlass/tensor_ref.h"
#include "cutlass/util/device_rmsnorm.h"

#define CUDA_CHECK(x) do {                                      \
  cudaError_t e = (x);                                          \
  if (e != cudaSuccess) {                                       \
    fprintf(stderr, "CUDA error %s:%d: %s\n",                   \
            __FILE__, __LINE__, cudaGetErrorString(e));         \
    exit(1);                                                    \
  }                                                             \
} while (0)

using Element = cutlass::half_t;
using Layout = cutlass::layout::RowMajor;

__global__ void fill_half(Element* ptr, size_t n, Element value) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (; i < n; i += stride) ptr[i] = value;
}

void launch_rmsnorm(Element* output, const Element* input,
                    const Element* weight, int rows, int hidden,
                    float eps, cudaStream_t stream) {
  cutlass::TensorRef<Element, Layout> out_ref(output, Layout(hidden));
  cutlass::TensorRef<Element, Layout> in_ref(
      const_cast<Element*>(input), Layout(hidden));
  cutlass::TensorRef<Element, Layout> weight_ref(
      const_cast<Element*>(weight), Layout(hidden));
  cutlass::rmsnorm({rows, hidden}, out_ref, in_ref, weight_ref, stream, eps);
}

int main(int argc, char** argv) {
  int rows = argc > 1 ? atoi(argv[1]) : 131072;
  int hidden = argc > 2 ? atoi(argv[2]) : 4096;
  int warmup = argc > 3 ? atoi(argv[3]) : 100;
  int iters = argc > 4 ? atoi(argv[4]) : 50;
  bool profile = argc > 5 && std::string(argv[5]) == "profile";
  float eps = 1e-6f;

  size_t elements = (size_t)rows * hidden;
  size_t input_bytes = elements * sizeof(Element);
  size_t weight_bytes = (size_t)hidden * sizeof(Element);
  Element *input = nullptr, *output = nullptr, *weight = nullptr;
  CUDA_CHECK(cudaMalloc(&input, input_bytes));
  CUDA_CHECK(cudaMalloc(&output, input_bytes));
  CUDA_CHECK(cudaMalloc(&weight, weight_bytes));

  fill_half<<<1024, 256>>>(input, elements, Element(0.5f));
  fill_half<<<32, 256>>>(weight, hidden, Element(1.0f));
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  for (int i = 0; i < warmup; ++i) {
    launch_rmsnorm(output, input, weight, rows, hidden, eps, 0);
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  if (profile) {
    CUDA_CHECK(cudaProfilerStart());
    launch_rmsnorm(output, input, weight, rows, hidden, eps, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaProfilerStop());
  }

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  CUDA_CHECK(cudaEventRecord(start));
  for (int i = 0; i < iters; ++i) {
    launch_rmsnorm(output, input, weight, rows, hidden, eps, 0);
  }
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));

  float total_ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
  double avg_ms = total_ms / iters;
  double io_bytes = 2.0 * input_bytes + weight_bytes;
  // Logical accesses: input twice, per-element weight, and output once.
  // The repeated weight loads are normally cache hits, not DRAM traffic.
  double logical_bytes = 4.0 * input_bytes;
  double io_gbps = io_bytes / (avg_ms / 1e3) / 1e9;
  double logical_gbps = logical_bytes / (avg_ms / 1e3) / 1e9;

  Element checksum{};
  CUDA_CHECK(cudaMemcpy(&checksum, output, sizeof(checksum),
                        cudaMemcpyDeviceToHost));
  printf("backend=cutlass_device_rmsnorm rows=%d hidden=%d input_mib=%.3f "
         "avg_ms=%.6f io_effective_GBps=%.3f "
         "rmsnorm_logical_4stream_GBps=%.3f checksum=%.6f\n",
         rows, hidden, input_bytes / 1048576.0, avg_ms,
         io_gbps, logical_gbps, float(checksum));

  cudaFree(input);
  cudaFree(output);
  cudaFree(weight);
  return 0;
}
