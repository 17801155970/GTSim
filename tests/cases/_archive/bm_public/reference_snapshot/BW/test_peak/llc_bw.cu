#include <cuda_runtime.h>
#include <cuda_profiler_api.h>

#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(x) do {                                      \
  cudaError_t e = (x);                                          \
  if (e != cudaSuccess) {                                       \
    fprintf(stderr, "CUDA error %s:%d: %s\n",                   \
            __FILE__, __LINE__, cudaGetErrorString(e));         \
    exit(1);                                                    \
  }                                                            \
} while (0)

extern "C" __global__
void init_kernel_u4(uint4* a, size_t n) {
  size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = gridDim.x * blockDim.x;

  for (size_t i = tid; i < n; i += stride) {
    unsigned x = (unsigned)i;
    a[i] = make_uint4(x,
                      x * 1664525u + 1013904223u,
                      x ^ 0x5a5a5a5au,
                      ~x);
  }
}

__global__ void power_warmup_kernel(uint4* sink,
                                    unsigned long long target_cycles) {
  unsigned x = blockIdx.x * blockDim.x + threadIdx.x + 1u;
  unsigned long long start = clock64();
  while (clock64() - start < target_cycles) {
#pragma unroll
    for (int k = 0; k < 32; ++k) {
      x = x * 1664525u + 1013904223u;
      x ^= x >> 13;
    }
  }
  if (threadIdx.x == 0) {
    sink[blockIdx.x].x = x;
  }
}

extern "C" __global__
void llc_read_kernel_u4(const uint4* __restrict__ a,
                        uint4* __restrict__ sink,
                        size_t n,
                        int iters) {
  size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = gridDim.x * blockDim.x;

  uint4 acc = make_uint4(0, 0, 0, 0);

  for (int t = 0; t < iters; ++t) {
    // 65535 is odd, so power-of-two working sets get a full-period offset
    // sequence.  Each warp still reads contiguous uint4 values, but long
    // runs no longer repeat the same L2 set mapping every 2048 iterations.
    size_t offset = ((size_t)t * 65535) % n;

    for (size_t i = tid; i < n; i += stride) {
      size_t j = i + offset;
      if (j >= n) j -= n;

      uint4 v = a[j];
      acc.x ^= v.x;
      acc.y ^= v.y;
      acc.z ^= v.z;
      acc.w ^= v.w;
    }
  }

  sink[tid] = acc;
}

int main(int argc, char** argv) {
  // ZW-M890P exposes a 32 MiB LLC.  A 32 MiB streaming footprint minimizes
  // L2 hits while still remaining resident in LLC after warmup.
  int mib = argc > 1 ? atoi(argv[1]) : 32;
  int iters = argc > 2 ? atoi(argv[2]) : 5000;
  int requested_blocks = argc > 3 ? atoi(argv[3]) : 0;

  const int threads = 256;

  int device = 0;
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

  int resident_blocks_per_cu = 0;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &resident_blocks_per_cu, llc_read_kernel_u4, threads, 0));

  // Do not launch multiple waves.  With the old 1024-block grid, each wave
  // repeatedly consumed its small partition before later waves ran, so most
  // requests hit L2 instead of exercising LLC.  One block fewer than the
  // occupancy limit per CU was the best measured LLC configuration on M890P.
  int target_blocks_per_cu = resident_blocks_per_cu > 1
                                 ? resident_blocks_per_cu - 1
                                 : resident_blocks_per_cu;
  int resident_target = prop.multiProcessorCount * target_blocks_per_cu;
  int blocks = requested_blocks;
  if (blocks <= 0 || blocks > resident_target) {
    blocks = resident_target;
  }

  size_t bytes = (size_t)mib * 1024 * 1024;
  bytes = bytes / sizeof(uint4) * sizeof(uint4);
  size_t nvec = bytes / sizeof(uint4);

  uint4 *d_a = nullptr, *d_sink = nullptr;

  size_t sink_bytes = (size_t)blocks * threads * sizeof(uint4);

  CUDA_CHECK(cudaMalloc(&d_a, bytes));
  CUDA_CHECK(cudaMalloc(&d_sink, sink_bytes));

  init_kernel_u4<<<blocks, threads>>>(d_a, nvec);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  // Peak measurements are otherwise strongly affected by the idle power
  // state.  Use an ALU-only ramp so the LLC data and its L2 mapping remain
  // untouched.  clockRate is in kHz, i.e. cycles per millisecond.
  const int power_warmup_ms = 1500;
  int clock_rate_khz = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(
      &clock_rate_khz, cudaDevAttrClockRate, device));
  unsigned long long power_warmup_cycles =
      (unsigned long long)clock_rate_khz * power_warmup_ms;
  power_warmup_kernel<<<prop.multiProcessorCount * resident_blocks_per_cu,
                        threads>>>(d_sink, power_warmup_cycles);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  // Fill LLC without training the small per-CU L2 working partitions for a
  // long time.  Keep warmup outside the ACU profile range.
  for (int w = 0; w < 5; ++w) {
    llc_read_kernel_u4<<<blocks, threads>>>(d_a, d_sink, nvec, 20);
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  CUDA_CHECK(cudaProfilerStart());

  CUDA_CHECK(cudaEventRecord(start));
  llc_read_kernel_u4<<<blocks, threads>>>(d_a, d_sink, nvec, iters);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));

  CUDA_CHECK(cudaProfilerStop());

  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

  uint4 h;
  CUDA_CHECK(cudaMemcpy(&h, d_sink, sizeof(h), cudaMemcpyDeviceToHost));

  double user_bytes = (double)bytes * iters;
  double user_gbs = user_bytes / (ms / 1e3) / 1e9;

  printf("LLC read test\n");
  printf("device=%s, compute_units=%d, resident_blocks_per_cu=%d\n",
         prop.name, prop.multiProcessorCount, resident_blocks_per_cu);
  printf("working_set=%d MiB, iters=%d, requested_blocks=%d, "
         "effective_blocks=%d, threads=%d\n",
         mib, iters, requested_blocks, blocks, threads);
  printf("kernel_time=%.3f ms, requested_read_BW=%.3f GB/s\n",
         ms, user_gbs);
  printf("checksum=%u %u %u %u\n", h.x, h.y, h.z, h.w);

  cudaFree(d_a);
  cudaFree(d_sink);
  return 0;
}

// nvcc -O3 -arch=sm_89 llc_bw.cu -o llc_bw
// acu \
//   --profile-from-start off \
//   --metrics="regex:^llc.*$,regex:^l2__bytes.*$,regex:^kvd__bytes.*$,regex:^kvd__transactions.*$,regex:^dram.*$" \
//   --launch-count 1 \
//   --kill no \
//   -o llc_read \
//   ./llc_bw 32 5000 0
