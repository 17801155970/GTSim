#include <cuda_runtime.h>
#include <cuda_profiler_api.h>

#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(x) do {                                      \
  cudaError_t e = (x);                                          \
  if (e != cudaSuccess) {                                       \
    fprintf(stderr, "CUDA error %s:%d: %s\n",                  \
            __FILE__, __LINE__, cudaGetErrorString(e));         \
    exit(1);                                                    \
  }                                                             \
} while (0)

__global__ void init_kernel_u4(uint4* data, size_t n) {
  size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t step = (size_t)gridDim.x * blockDim.x;
  for (size_t i = tid; i < n; i += step) {
    unsigned x = (unsigned)i;
    data[i] = make_uint4(x, x * 1664525u + 1013904223u,
                         x ^ 0x5a5a5a5au, ~x);
  }
}

// One transaction is one coalesced warp load: 32 lanes x uint4 = 512 B.
// BURST consecutive transactions are issued before the warp jumps to the
// next burst start. stride_tx is measured in 512-byte transactions.
template <int BURST>
__global__ void read_burst_stride_kernel(const uint4* __restrict__ data,
                                         uint4* __restrict__ sink,
                                         size_t burst_count,
                                         size_t stride_tx,
                                         int iters) {
  const unsigned lane = threadIdx.x & 31u;
  const size_t global_thread =
      (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t global_warp = global_thread >> 5;
  const size_t total_warps =
      ((size_t)gridDim.x * blockDim.x) >> 5;
  const size_t stride_vec = stride_tx * 32;

  uint4 acc[BURST];
#pragma unroll
  for (int k = 0; k < BURST; ++k) {
    acc[k] = make_uint4(0, 0, 0, 0);
  }

  for (int t = 0; t < iters; ++t) {
    for (size_t burst_id = global_warp;
         burst_id < burst_count;
         burst_id += total_warps) {
      const size_t base = burst_id * stride_vec + lane;
#pragma unroll
      for (int k = 0; k < BURST; ++k) {
        uint4 v = data[base + (size_t)k * 32];
        acc[k].x ^= v.x;
        acc[k].y ^= v.y;
        acc[k].z ^= v.z;
        acc[k].w ^= v.w;
      }
    }
  }

  uint4 result = make_uint4(0, 0, 0, 0);
#pragma unroll
  for (int k = 0; k < BURST; ++k) {
    result.x ^= acc[k].x;
    result.y ^= acc[k].y;
    result.z ^= acc[k].z;
    result.w ^= acc[k].w;
  }
  sink[global_thread] = result;
}

template <int BURST>
static int occupancy_blocks_per_cu(int threads) {
  int blocks = 0;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks, read_burst_stride_kernel<BURST>, threads, 0));
  return blocks;
}

static int blocks_per_cu_for_burst(int burst, int threads) {
  switch (burst) {
    case 1: return occupancy_blocks_per_cu<1>(threads);
    case 2: return occupancy_blocks_per_cu<2>(threads);
    case 4: return occupancy_blocks_per_cu<4>(threads);
    case 8: return occupancy_blocks_per_cu<8>(threads);
    case 16: return occupancy_blocks_per_cu<16>(threads);
    default:
      fprintf(stderr, "burst must be one of 1,2,4,8,16\n");
      exit(1);
  }
}

template <int BURST>
static void launch(const uint4* data, uint4* sink, size_t burst_count,
                   size_t stride_tx, int iters, int blocks, int threads) {
  read_burst_stride_kernel<BURST><<<blocks, threads>>>(
      data, sink, burst_count, stride_tx, iters);
}

static void launch_for_burst(int burst, const uint4* data, uint4* sink,
                             size_t burst_count, size_t stride_tx, int iters,
                             int blocks, int threads) {
  switch (burst) {
    case 1: launch<1>(data, sink, burst_count, stride_tx, iters, blocks, threads); break;
    case 2: launch<2>(data, sink, burst_count, stride_tx, iters, blocks, threads); break;
    case 4: launch<4>(data, sink, burst_count, stride_tx, iters, blocks, threads); break;
    case 8: launch<8>(data, sink, burst_count, stride_tx, iters, blocks, threads); break;
    case 16: launch<16>(data, sink, burst_count, stride_tx, iters, blocks, threads); break;
    default: break;
  }
}

int main(int argc, char** argv) {
  double gib = argc > 1 ? atof(argv[1]) : 8.0;
  int iters = argc > 2 ? atoi(argv[2]) : 10;
  int burst = argc > 3 ? atoi(argv[3]) : 1;
  size_t stride_tx = argc > 4 ? strtoull(argv[4], nullptr, 10) : 0;
  int blocks = argc > 5 ? atoi(argv[5]) : 0;
  int threads = argc > 6 ? atoi(argv[6]) : 512;
  int warmup_iters = argc > 7 ? atoi(argv[7]) : 20;

  if (gib <= 0 || iters < 1 || warmup_iters < 1 || threads < 32 ||
      threads % 32 != 0) {
    fprintf(stderr, "gib > 0; iters/warmup >= 1; threads must be a multiple of 32\n");
    return 1;
  }
  if (stride_tx == 0) stride_tx = (size_t)burst;
  if (stride_tx < (size_t)burst) {
    fprintf(stderr, "stride_tx must be >= burst (both in 512-byte warp transactions)\n");
    return 1;
  }

  int device = 0;
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  int blocks_per_cu = blocks_per_cu_for_burst(burst, threads);
  bool auto_blocks = blocks <= 0;
  if (auto_blocks) blocks = prop.multiProcessorCount * blocks_per_cu;

  size_t bytes = (size_t)(gib * 1024.0 * 1024.0 * 1024.0);
  bytes = bytes / sizeof(uint4) * sizeof(uint4);
  size_t nvec = bytes / sizeof(uint4);
  const size_t burst_vec = (size_t)burst * 32;
  const size_t stride_vec = stride_tx * 32;
  size_t burst_count = nvec < burst_vec ? 0 : 1 + (nvec - burst_vec) / stride_vec;
  if (burst_count == 0) {
    fprintf(stderr, "working set is smaller than one burst\n");
    return 1;
  }

  size_t sink_count = (size_t)blocks * threads;
  uint4* data = nullptr;
  uint4* sink = nullptr;
  CUDA_CHECK(cudaMalloc(&data, bytes));
  CUDA_CHECK(cudaMalloc(&sink, sink_count * sizeof(uint4)));
  init_kernel_u4<<<1024, 256>>>(data, nvec);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  launch_for_burst(burst, data, sink, burst_count, stride_tx,
                   warmup_iters, blocks, threads);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  CUDA_CHECK(cudaProfilerStart());
  CUDA_CHECK(cudaEventRecord(start));
  launch_for_burst(burst, data, sink, burst_count, stride_tx,
                   iters, blocks, threads);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  CUDA_CHECK(cudaProfilerStop());

  float elapsed_ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
  double bytes_per_iter =
      (double)burst_count * burst * 32.0 * sizeof(uint4);
  double requested_gbps =
      bytes_per_iter * iters / (elapsed_ms / 1e3) / 1e9;
  double coverage_pct = bytes_per_iter / bytes * 100.0;

  uint4 checksum{};
  CUDA_CHECK(cudaMemcpy(&checksum, sink, sizeof(checksum),
                        cudaMemcpyDeviceToHost));
  printf("array_gib=%.3f burst_tx=%d burst_bytes=%d stride_tx=%zu "
         "stride_bytes=%zu coverage_pct=%.6f iters=%d blocks=%d%s "
         "threads=%d warmup_iters=%d device_cus=%d "
         "resident_blocks_per_cu=%d\n",
         bytes / 1073741824.0, burst, burst * 512, stride_tx,
         stride_tx * 512, coverage_pct, iters, blocks,
         auto_blocks ? "(auto)" : "", threads, warmup_iters,
         prop.multiProcessorCount, blocks_per_cu);
  printf("kernel_time=%.6f ms, requested_read_BW=%.3f GB/s, "
         "bytes_per_iter=%.0f\n",
         elapsed_ms, requested_gbps, bytes_per_iter);
  printf("checksum=%u %u %u %u\n",
         checksum.x, checksum.y, checksum.z, checksum.w);

  cudaFree(data);
  cudaFree(sink);
  return 0;
}
