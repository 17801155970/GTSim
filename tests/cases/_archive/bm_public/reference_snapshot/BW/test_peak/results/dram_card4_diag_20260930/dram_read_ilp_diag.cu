#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CUDA_CHECK(x) do {                                      \
  cudaError_t e = (x);                                          \
  if (e != cudaSuccess) {                                       \
    fprintf(stderr, "CUDA error %s:%d: %s\n",                   \
            __FILE__, __LINE__, cudaGetErrorString(e));         \
    exit(1);                                                    \
  }                                                             \
} while (0)

extern "C" __global__
void read_u4_xor1(const uint4* __restrict__ a,
                  uint4* __restrict__ sink,
                  size_t n,
                  int iters) {
  size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = gridDim.x * blockDim.x;
  uint4 acc = make_uint4(0, 0, 0, 0);
  for (int t = 0; t < iters; ++t) {
    for (size_t i = tid; i < n; i += stride) {
      uint4 v = a[i];
      acc.x ^= v.x;
      acc.y ^= v.y;
      acc.z ^= v.z;
      acc.w ^= v.w;
    }
  }
  sink[tid] = acc;
}

template <int ILP>
__global__ void read_u4_ilp(const uint4* __restrict__ a,
                            uint4* __restrict__ sink,
                            size_t n,
                            int iters) {
  size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = gridDim.x * blockDim.x;
  size_t chunk = n / ILP;
  uint4 acc[ILP];

#pragma unroll
  for (int k = 0; k < ILP; ++k) acc[k] = make_uint4(0, 0, 0, 0);

  for (int t = 0; t < iters; ++t) {
    for (size_t i = tid; i < chunk; i += stride) {
#pragma unroll
      for (int k = 0; k < ILP; ++k) {
        uint4 v = a[(size_t)k * chunk + i];
        acc[k].x ^= v.x;
        acc[k].y ^= v.y;
        acc[k].z ^= v.z;
        acc[k].w ^= v.w;
      }
    }
  }

  uint4 out = make_uint4(0, 0, 0, 0);
#pragma unroll
  for (int k = 0; k < ILP; ++k) {
    out.x ^= acc[k].x;
    out.y ^= acc[k].y;
    out.z ^= acc[k].z;
    out.w ^= acc[k].w;
  }
  sink[tid] = out;
}

template <int ILP>
__global__ void read_u4_seq_ilp(const uint4* __restrict__ a,
                                uint4* __restrict__ sink,
                                size_t n,
                                int iters) {
  size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = gridDim.x * blockDim.x;
  uint4 acc[ILP];

#pragma unroll
  for (int k = 0; k < ILP; ++k) acc[k] = make_uint4(0, 0, 0, 0);

  for (int t = 0; t < iters; ++t) {
    size_t i = tid;
    for (; i + (size_t)(ILP - 1) * stride < n;
         i += (size_t)ILP * stride) {
#pragma unroll
      for (int k = 0; k < ILP; ++k) {
        uint4 v = a[i + (size_t)k * stride];
        acc[k].x ^= v.x;
        acc[k].y ^= v.y;
        acc[k].z ^= v.z;
        acc[k].w ^= v.w;
      }
    }
    for (; i < n; i += stride) {
      uint4 v = a[i];
      acc[0].x ^= v.x;
      acc[0].y ^= v.y;
      acc[0].z ^= v.z;
      acc[0].w ^= v.w;
    }
  }

  uint4 out = make_uint4(0, 0, 0, 0);
#pragma unroll
  for (int k = 0; k < ILP; ++k) {
    out.x ^= acc[k].x;
    out.y ^= acc[k].y;
    out.z ^= acc[k].z;
    out.w ^= acc[k].w;
  }
  sink[tid] = out;
}

extern "C" __global__
void read_u64_xor1(const ulonglong2* __restrict__ a,
                   ulonglong2* __restrict__ sink,
                   size_t n,
                   int iters) {
  size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = gridDim.x * blockDim.x;
  ulonglong2 acc = make_ulonglong2(0, 0);
  for (int t = 0; t < iters; ++t) {
    for (size_t i = tid; i < n; i += stride) {
      ulonglong2 v = a[i];
      acc.x ^= v.x;
      acc.y ^= v.y;
    }
  }
  sink[tid] = acc;
}

extern "C" __global__
void read_volatile_u32x4(const uint4* a,
                         uint4* sink,
                         size_t n,
                         int iters) {
  size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = gridDim.x * blockDim.x;
  const volatile uint4* p = a;
  for (int t = 0; t < iters; ++t) {
    for (size_t i = tid; i < n; i += stride) {
      unsigned x = p[i].x;
      unsigned y = p[i].y;
      unsigned z = p[i].z;
      unsigned w = p[i].w;
      (void)x;
      (void)y;
      (void)z;
      (void)w;
    }
  }
  if (tid == 0) sink[0] = make_uint4(0, 0, 0, 0);
}

template <int ILP>
__global__ void read_u64_ilp(const ulonglong2* __restrict__ a,
                             ulonglong2* __restrict__ sink,
                             size_t n,
                             int iters) {
  size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = gridDim.x * blockDim.x;
  size_t chunk = n / ILP;
  ulonglong2 acc[ILP];

#pragma unroll
  for (int k = 0; k < ILP; ++k) acc[k] = make_ulonglong2(0, 0);

  for (int t = 0; t < iters; ++t) {
    for (size_t i = tid; i < chunk; i += stride) {
#pragma unroll
      for (int k = 0; k < ILP; ++k) {
        ulonglong2 v = a[(size_t)k * chunk + i];
        acc[k].x ^= v.x;
        acc[k].y ^= v.y;
      }
    }
  }

  ulonglong2 out = make_ulonglong2(0, 0);
#pragma unroll
  for (int k = 0; k < ILP; ++k) {
    out.x ^= acc[k].x;
    out.y ^= acc[k].y;
  }
  sink[tid] = out;
}

template <typename Kernel, typename T>
void run_case(const char* name, Kernel kernel, const T* data, T* sink,
              size_t n, size_t bytes, int blocks, int threads,
              int warmup_iters, int iters) {
  int blocks_per_cu = 0;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks_per_cu, kernel, threads, 0));

  kernel<<<blocks, threads>>>(data, sink, n, warmup_iters);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  CUDA_CHECK(cudaEventRecord(start));
  kernel<<<blocks, threads>>>(data, sink, n, iters);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));

  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
  double gbs = (double)bytes * iters / (ms / 1e3) / 1e9;
  printf("variant=%s blocks=%d threads=%d resident_blocks_per_cu=%d "
         "time_ms=%.3f bandwidth_GBps=%.3f\n",
         name, blocks, threads, blocks_per_cu, ms, gbs);
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
}

int main(int argc, char** argv) {
  double gib = argc > 1 ? atof(argv[1]) : 16.0;
  int iters = argc > 2 ? atoi(argv[2]) : 100;
  int blocks = argc > 3 ? atoi(argv[3]) : 156;
  int threads = argc > 4 ? atoi(argv[4]) : 512;
  int warmup_iters = argc > 5 ? atoi(argv[5]) : 100;

  size_t bytes = (size_t)(gib * 1024.0 * 1024.0 * 1024.0);
  bytes = bytes / sizeof(uint4) * sizeof(uint4);
  size_t n = bytes / sizeof(uint4);

  uint4* data = nullptr;
  uint4* sink = nullptr;
  CUDA_CHECK(cudaMalloc(&data, bytes));
  CUDA_CHECK(cudaMalloc(&sink, (size_t)blocks * threads * sizeof(uint4)));
  CUDA_CHECK(cudaMemset(data, 0xa5, bytes));
  CUDA_CHECK(cudaDeviceSynchronize());

  printf("array_GiB=%.2f iters=%d warmup_iters=%d\n",
         bytes / 1024.0 / 1024.0 / 1024.0, iters, warmup_iters);
  run_case("u4_xor1", read_u4_xor1, data, sink, n, bytes,
           blocks, threads, warmup_iters, iters);
  run_case("u4_ilp2", read_u4_ilp<2>, data, sink, n, bytes,
           blocks, threads, warmup_iters, iters);
  run_case("u4_ilp4", read_u4_ilp<4>, data, sink, n, bytes,
           blocks, threads, warmup_iters, iters);
  run_case("u4_ilp8", read_u4_ilp<8>, data, sink, n, bytes,
           blocks, threads, warmup_iters, iters);
  run_case("u4_seq2", read_u4_seq_ilp<2>, data, sink, n, bytes,
           blocks, threads, warmup_iters, iters);
  run_case("u4_seq4", read_u4_seq_ilp<4>, data, sink, n, bytes,
           blocks, threads, warmup_iters, iters);
  run_case("u4_seq8", read_u4_seq_ilp<8>, data, sink, n, bytes,
           blocks, threads, warmup_iters, iters);
  run_case("volatile_u32x4", read_volatile_u32x4, data, sink, n, bytes,
           blocks, threads, warmup_iters, iters);

  auto* data64 = reinterpret_cast<ulonglong2*>(data);
  auto* sink64 = reinterpret_cast<ulonglong2*>(sink);
  run_case("u64_xor1", read_u64_xor1, data64, sink64, n, bytes,
           blocks, threads, warmup_iters, iters);
  run_case("u64_ilp2", read_u64_ilp<2>, data64, sink64, n, bytes,
           blocks, threads, warmup_iters, iters);
  run_case("u64_ilp4", read_u64_ilp<4>, data64, sink64, n, bytes,
           blocks, threads, warmup_iters, iters);
  run_case("u64_ilp8", read_u64_ilp<8>, data64, sink64, n, bytes,
           blocks, threads, warmup_iters, iters);

  CUDA_CHECK(cudaFree(data));
  CUDA_CHECK(cudaFree(sink));
  return 0;
}
