#include "mma_int16_probe.hgfb.c"

template <typename T>
static inline T *__cudaAddressOf(T &val) 
{
    return (T *)((void *)(&(const_cast<char &>(reinterpret_cast<const volatile char &>(val)))));
}

extern "C" {
extern cudaError_t cudaLaunchKernel(const void *func,
                                    dim3 gridDim,
                                    dim3 blockDim,
                                    void **args,
                                    size_t sharedMem,
                                    cudaStream_t stream);

extern void** __cudaRegisterFatBinary(void *fatCubin);

extern void __cudaUnregisterFatBinary(void **fatCubinHandle);

extern void __cudaRegisterFunction(void **fatCubinHandle,
                                   const char *hostFun,
                                   char *deviceFun,
                                   const char *deviceName,
                                   int thread_limit,
                                   uint3 *tid,
                                   uint3 *bid,
                                   dim3*bDim,
                                   dim3 *gDim,
                                   int *wSize);

extern void __cudaRegisterVar(void **fatCubinHandle,
                              char *hostVar,
                              char *deviceAddress,
                              const char *deviceName,
                              int ext, size_t size,
                              int constant,
                              int global);

extern void __cudaRegisterManagedVar(void **fatCubinHandle,
                              void **hostVarPtrAddress,
                              char *deviceAddress,
                              const char *deviceName,
                              int ext, size_t size,
                              int constant,
                              int global);

extern cudaError_t __cudaPopCallConfiguration(dim3 *gridDim,
                                              dim3 *blockDim,
                                              size_t *sharedMem,
                                              void *stream);

extern void __cudaRegisterTexture(void **fatCubinHandle,
                              const struct textureReference  *hostVar,
                              void **deviceAddress,
                              const char *deviceName,
                              int dim,
                              int norm,
                              int ext);
}
#if (!defined(__GNUC__) || (defined(__GNUC__) && (__GNUC__ < 4 || (__GNUC__ == 4 && __GNUC_MINOR__ < 3))))
#define __full_specialization_static static
#else
#define __full_specialization_static
#endif
#define __hggcLaunchPrologue(size) \
        void * __args_arr[size]; \
        int __args_idx = 0

#define __hggcSetupArg(arg/*, offset*/) \
        __args_arr[__args_idx] = (void *)__cudaAddressOf(arg); ++__args_idx

#define __hggcSetupArgSimple(arg/*, offset*/) \
        __args_arr[__args_idx] = (void *)(char *)&arg; ++__args_idx

#define __hggcLaunch(fun) \
        {\
          dim3 __gridDim, __blockDim;\
          size_t __sharedMem; \
          cudaStream_t __stream; \
          if (__cudaPopCallConfiguration(&__gridDim, &__blockDim, &__sharedMem, &__stream) != /*hggcSuccess*/0) \
            return; \
          if (__args_idx == 0) {\
            (void)cudaLaunchKernel(fun, __gridDim, __blockDim, &__args_arr[__args_idx], __sharedMem, __stream);\
          } else { \
            (void)cudaLaunchKernel(fun, __gridDim, __blockDim, &__args_arr[0], __sharedMem, __stream);\
          }\
        }

static void** __cuda_gpubin_handle;

static void __cuda_module_ctor(void) __attribute__((__constructor__));
static void __cuda_module_dtor(void);

static void __device_stub__Z16mma_int16_kernelPi(int * out) {
    __hggcLaunchPrologue(1);
    __hggcSetupArgSimple(out);
    __hggcLaunch(((char*)((void ( *)(int *))::mma_int16_kernel)));
}

# 13 "/bmcp_lvm_fs/xxy/BM/tensorcore_peak/mma_int16_probe.cu"
void mma_int16_kernel(int * out)
# 13 "/bmcp_lvm_fs/xxy/BM/tensorcore_peak/mma_int16_probe.cu"
{ __device_stub__Z16mma_int16_kernelPi(out);
# 47 "/bmcp_lvm_fs/xxy/BM/tensorcore_peak/mma_int16_probe.cu"
}
# 1 "mma_int16_probe-host.cpp"

static void __cuda_register_globals(void** gpubin_handle) {
    __cudaRegisterFunction(gpubin_handle,
                           ((const char*)((void ( *)(int *))::mma_int16_kernel)),
                           (char*)"_Z16mma_int16_kernelPi",
                           "_Z16mma_int16_kernelPi",
                           -1,
                           0,
                           0,
                           0,
                           0,
                           0);
}

static void __cuda_module_ctor(void) {
    __cuda_gpubin_handle = __cudaRegisterFatBinary((void*)(&__fatDeviceText));
    __cuda_register_globals(__cuda_gpubin_handle);
    atexit(__cuda_module_dtor);
}

static void __cuda_module_dtor(void) {
    __cudaUnregisterFatBinary(__cuda_gpubin_handle);
}

