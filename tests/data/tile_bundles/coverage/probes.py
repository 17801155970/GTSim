"""Small compiler-side semantic coverage probes."""

import tilelang.ppu.language as T


def masked():

    @T.prim_func
    def kernel(A: T.Tensor((300,), "float32"), B: T.Tensor((300,), "float32")):
        with T.Kernel(3, threads=128) as block:
            data = T.alloc_fragment((128,), "float32")
            T.copy(A[block * 128], data)
            for i in T.Parallel(128):
                data[i] = data[i] + 1.0
                data[i] = data[i] * 2.0
            T.copy(data, B[block * 128])

    return kernel


def accumulating():

    @T.prim_func
    def kernel(A: T.Tensor((4, 128), "float16"), B: T.Tensor((4,), "float32")):
        with T.Kernel(1, threads=128):
            data = T.alloc_fragment((4, 128), "float16")
            result = T.alloc_fragment((4,), "float32")
            T.copy(A, data)
            T.fill(result, 1.0)
            T.reduce_absmax(data, result, dim=1, clear=False)
            T.copy(result, B)

    return kernel


def atomic_collision():

    @T.prim_func
    def kernel(A: T.Tensor((128,), "float32"), B: T.Tensor((1,), "float32")):
        with T.Kernel(1, threads=128):
            data = T.alloc_fragment((128,), "float32")
            T.copy(A, data)
            for i in T.Parallel(128):
                T.atomic_add(B[0], data[i])

    return kernel


def indexed_loop():
    @T.prim_func
    def kernel(A: T.Tensor((4, 128), "float32"), I: T.Tensor((2,), "int32"), B: T.Tensor((128,), "float32")):
        with T.Kernel(1, threads=128):
            start = I[0]
            count = I[1]
            data = T.alloc_fragment((128,), "float32")
            T.fill(data, 0.0)
            for k in T.serial(count):
                T.copy(A[start + k, 0], data)
            T.copy(data, B)

    return kernel
