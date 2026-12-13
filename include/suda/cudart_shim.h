#ifndef SUDA_CUDART_SHIM_H
#define SUDA_CUDART_SHIM_H

/*
 * suda/cudart_shim.h — Clean-room libcudart drop-in ABI (LD_PRELOAD).
 *
 * Exposes the CUDA Runtime / registration entry points that an unmodified
 * nvcc-compiled executable imports from libcudart.so, implemented on top of
 * the SUDA runtime.  No NVIDIA headers are included; all types here are
 * clean-room and only their ABI layout matters.
 *
 * Build with -Xfatbin -compress=false (or -compress-mode=none) so the fatbin
 * embeds plain-text PTX rather than a zstd frame.
 *
 * LGPL-3.0-or-later.
 */

#include "suda/abi.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* CUDA's dim3 is a 12-byte struct of three unsigned ints. */
typedef struct suda_dim3 { unsigned int x, y, z; } suda_dim3;

typedef int  suda_cudaError_t;
typedef void *suda_cudaStream_t;

enum {
    SUDA_CUDA_SUCCESS = 0,
    SUDA_CUDA_ERROR_INVALID_VALUE = 1,
    SUDA_CUDA_ERROR_INVALID_DEVICE_FUNCTION = 98,
};

/* ---- Runtime memory / device API ---- */
SUDA_API int  cudaMalloc(void **devPtr, size_t size);
SUDA_API int  cudaFree(void *devPtr);
SUDA_API int  cudaMemcpy(void *dst, const void *src, size_t count, int kind);
SUDA_API int  cudaMemset(void *devPtr, int value, size_t count);
SUDA_API int  cudaDeviceSynchronize(void);
SUDA_API int  cudaGetDeviceCount(int *count);
SUDA_API int  cudaSetDevice(int device);
SUDA_API int  cudaGetDevice(int *device);
SUDA_API int  cudaGetLastError(void);
SUDA_API int  cudaPeekAtLastError(void);
SUDA_API const char *cudaGetErrorString(int err);
SUDA_API const char *cudaGetErrorName(int err);

/* ---- Streams ---- */
SUDA_API int cudaStreamCreate(void **stream);
SUDA_API int cudaStreamDestroy(void *stream);
SUDA_API int cudaStreamSynchronize(void *stream);

/* ---- Registration (called by nvcc-generated constructors) ---- */
SUDA_API void **__cudaRegisterFatBinary(void *fatCubin);
SUDA_API void   __cudaRegisterFatBinaryEnd(void);
SUDA_API void   __cudaUnregisterFatBinary(void **fatCubinHandle);
SUDA_API void   __cudaRegisterFunction(void **fatCubinHandle,
                                       const char *hostFun, char *deviceFun,
                                       const char *deviceName,
                                       int thread_limit, void *tid, void *bid,
                                       void *bDim, void *gDim, int *wSize);
SUDA_API int    __cudaInitModule(void **fatCubinHandle);

/* ---- Launch (CUDA 12+/13 internal path) ---- */
SUDA_API int __cudaPushCallConfiguration(suda_dim3 gridDim,
                                         suda_dim3 blockDim,
                                         size_t sharedMem, void *stream);
SUDA_API int __cudaPopCallConfiguration(suda_dim3 *gridDim, suda_dim3 *blockDim,
                                        size_t *sharedMem, void **stream);
SUDA_API int __cudaGetKernel(void **kernel, const void *hostFun);
SUDA_API int __cudaLaunchKernel(const void *kernel, suda_dim3 gridDim,
                                suda_dim3 blockDim, void **args,
                                size_t sharedMem, void *stream);

/* ---- Launch (classic cudaLaunchKernel path) ---- */
SUDA_API int cudaLaunchKernel(const void *func, suda_dim3 gridDim,
                              suda_dim3 blockDim, void **args,
                              size_t sharedMem, void *stream);

#ifdef __cplusplus
}
#endif

#endif /* SUDA_CUDART_SHIM_H */
