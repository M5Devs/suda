#ifndef SUDA_RUNTIME_H
#define SUDA_RUNTIME_H

/*
 * suda/runtime.h — Clean-room libcudart Runtime API declarations.
 *
 * These declarations are clean-room implemented to be source-compatible with
 * the CUDA Runtime API without containing any NVIDIA source code.
 * No cuda_runtime.h is referenced.
 */

#include "suda/abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Initialization / version
 * ========================================================================= */

/* Initialize the runtime (lazy init is default; this forces it).
 * Same signature as sudaInit in suda/driver.h; the runtime shim delegates
 * to the driver entry point. */
SUDA_API suda_result_t sudaInit(unsigned int flags);

/* Return the runtime version as packed int. */
SUDA_API suda_result_t sudaRuntimeGetVersion(int *runtimeVersion);

/* Get the last error string from the runtime. */
SUDA_API const char *sudaGetErrorString(suda_result_t error);
SUDA_API const char *sudaGetErrorName(suda_result_t error);

/* =========================================================================
 * Device management (runtime API)
 * ========================================================================= */

/* Number of devices. */
SUDA_API suda_result_t sudaGetDeviceCount(int *count);

/* Set the current device for the calling thread. */
SUDA_API suda_result_t sudaSetDevice(int device);

/* Get the current device. */
SUDA_API suda_result_t sudaGetDevice(int *device);

/* Get device properties by device handle (delegates to driver). */
SUDA_API suda_result_t sudaDeviceGetProperties(suda_device_prop_t *prop,
                                               suda_device_t device);

/* Choose a device based on a set of arguments (simplified). */
SUDA_API suda_result_t sudaChooseDevice(int *device,
                                        const struct suda_device_prop *prop);

/* =========================================================================
 * Context management (runtime API)
 * ========================================================================= */

/* Synchronize the current device. */
SUDA_API suda_result_t sudaDeviceSynchronize(void);

/* =========================================================================
 * Memory management (runtime API)
 * ========================================================================= */

/* Allocate device memory. devPtr is a pointer to a device pointer. */
SUDA_API suda_result_t sudaMalloc(void **devPtr, size_t size);

/* Free device memory. */
SUDA_API suda_result_t sudaFree(void *devPtr);

/* Host-to-device copy (async w.r.t. host, blocking on device). */
SUDA_API suda_result_t sudaMemcpy(void *dst, const void *src, size_t count,
                                  int kind);

/* Memory copy kinds. */
enum suda_memcpy_kind {
    SUDA_MEMCPY_HOST_TO_HOST = 0,
    SUDA_MEMCPY_HOST_TO_DEVICE = 1,
    SUDA_MEMCPY_DEVICE_TO_HOST = 2,
    SUDA_MEMCPY_DEVICE_TO_DEVICE = 3,
    SUDA_MEMCPY_DEFAULT = 4,
};

/* =========================================================================
 * Stream management (runtime API)
 * ========================================================================= */

/* Create a stream (delegates to driver sudaStreamCreate). */
SUDA_API suda_result_t sudaStreamCreate(suda_stream_t *stream,
                                        unsigned int flags);

/* Destroy a stream. */
SUDA_API suda_result_t sudaStreamDestroy(suda_stream_t stream);

/* Synchronize a stream. */
SUDA_API suda_result_t sudaStreamSynchronize(suda_stream_t stream);

/* =========================================================================
 * Event management (runtime API)
 * ========================================================================= */

/* Create an event. */
SUDA_API suda_result_t sudaEventCreate(suda_event_t *event,
                                       unsigned int flags);

/* Destroy an event. */
SUDA_API suda_result_t sudaEventDestroy(suda_event_t event);

/* Record an event. */
SUDA_API suda_result_t sudaEventRecord(suda_event_t event,
                                       suda_stream_t stream);

/* Synchronize on an event. */
SUDA_API suda_result_t sudaEventSynchronize(suda_event_t event);

/* Elapsed time between events (ms). */
SUDA_API suda_result_t sudaEventElapsedTime(float *ms, suda_event_t start,
                                            suda_event_t end);

/* =========================================================================
 * Module / kernel launch (runtime API)
 * ========================================================================= */

/* Launch a kernel with the <<< >>> execution configuration. */
SUDA_API suda_result_t sudaLaunchKernel(suda_function_t f,
                                        unsigned int grid_dim_x,
                                        unsigned int grid_dim_y,
                                        unsigned int grid_dim_z,
                                        unsigned int block_dim_x,
                                        unsigned int block_dim_y,
                                        unsigned int block_dim_z,
                                        unsigned int shared_mem_bytes,
                                        suda_stream_t stream,
                                        void **kernel_params,
                                        void **extra);

/* Get the last error from the runtime. */
SUDA_API suda_result_t sudaGetLastError(void);

/* Peek at the last error without clearing it. */
SUDA_API suda_result_t sudaPeekAtLastError(void);

/* Synchronize and check for errors. */
SUDA_API suda_result_t sudaDeviceSynchronize(void);

#ifdef __cplusplus
}
#endif

#endif /* SUDA_RUNTIME_H */