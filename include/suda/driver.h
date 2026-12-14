#ifndef SUDA_DRIVER_H
#define SUDA_DRIVER_H

/*
 * suda/driver.h — Clean-room libcuda Driver API declarations.
 *
 * These declarations are clean-room implemented to be ABI-compatible with the
 * CUDA Driver API (libcuda.so) without containing any NVIDIA source code.
 * No cuda.h or cuda_runtime.h is referenced.
 */

#include "suda/abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Initialization / version
 * ========================================================================= */

/* Initialize the driver API. */
SUDA_API suda_result_t sudaInit(unsigned int flags);

/* Return the driver version as a packed int (major<<16 | minor<<8 | patch). */
SUDA_API suda_result_t sudaDriverGetVersion(int *driverVersion);

/* =========================================================================
 * Device enumeration
 * ========================================================================= */

/* Return the number of compute-capable devices. */
SUDA_API suda_result_t sudaDeviceGetCount(int *count);

/* Return a device handle by ordinal. */
SUDA_API suda_result_t sudaDeviceGet(suda_device_t *device, int ordinal);

/* Fill in device properties for the given device. */
SUDA_API suda_result_t sudaDeviceGetProperties(suda_device_prop_t *prop,
                                               suda_device_t device);

/* Get the name of a device as a NUL-terminated string. */
SUDA_API suda_result_t sudaDeviceGetName(char *name, size_t len,
                                         suda_device_t device);

/* Get the UUID of a device as a NUL-terminated string. */
SUDA_API suda_result_t sudaDeviceGetUuid(char *uuid, size_t len,
                                         suda_device_t device);

/* =========================================================================
 * Context management
 * ========================================================================= */

/* Create a context. flags: 0 = default, 1 = scheduling auto, 2 = blocking sync. */
SUDA_API suda_result_t sudaCtxCreate(suda_context_t *ctx, unsigned int flags,
                                     suda_device_t device);

/* Destroy a context. */
SUDA_API suda_result_t sudaCtxDestroy(suda_context_t ctx);

/* Push a context as current on the calling thread. */
SUDA_API suda_result_t sudaCtxPushCurrent(suda_context_t ctx);

/* Pop the current context. */
SUDA_API suda_result_t sudaCtxPopCurrent(suda_context_t *ctx);

/* Get the current context. */
SUDA_API suda_result_t sudaCtxGetCurrent(suda_context_t *ctx);

/* Synchronize the current context (device-wide). */
SUDA_API suda_result_t sudaCtxSynchronize(void);

/* =========================================================================
 * Module / program loading
 * ========================================================================= */

/* Load a module from a Fatbin / PTX image in memory. image_size in bytes. */
SUDA_API suda_result_t sudaModuleLoadData(suda_module_t *module,
                                          const void *image, size_t image_size);

/* Load a module from a file on disk (path is NUL-terminated). */
SUDA_API suda_result_t sudaModuleLoad(suda_module_t *module, const char *fname);

/* Unload a module and free all associated resources. */
SUDA_API suda_result_t sudaModuleUnload(suda_module_t module);

/* Get a global variable handle from a module by name. dptr_out is the device
 * address; bytes_out is the size of the symbol in bytes. */
SUDA_API suda_result_t sudaModuleGetGlobal(void **dptr_out, size_t *bytes_out,
                                           suda_module_t module,
                                           const char *name);

/* Get a kernel function handle from a module by name. */
SUDA_API suda_result_t sudaModuleGetFunction(suda_function_t *fn,
                                             suda_module_t module,
                                             const char *name);

/* Query a function attribute. */
SUDA_API suda_result_t sudaFuncGetAttribute(int *pi,
                                            suda_function_attribute_t attrib,
                                            suda_function_t hfunc);

/* Set cache config for a function (shared memory carveout). */
SUDA_API suda_result_t sudaFuncSetCacheConfig(suda_function_t hfunc,
                                              int cacheConfig);

/* =========================================================================
 * Memory management
 * ========================================================================= */

/* Allocate device memory of size bytes. dptr_out receives device pointer. */
SUDA_API suda_result_t sudaMemAlloc(void **dptr_out, size_t size);

/* Free device memory previously allocated with sudaMemAlloc. */
SUDA_API suda_result_t sudaMemFree(void *dptr);

/* Host-to-device copy (blocking). */
SUDA_API suda_result_t sudaMemcpyHtoD(void *dst_device, const void *src_host,
                                      size_t count);

/* Device-to-host copy (blocking). */
SUDA_API suda_result_t sudaMemcpyDtoH(void *dst_host, const void *src_device,
                                      size_t count);

/* Device-to-device copy (blocking). */
SUDA_API suda_result_t sudaMemcpyDtoD(void *dst_device, const void *src_device,
                                      size_t count);

/* Generic copy: src/dst kind determined by pointer type internally. */
SUDA_API suda_result_t sudaMemcpy(void *dst, const void *src, size_t count,
                                  int kind);

/* Fill count bytes of a device allocation with the low byte of value. */
SUDA_API suda_result_t sudaMemset(void *devPtr, int value, size_t count);

/* =========================================================================
 * Stream management
 * ========================================================================= */

/* Create a stream. flags: 0 = default, 1 = non-blocking. */
SUDA_API suda_result_t sudaStreamCreate(suda_stream_t *stream,
                                        unsigned int flags);

/* Destroy a stream. */
SUDA_API suda_result_t sudaStreamDestroy(suda_stream_t stream);

/* Synchronize a stream (wait for all work queued in it). */
SUDA_API suda_result_t sudaStreamSynchronize(suda_stream_t stream);

/* Query whether all work in a stream has completed. */
SUDA_API suda_result_t sudaStreamQuery(suda_stream_t stream);

/* =========================================================================
 * Event management
 * ========================================================================= */

/* Create an event. flags: 0 = default, 1 = disable timing, 2 = blocking sync. */
SUDA_API suda_result_t sudaEventCreate(suda_event_t *event,
                                       unsigned int flags);

/* Destroy an event. */
SUDA_API suda_result_t sudaEventDestroy(suda_event_t event);

/* Record an event on a stream. */
SUDA_API suda_result_t sudaEventRecord(suda_event_t event,
                                       suda_stream_t stream);

/* Synchronize the host until the event completes. */
SUDA_API suda_result_t sudaEventSynchronize(suda_event_t event);

/* Query whether an event has completed. */
SUDA_API suda_result_t sudaEventQuery(suda_event_t event);

/* Elapsed time between two events in milliseconds (float). */
SUDA_API suda_result_t sudaEventElapsedTime(float *ms,
                                            suda_event_t start,
                                            suda_event_t end);

/* =========================================================================
 * Kernel launch
 * ========================================================================= */

/* Launch a kernel. gridDim/blockDim are 3D dimensions. sharedMemBytes is
 * dynamic shared memory. stream is the target stream (NULL = default). args
 * is an array of pointers to kernel arguments. */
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

/* =========================================================================
 * Module constants / symbols (Fatbin extraction helpers)
 * ========================================================================= */

/* Register a Fatbin image (from .fatbin section) with the module system.
 * Returns a module handle that can be used with sudaModuleGetFunction etc. */
SUDA_API suda_result_t sudaFatbinRegisterFatbin(const void *fatbin_data,
                                                size_t fatbin_size);

/* Register a PTX string with the module system (for JIT compilation). */
SUDA_API suda_result_t sudaFatbinRegisterFatbinEnd(void);

#ifdef __cplusplus
}
#endif

#endif /* SUDA_DRIVER_H */