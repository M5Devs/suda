/*
 * suda_driver.c — Clean-room libcuda Driver API shim implementation.
 *
 * This is a clean-room implementation of the CUDA Driver API surface. It does
 * not contain any NVIDIA source code, headers, or SDK code. It provides the
 * ABI-compatible entry points that applications expect, backed by SUDA's own
 * Vulkan Compute backend.
 *
 * LGPL-3.0-or-later.
 */

#include "suda/driver.h"
#include "suda/internal.h"
#include "vk/vk_backend.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Global driver state ---- */

static int g_driver_initialized = 0;

/* =========================================================================
 * Initialization / version
 * ========================================================================= */

/* Public suda_init — initialize the runtime. */
SUDA_API suda_result_t suda_init(void)
{
    return sudaInit(0);
}

/* Initialize the driver API. */
SUDA_API suda_result_t sudaInit(unsigned int flags)
{
    (void)flags;
    if (g_driver_initialized)
        return SUDA_SUCCESS;

    /* Initialize the Vulkan backend (instance + device enumeration). */
    suda_result_t r = suda_vk_init();
    if (r != SUDA_SUCCESS)
        return r;

    g_driver_initialized = 1;
    return SUDA_SUCCESS;
}

SUDA_API uint32_t suda_version(void)
{
    return (0u << 16) | (1u << 8) | 0u;
}

SUDA_API suda_result_t sudaDriverGetVersion(int *driverVersion)
{
    if (!driverVersion)
        return SUDA_ERROR_INVALID_VALUE;
    if (!g_driver_initialized)
        return SUDA_ERROR_NOT_INITIALIZED;

    /* SUDA version, clean-room. */
    *driverVersion = (0 << 16) | (1 << 8) | 0;
    return SUDA_SUCCESS;
}

/* =========================================================================
 * Device enumeration
 * ========================================================================= */

SUDA_API suda_result_t sudaDeviceGetCount(int *count)
{
    if (!count)
        return SUDA_ERROR_INVALID_VALUE;
    if (!g_driver_initialized)
        return SUDA_ERROR_NOT_INITIALIZED;

    return suda_vk_device_count(count);
}

SUDA_API suda_result_t sudaDeviceGet(suda_device_t *device, int ordinal)
{
    if (!device)
        return SUDA_ERROR_INVALID_VALUE;
    if (!g_driver_initialized)
        return SUDA_ERROR_NOT_INITIALIZED;

    return suda_vk_device_get(device, ordinal);
}

SUDA_API suda_result_t sudaDeviceGetProperties(suda_device_prop_t *prop,
                                               suda_device_t device)
{
    if (!prop)
        return SUDA_ERROR_INVALID_VALUE;
    if (!g_driver_initialized)
        return SUDA_ERROR_NOT_INITIALIZED;

    /* Device handle 0 (NULL) means ordinal 0. */
    if (!device) {
        suda_result_t r = suda_vk_device_get_default(&device);
        if (r != SUDA_SUCCESS)
            return r;
    }

    return suda_vk_device_properties(prop, device);
}

SUDA_API suda_result_t sudaDeviceGetName(char *name, size_t len,
                                         suda_device_t device)
{
    if (!name || !device)
        return SUDA_ERROR_INVALID_VALUE;
    if (!g_driver_initialized)
        return SUDA_ERROR_NOT_INITIALIZED;

    suda_device_prop_t prop;
    suda_result_t r = suda_vk_device_properties(&prop, device);
    if (r != SUDA_SUCCESS)
        return r;

    size_t n = strlen(prop.name);
    if (n >= len)
        n = len - 1;
    memcpy(name, prop.name, n);
    name[n] = '\0';
    return SUDA_SUCCESS;
}

SUDA_API suda_result_t sudaDeviceGetUuid(char *uuid, size_t len,
                                         suda_device_t device)
{
    (void)uuid;
    (void)len;
    (void)device;
    return SUDA_ERROR_NOT_READY;
}

/* =========================================================================
 * Context management
 * ========================================================================= */

SUDA_API suda_result_t sudaCtxCreate(suda_context_t *ctx, unsigned int flags,
                                     suda_device_t device)
{
    (void)flags;
    if (!ctx)
        return SUDA_ERROR_INVALID_VALUE;
    if (!g_driver_initialized)
        return SUDA_ERROR_NOT_INITIALIZED;

    /* Device handle 0 (NULL) means ordinal 0. */
    if (!device) {
        suda_result_t r = suda_vk_device_get_default(&device);
        if (r != SUDA_SUCCESS)
            return r;
    }

    return suda_vk_context_create(ctx, device);
}

SUDA_API suda_result_t sudaCtxDestroy(suda_context_t ctx)
{
    if (!ctx)
        return SUDA_ERROR_INVALID_VALUE;
    if (!g_driver_initialized)
        return SUDA_ERROR_NOT_INITIALIZED;

    return suda_vk_context_destroy(ctx);
}

SUDA_API suda_result_t sudaCtxPushCurrent(suda_context_t ctx)
{
    if (!ctx)
        return SUDA_ERROR_INVALID_VALUE;
    return suda_vk_context_push_current(ctx);
}

SUDA_API suda_result_t sudaCtxPopCurrent(suda_context_t *ctx)
{
    if (!ctx)
        return SUDA_ERROR_INVALID_VALUE;
    return suda_vk_context_pop_current(ctx);
}

SUDA_API suda_result_t sudaCtxGetCurrent(suda_context_t *ctx)
{
    if (!ctx)
        return SUDA_ERROR_INVALID_VALUE;
    return suda_vk_context_get_current(ctx);
}

SUDA_API suda_result_t sudaCtxSynchronize(void)
{
    return suda_vk_context_synchronize();
}

/* =========================================================================
 * Module / program loading
 * ========================================================================= */

SUDA_API suda_result_t sudaModuleLoadData(suda_module_t *module,
                                          const void *image, size_t image_size)
{
    if (!module || !image)
        return SUDA_ERROR_INVALID_VALUE;
    if (!g_driver_initialized)
        return SUDA_ERROR_NOT_INITIALIZED;

    return suda_vk_module_load_data(module, image, image_size);
}

SUDA_API suda_result_t sudaModuleLoad(suda_module_t *module, const char *fname)
{
    if (!module || !fname)
        return SUDA_ERROR_INVALID_VALUE;
    if (!g_driver_initialized)
        return SUDA_ERROR_NOT_INITIALIZED;

    return suda_vk_module_load_file(module, fname);
}

SUDA_API suda_result_t sudaModuleUnload(suda_module_t module)
{
    if (!module)
        return SUDA_ERROR_INVALID_VALUE;
    return suda_vk_module_unload(module);
}

SUDA_API suda_result_t sudaModuleGetGlobal(void **dptr_out, size_t *bytes_out,
                                           suda_module_t module,
                                           const char *name)
{
    (void)dptr_out;
    (void)bytes_out;
    (void)module;
    (void)name;
    return SUDA_ERROR_NOT_READY;
}

SUDA_API suda_result_t sudaModuleGetFunction(suda_function_t *fn,
                                             suda_module_t module,
                                             const char *name)
{
    if (!fn || !module || !name)
        return SUDA_ERROR_INVALID_VALUE;
    return suda_vk_module_get_function(fn, module, name);
}

SUDA_API suda_result_t sudaFuncGetAttribute(int *pi,
                                            suda_function_attribute_t attrib,
                                            suda_function_t hfunc)
{
    if (!pi || !hfunc)
        return SUDA_ERROR_INVALID_VALUE;
    return suda_vk_func_get_attribute(pi, attrib, hfunc);
}

SUDA_API suda_result_t sudaFuncSetCacheConfig(suda_function_t hfunc,
                                              int cacheConfig)
{
    (void)hfunc;
    (void)cacheConfig;
    return SUDA_ERROR_NOT_READY;
}

/* =========================================================================
 * Memory management
 * ========================================================================= */

SUDA_API suda_result_t sudaMemAlloc(void **dptr_out, size_t size)
{
    if (!dptr_out || size == 0)
        return SUDA_ERROR_INVALID_VALUE;
    if (!g_driver_initialized)
        return SUDA_ERROR_NOT_INITIALIZED;

    return suda_vk_mem_alloc(dptr_out, size);
}

SUDA_API suda_result_t sudaMemFree(void *dptr)
{
    if (!dptr)
        return SUDA_ERROR_INVALID_VALUE;
    return suda_vk_mem_free(dptr);
}

SUDA_API suda_result_t sudaMemcpyHtoD(void *dst_device, const void *src_host,
                                      size_t count)
{
    if (!dst_device || !src_host || count == 0)
        return SUDA_ERROR_INVALID_VALUE;
    return suda_vk_memcpy(dst_device, src_host, count, 1); /* H2D */
}

SUDA_API suda_result_t sudaMemcpyDtoH(void *dst_host, const void *src_device,
                                      size_t count)
{
    if (!dst_host || !src_device || count == 0)
        return SUDA_ERROR_INVALID_VALUE;
    return suda_vk_memcpy(dst_host, src_device, count, 2); /* D2H */
}

SUDA_API suda_result_t sudaMemcpyDtoD(void *dst_device, const void *src_device,
                                      size_t count)
{
    if (!dst_device || !src_device || count == 0)
        return SUDA_ERROR_INVALID_VALUE;
    return suda_vk_memcpy(dst_device, src_device, count, 3); /* D2D */
}

SUDA_API suda_result_t sudaMemcpy(void *dst, const void *src, size_t count,
                                  int kind)
{
    (void)kind;
    if (!dst || !src || count == 0)
        return SUDA_ERROR_INVALID_VALUE;
    return suda_vk_memcpy(dst, src, count, kind);
}

SUDA_API suda_result_t sudaMemset(void *devPtr, int value, size_t count)
{
    if (!devPtr || count == 0)
        return SUDA_ERROR_INVALID_VALUE;
    return suda_vk_memset(devPtr, value, count);
}

/* =========================================================================
 * Stream management
 * ========================================================================= */

SUDA_API suda_result_t sudaStreamCreate(suda_stream_t *stream,
                                        unsigned int flags)
{
    (void)flags;
    if (!stream)
        return SUDA_ERROR_INVALID_VALUE;
    if (!g_driver_initialized)
        return SUDA_ERROR_NOT_INITIALIZED;

    return suda_vk_stream_create(stream);
}

SUDA_API suda_result_t sudaStreamDestroy(suda_stream_t stream)
{
    if (!stream)
        return SUDA_ERROR_INVALID_VALUE;
    return suda_vk_stream_destroy(stream);
}

SUDA_API suda_result_t sudaStreamSynchronize(suda_stream_t stream)
{
    if (!stream)
        return SUDA_ERROR_INVALID_VALUE;
    return suda_vk_stream_synchronize(stream);
}

SUDA_API suda_result_t sudaStreamQuery(suda_stream_t stream)
{
    if (!stream)
        return SUDA_ERROR_INVALID_VALUE;
    return suda_vk_stream_query(stream);
}

/* =========================================================================
 * Event management
 * ========================================================================= */

SUDA_API suda_result_t sudaEventCreate(suda_event_t *event,
                                       unsigned int flags)
{
    (void)flags;
    if (!event)
        return SUDA_ERROR_INVALID_VALUE;
    return suda_vk_event_create(event);
}

SUDA_API suda_result_t sudaEventDestroy(suda_event_t event)
{
    if (!event)
        return SUDA_ERROR_INVALID_VALUE;
    return suda_vk_event_destroy(event);
}

SUDA_API suda_result_t sudaEventRecord(suda_event_t event,
                                       suda_stream_t stream)
{
    if (!event)
        return SUDA_ERROR_INVALID_VALUE;
    return suda_vk_event_record(event, stream);
}

SUDA_API suda_result_t sudaEventSynchronize(suda_event_t event)
{
    if (!event)
        return SUDA_ERROR_INVALID_VALUE;
    return suda_vk_event_synchronize(event);
}

SUDA_API suda_result_t sudaEventQuery(suda_event_t event)
{
    if (!event)
        return SUDA_ERROR_INVALID_VALUE;
    return suda_vk_event_query(event);
}

SUDA_API suda_result_t sudaEventElapsedTime(float *ms,
                                            suda_event_t start,
                                            suda_event_t end)
{
    if (!ms || !start || !end)
        return SUDA_ERROR_INVALID_VALUE;
    return suda_vk_event_elapsed_time(ms, start, end);
}

/* =========================================================================
 * Kernel launch
 * ========================================================================= */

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
                                        void **extra)
{
    (void)extra;
    if (!f)
        return SUDA_ERROR_INVALID_VALUE;
    if (!g_driver_initialized)
        return SUDA_ERROR_NOT_INITIALIZED;

    return suda_vk_launch_kernel(f,
                                 grid_dim_x, grid_dim_y, grid_dim_z,
                                 block_dim_x, block_dim_y, block_dim_z,
                                 shared_mem_bytes, stream,
                                 kernel_params);
}

/* =========================================================================
 * Fatbin registration stubs
 * ========================================================================= */

SUDA_API suda_result_t sudaFatbinRegisterFatbin(const void *fatbin_data,
                                                size_t fatbin_size)
{
    (void)fatbin_data;
    (void)fatbin_size;
    return SUDA_ERROR_NOT_READY;
}

SUDA_API suda_result_t sudaFatbinRegisterFatbinEnd(void)
{
    return SUDA_ERROR_NOT_READY;
}

/* Runtime API pass-through: sudaGetDeviceCount delegates to the driver. */
SUDA_API suda_result_t sudaGetDeviceCount(int *count)
{
    return sudaDeviceGetCount(count);
}

/* Shut down the driver / Vulkan backend. */
SUDA_API void suda_shutdown(void)
{
    if (g_driver_initialized) {
        suda_vk_shutdown();
        g_driver_initialized = 0;
    }
}