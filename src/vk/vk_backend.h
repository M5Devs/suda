#ifndef SUDA_VK_BACKEND_H
#define SUDA_VK_BACKEND_H

/*
 * suda/vk/vk_backend.h — Internal Vulkan Compute backend header.
 *
 * Declares the Vulkan backend functions used by the ABI shim layer, plus the
 * dlopen-based libvulkan.so.1 loader. No Vulkan headers are included here;
 * all Vulkan function pointers are resolved dynamically at runtime.
 */

#include "suda/internal.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Dynamic libvulkan.so.1 loader (dlopen, zero hard build-time dependency)
 * ========================================================================= */

/* Load libvulkan.so.1 and resolve all needed function pointers.
 * Returns SUDA_SUCCESS on success. */
suda_result_t suda_vk_load_libvulkan(void);

/* Unload libvulkan.so.1. */
void suda_vk_unload_libvulkan(void);

/* Returns 1 if libvulkan is currently loaded, 0 otherwise. */
int suda_vk_libvulkan_loaded(void);

/* =========================================================================
 * Backend lifecycle
 * ========================================================================= */

/* Initialize the Vulkan backend (instance + enumerate physical devices). */
suda_result_t suda_vk_init(void);

/* Shut down the Vulkan backend. */
void suda_vk_shutdown(void);

/* =========================================================================
 * Device enumeration
 * ========================================================================= */

/* Return the number of compute-capable Vulkan devices. */
suda_result_t suda_vk_device_count(int *count);

/* Fill device handle by ordinal. */
suda_result_t suda_vk_device_get(suda_device_t *device, int ordinal);

/* Return the default device handle (ordinal 0). */
suda_result_t suda_vk_device_get_default(suda_device_t *device);

/* Fill device properties. */
suda_result_t suda_vk_device_properties(suda_device_prop_t *prop,
                                        suda_device_t device);

/* =========================================================================
 * Context management
 * ========================================================================= */

/* Create a compute context on a device. */
suda_result_t suda_vk_context_create(suda_context_t *ctx, suda_device_t device);

/* Destroy a context. */
suda_result_t suda_vk_context_destroy(suda_context_t ctx);

/* Push/pop/get current context on the calling thread. */
suda_result_t suda_vk_context_push_current(suda_context_t ctx);
suda_result_t suda_vk_context_pop_current(suda_context_t *ctx);
suda_result_t suda_vk_context_get_current(suda_context_t *ctx);

/* Synchronize the current context. */
suda_result_t suda_vk_context_synchronize(void);

/* =========================================================================
 * Module / kernel loading
 * ========================================================================= */

/* Load a module from an in-memory image (Fatbin/PTX). */
suda_result_t suda_vk_module_load_data(suda_module_t *module,
                                       const void *image, size_t image_size);

/* Load a module from a file on disk. */
suda_result_t suda_vk_module_load_file(suda_module_t *module,
                                       const char *fname);

/* Unload a module. */
suda_result_t suda_vk_module_unload(suda_module_t module);

/* Get a kernel function handle from a module by name. */
suda_result_t suda_vk_module_get_function(suda_function_t *fn,
                                          suda_module_t module,
                                          const char *name);

/* Query a function attribute. */
suda_result_t suda_vk_func_get_attribute(int *pi,
                                         suda_function_attribute_t attrib,
                                         suda_function_t hfunc);

/* =========================================================================
 * Memory management
 * ========================================================================= */

/* Allocate device memory. */
suda_result_t suda_vk_mem_alloc(void **dptr_out, size_t size);

/* Free device memory. */
suda_result_t suda_vk_mem_free(void *dptr);

/* Generic memory copy (kind: 1=H2D, 2=D2H, 3=D2D). */
suda_result_t suda_vk_memcpy(void *dst, const void *src, size_t count,
                             int kind);

/* Fill count bytes of a device allocation with the low byte of value. */
suda_result_t suda_vk_memset(void *dptr, int value, size_t count);

/* =========================================================================
 * Stream management
 * ========================================================================= */

suda_result_t suda_vk_stream_create(suda_stream_t *stream);
suda_result_t suda_vk_stream_destroy(suda_stream_t stream);
suda_result_t suda_vk_stream_synchronize(suda_stream_t stream);
suda_result_t suda_vk_stream_query(suda_stream_t stream);

/* =========================================================================
 * Event management
 * ========================================================================= */

suda_result_t suda_vk_event_create(suda_event_t *event);
suda_result_t suda_vk_event_destroy(suda_event_t event);
suda_result_t suda_vk_event_record(suda_event_t event, suda_stream_t stream);
suda_result_t suda_vk_event_synchronize(suda_event_t event);
suda_result_t suda_vk_event_query(suda_event_t event);
suda_result_t suda_vk_event_elapsed_time(float *ms,
                                         suda_event_t start,
                                         suda_event_t end);

/* =========================================================================
 * Kernel launch
 * ========================================================================= */

suda_result_t suda_vk_launch_kernel(suda_function_t f,
                                    unsigned int grid_dim_x,
                                    unsigned int grid_dim_y,
                                    unsigned int grid_dim_z,
                                    unsigned int block_dim_x,
                                    unsigned int block_dim_y,
                                    unsigned int block_dim_z,
                                    unsigned int shared_mem_bytes,
                                    suda_stream_t stream,
                                    void **kernel_params);

#ifdef __cplusplus
}
#endif

#endif /* SUDA_VK_BACKEND_H */