#ifndef SUDA_ABI_H
#define SUDA_ABI_H

/*
 * suda/abi.h — Core clean-room ABI types and result codes.
 *
 * All types here are clean-room implemented from public CUDA ABI specifications
 * and observed behavior. No NVIDIA proprietary headers are referenced.
 */

#include <stddef.h>
#include <stdint.h>

/*
 * SUDA_API — visibility macro for exported symbols.
 * On ELF/Unix we use default visibility; Windows dllexport/dllimport can be
 * added later if needed.
 */
#if defined(_WIN32)
#  ifdef SUDA_BUILDING_DLL
#    define SUDA_API __declspec(dllexport)
#  else
#    define SUDA_API __declspec(dllimport)
#  endif
#else
#  define SUDA_API __attribute__((visibility("default")))
#endif

/*
 * suda_result_t — Clean-room result / error code space.
 *
 * Modeled on the CUDA result code semantics but independently numbered and
 * implemented. Values 0..99 are reserved for generic SUDA errors; 100..199 for
 * driver-API errors; 200..299 for runtime-API errors; 300..399 for Vulkan
 * backend errors; 400..499 for ptx2spv errors; 500..599 for fatbin errors.
 */
typedef enum suda_result {
    SUDA_SUCCESS = 0,

    /* Generic errors */
    SUDA_ERROR_INVALID_VALUE = 1,
    SUDA_ERROR_OUT_OF_MEMORY = 2,
    SUDA_ERROR_NOT_INITIALIZED = 3,
    SUDA_ERROR_DEINITIALIZED = 4,
    SUDA_ERROR_PROFILER_DISABLED = 5,
    SUDA_ERROR_PROFILER_NOT_INITIALIZED = 6,
    SUDA_ERROR_PROFILER_ALREADY_STARTED = 7,
    SUDA_ERROR_PROFILER_ALREADY_STOPPED = 8,
    SUDA_ERROR_NO_DEVICE = 100,
    SUDA_ERROR_INVALID_DEVICE = 101,
    SUDA_ERROR_INVALID_IMAGE = 200,
    SUDA_ERROR_INVALID_CONTEXT = 201,
    SUDA_ERROR_CONTEXT_ALREADY_CURRENT = 202,
    SUDA_ERROR_MAP_FAILED = 205,
    SUDA_ERROR_UNMAP_FAILED = 206,
    SUDA_ERROR_ARRAY_IS_MAPPED = 207,
    SUDA_ERROR_ALREADY_MAPPED = 208,
    SUDA_ERROR_NO_BINARY_FOR_GPU = 209,
    SUDA_ERROR_ALREADY_ACQUIRED = 210,
    SUDA_ERROR_NOT_MAPPED = 211,
    SUDA_ERROR_NOT_MAPPED_AS_ARRAY = 212,
    SUDA_ERROR_NOT_MAPPED_AS_POINTER = 213,
    SUDA_ERROR_ECC_UNCORRECTABLE = 214,
    SUDA_ERROR_UNSUPPORTED_LIMIT = 215,
    SUDA_ERROR_CONTEXT_ALREADY_IN_USE = 216,
    SUDA_ERROR_PEER_ACCESS_UNSUPPORTED = 217,
    SUDA_ERROR_INVALID_PTX = 218,
    SUDA_ERROR_INVALID_GRAPHICS_CONTEXT = 219,
    SUDA_ERROR_INVALID_SOURCE = 300,
    SUDA_ERROR_INITIALIZATION_FAILED = 310,
    SUDA_ERROR_FILE_NOT_FOUND = 301,
    SUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND = 302,
    SUDA_ERROR_SHARED_OBJECT_INIT_FAILED = 303,
    SUDA_ERROR_OPERATING_SYSTEM = 304,
    SUDA_ERROR_INVALID_HANDLE = 306,
    SUDA_ERROR_NOT_FOUND = 500,
    SUDA_ERROR_NOT_READY = 600,
    SUDA_ERROR_ILLEGAL_ADDRESS = 700,
    SUDA_ERROR_LAUNCH_OUT_OF_RESOURCES = 701,
    SUDA_ERROR_LAUNCH_TIMEOUT = 702,
    SUDA_ERROR_LAUNCH_INCOMPATIBLE_TEXTURING = 703,
    SUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED = 704,
    SUDA_ERROR_PEER_ACCESS_NOT_ENABLED = 705,
    SUDA_ERROR_PRIMARY_CONTEXT_ACTIVE = 708,
    SUDA_ERROR_CONTEXT_IS_DESTROYED = 709,
    SUDA_ERROR_ASSERT = 710,
    SUDA_ERROR_TOO_MANY_PEERS = 711,
    SUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED = 712,
    SUDA_ERROR_HOST_MEMORY_NOT_REGISTERED = 713,
    SUDA_ERROR_UNKNOWN = 999,
} suda_result_t;

/*
 * Opaque handles — clean-room equivalents of CUDA opaque types.
 * We deliberately avoid matching NVIDIA struct layouts; we only need the
 * handle *identity* to be stable within our own implementation.
 */
typedef struct suda_st_device  *suda_device_t;
typedef struct suda_st_context  *suda_context_t;
typedef struct suda_st_module   *suda_module_t;
typedef struct suda_st_function *suda_function_t;
typedef struct suda_st_stream   *suda_stream_t;
typedef struct suda_st_event    *suda_event_t;
typedef struct suda_st_mem      *suda_mem_t;       /* device allocation */
typedef struct suda_st_array    *suda_array_t;     /* CUDA array */
typedef struct suda_st_graphics_resource *suda_graphics_resource_t;

/*
 * suda_device_prop_t — clean-room device properties.
 * Filled by sudaDeviceGetProperties. Independent of NVIDIA layouts.
 */
typedef struct suda_device_prop {
    char  name[256];
    char  uuid[64];
    size_t total_global_mem;          /* bytes of VRAM */
    size_t shared_mem_per_block;      /* bytes */
    int   major;                      /* compute capability major */
    int   minor;                      /* compute capability minor */
    int   multi_processor_count;
    int   max_threads_per_block;
    int   max_grid_dim_x;
    int   max_grid_dim_y;
    int   max_grid_dim_z;
    int   warp_size;
    int   clock_rate_khz;
    int   l2_cache_size;
    int   memory_bus_width_bits;
    int   memory_clock_rate_khz;
    int   compute_mode;               /* 0=default, 1=exclusive, etc. */
    int   concurrent_kernels;         /* bool */
    int   integrated;                 /* bool: iGPU */
    int   can_map_host_memory;        /* bool */
} suda_device_prop_t;

/*
 * suda_mem_alloc_info — description of a device allocation.
 */
typedef struct suda_mem_alloc_info {
    size_t size;          /* requested size in bytes */
    size_t align;         /* requested alignment */
    void  *d_ptr;         /* opaque device pointer (filled by alloc) */
    size_t pitch;         /* for 2D allocations */
} suda_mem_alloc_info_t;

/* Function attribute query (clean-room equivalent of cuFuncGetAttribute). */
typedef enum suda_function_attribute {
    SUDA_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 0,
    SUDA_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1,
    SUDA_FUNC_ATTRIBUTE_CONST_SIZE_BYTES = 2,
    SUDA_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 3,
    SUDA_FUNC_ATTRIBUTE_NUM_REGS = 4,
    SUDA_FUNC_ATTRIBUTE_PTX_VERSION = 5,
    SUDA_FUNC_ATTRIBUTE_BINARY_VERSION = 6,
    SUDA_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 7,
    SUDA_FUNC_ATTRIBUTE_PREFERRED_SHMEM_CARVEOUT = 8,
} suda_function_attribute_t;

#endif /* SUDA_ABI_H */