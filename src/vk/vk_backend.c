/*
 * vk_backend.c — Vulkan Compute backend implementation.
 *
 * Device enumeration, context management, memory, streams, events, the real
 * compute-pipeline kernel launch, and the bounded in-memory shader cache. All
 * Vulkan calls go through the dynamically loaded function table (dlopen
 * libvulkan.so.1); there is no hard build-time dependency on Vulkan.
 *
 * LGPL-3.0-or-later.
 */

#include "vk_backend.h"
#include "vk_loader.h"
#include "suda/ptx2spv.h"

#include <stdio.h>
#include <time.h>
#include <stdlib.h>
#include <string.h>

/* Implemented in vk_loader.c. */
suda_result_t suda_vk_load_libvulkan_impl(void);

/* ---- Backend global state ---- */

static int g_vk_initialized = 0;
static VkInstance g_vk_instance = VK_NULL_HANDLE;
static VkPhysicalDevice g_vk_physical_device = VK_NULL_HANDLE;
static VkDevice g_vk_device = VK_NULL_HANDLE;
static VkQueue g_vk_queue = VK_NULL_HANDLE;
static uint32_t g_vk_queue_family_index = 0;
static VkPhysicalDeviceMemoryProperties g_vk_mem_props;
static VkCommandPool g_vk_cmd_pool = VK_NULL_HANDLE;

/* Per-thread current context. */
static __thread suda_context_t g_current_context = NULL;

/* ---- Device table (clean-room) ---- */

typedef struct suda_device_obj {
    int                 ordinal;
    VkPhysicalDevice    physical_device;
    VkDevice            device;
    VkQueue             queue;
    uint32_t            queue_family_index;
    suda_device_prop_t  prop;
} suda_device_obj_t;

static suda_device_obj_t g_devices[16];
static int g_device_count = 0;

/* ---- Shader cache (bounded, in-memory ring buffer) ---- */

static suda_shader_cache_t g_shader_cache;

struct suda_module_obj;
struct suda_function_obj;
static struct suda_module_obj   *g_module_list;
static struct suda_function_obj *g_function_list;

#define SUDA_MEM_MAGIC 0x53554441u  /* 'SUDA' */

/* =========================================================================
 * Diagnostics (Step 0): gated by SUDA_DEBUG, zero overhead when disabled
 * ========================================================================= */

static int suda_debug_flag = -1;

static int suda_debug(void)
{
    if (suda_debug_flag < 0)
        suda_debug_flag = getenv("SUDA_DEBUG") ? 1 : 0;
    return suda_debug_flag;
}

#define SUDA_DBG(...) do { if (suda_debug()) { \
    fprintf(stderr, "[suda] " __VA_ARGS__); fflush(stderr); } } while (0)

/* Dump a failing SPIR-V binary to /tmp/suda_fail.spv and (best effort)
 * disassemble it so the offending instructions are visible. */
static void suda_dump_spirv(const uint32_t *words, size_t count,
                            const char *reason)
{
    if (!words || count == 0)
        return;
    const char *path = "/tmp/suda_fail.spv";
    FILE *f = fopen(path, "wb");
    if (f) {
        fwrite(words, sizeof(uint32_t), count, f);
        fclose(f);
    }
    fprintf(stderr, "[suda] dumped failing SPIR-V (%zu words) -> %s (%s)\n",
            count, path, reason);
    fflush(stderr);
    char cmd[256];
    snprintf(cmd, sizeof(cmd),
             "command -v spirv-dis >/dev/null 2>&1 && "
             "spirv-dis %s 2>&1 | head -n 200 1>&2", path);
    int rc = system(cmd);
    (void)rc;
}

/* =========================================================================
 * Init / shutdown
 * ========================================================================= */

suda_result_t suda_vk_init(void)
{
    if (g_vk_initialized)
        return SUDA_SUCCESS;

    suda_result_t r = suda_vk_load_libvulkan();
    if (r != SUDA_SUCCESS)
        return r;

    r = suda_vk_create_instance_and_device_ex(&g_vk_instance,
                                              &g_vk_physical_device,
                                              &g_vk_device);
    if (r != SUDA_SUCCESS)
        return r;

    g_vk_queue_family_index = g_vk_compute_queue_family;
    g_vk.vkGetDeviceQueue(g_vk_device, g_vk_queue_family_index, 0, &g_vk_queue);
    g_vk.vkGetPhysicalDeviceMemoryProperties(g_vk_physical_device, &g_vk_mem_props);

    /* Global command pool for one-shot transfers and launches. */
    VkCommandPoolCreateInfo cp = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = g_vk_queue_family_index,
        .flags = 0,
    };
    if (g_vk.vkCreateCommandPool(g_vk_device, &cp, NULL, &g_vk_cmd_pool) != VK_SUCCESS) {
        g_vk.vkDestroyDevice(g_vk_device, NULL);
        g_vk.vkDestroyInstance(g_vk_instance, NULL);
        return SUDA_ERROR_INITIALIZATION_FAILED;
    }

    g_devices[0].ordinal = 0;
    g_devices[0].physical_device = g_vk_physical_device;
    g_devices[0].device = g_vk_device;
    g_devices[0].queue = g_vk_queue;
    g_devices[0].queue_family_index = g_vk_queue_family_index;

    VkPhysicalDeviceProperties vk_props;
    g_vk.vkGetPhysicalDeviceProperties(g_vk_physical_device, &vk_props);
    suda_device_prop_t *prop = &g_devices[0].prop;
    memset(prop, 0, sizeof(*prop));
    snprintf(prop->name, sizeof(prop->name), "%s", vk_props.deviceName);
    snprintf(prop->uuid, sizeof(prop->uuid), "vk-%08x-%08x",
             vk_props.vendorID, vk_props.deviceID);
    for (uint32_t i = 0; i < g_vk_mem_props.memoryHeapCount; i++)
        if (g_vk_mem_props.memoryHeaps[i].flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
            prop->total_global_mem += g_vk_mem_props.memoryHeaps[i].size;
    prop->shared_mem_per_block = vk_props.limits.maxComputeSharedMemorySize
                                     ? vk_props.limits.maxComputeSharedMemorySize
                                     : 48 * 1024;
    prop->major = 1;
    prop->minor = 0;
    prop->multi_processor_count = 1;
    prop->max_threads_per_block = (int)(vk_props.limits.maxComputeWorkGroupInvocations
                                        ? vk_props.limits.maxComputeWorkGroupInvocations
                                        : 1024);
    prop->max_grid_dim_x = 65535;
    prop->max_grid_dim_y = 65535;
    prop->max_grid_dim_z = 65535;
    prop->warp_size = 32;
    prop->clock_rate_khz = 1500000;
    prop->concurrent_kernels = 1;
    prop->integrated = (vk_props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
                        vk_props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU);
    prop->can_map_host_memory = 1;

    g_device_count = 1;

    suda_shader_cache_init(&g_shader_cache);

    g_vk_initialized = 1;
    return SUDA_SUCCESS;
}

static void vk_release_all_objects(void);

void suda_vk_shutdown(void)
{
    if (!g_vk_initialized)
        return;

    if (g_vk_device != VK_NULL_HANDLE)
        g_vk.vkDeviceWaitIdle(g_vk_device);

    suda_shader_cache_destroy(&g_shader_cache);
    vk_release_all_objects();

    if (g_vk_cmd_pool != VK_NULL_HANDLE)
        g_vk.vkDestroyCommandPool(g_vk_device, g_vk_cmd_pool, NULL);
    g_vk_cmd_pool = VK_NULL_HANDLE;

    if (g_vk_device != VK_NULL_HANDLE)
        g_vk.vkDestroyDevice(g_vk_device, NULL);
    if (g_vk_instance != VK_NULL_HANDLE)
        g_vk.vkDestroyInstance(g_vk_instance, NULL);

    g_vk_device = VK_NULL_HANDLE;
    g_vk_instance = VK_NULL_HANDLE;

    suda_vk_unload_libvulkan();

    g_vk_initialized = 0;
    g_device_count = 0;
}

/* =========================================================================
 * Device enumeration
 * ========================================================================= */

suda_result_t suda_vk_device_count(int *count)
{
    if (!count)
        return SUDA_ERROR_INVALID_VALUE;
    if (!g_vk_initialized)
        return SUDA_ERROR_NOT_INITIALIZED;
    *count = g_device_count;
    return SUDA_SUCCESS;
}

suda_result_t suda_vk_device_get(suda_device_t *device, int ordinal)
{
    if (!device)
        return SUDA_ERROR_INVALID_VALUE;
    if (!g_vk_initialized)
        return SUDA_ERROR_NOT_INITIALIZED;
    if (ordinal < 0 || ordinal >= g_device_count)
        return SUDA_ERROR_INVALID_DEVICE;
    *device = (suda_device_t)&g_devices[ordinal];
    return SUDA_SUCCESS;
}

suda_result_t suda_vk_device_get_default(suda_device_t *device)
{
    return suda_vk_device_get(device, 0);
}

suda_result_t suda_vk_device_properties(suda_device_prop_t *prop, suda_device_t device)
{
    if (!prop || !device)
        return SUDA_ERROR_INVALID_VALUE;
    if (!g_vk_initialized)
        return SUDA_ERROR_NOT_INITIALIZED;
    suda_device_obj_t *obj = (suda_device_obj_t *)device;
    *prop = obj->prop;
    return SUDA_SUCCESS;
}

/* =========================================================================
 * Context management
 * ========================================================================= */

typedef struct suda_context_obj {
    suda_device_t device;
    VkDevice      vk_device;
    VkQueue       queue;
    VkCommandPool command_pool;
} suda_context_obj_t;

suda_result_t suda_vk_context_create(suda_context_t *ctx, suda_device_t device)
{
    if (!ctx || !device)
        return SUDA_ERROR_INVALID_VALUE;
    if (!g_vk_initialized)
        return SUDA_ERROR_NOT_INITIALIZED;

    suda_device_obj_t *obj = (suda_device_obj_t *)device;
    suda_context_obj_t *cobj = calloc(1, sizeof(*cobj));
    if (!cobj)
        return SUDA_ERROR_OUT_OF_MEMORY;

    cobj->device = device;
    cobj->vk_device = obj->device;
    cobj->queue = obj->queue;

    VkCommandPoolCreateInfo cp = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = obj->queue_family_index,
        .flags = 0,
    };
    if (g_vk.vkCreateCommandPool(cobj->vk_device, &cp, NULL, &cobj->command_pool)
        != VK_SUCCESS) {
        free(cobj);
        return SUDA_ERROR_INITIALIZATION_FAILED;
    }

    *ctx = (suda_context_t)cobj;
    return SUDA_SUCCESS;
}

suda_result_t suda_vk_context_destroy(suda_context_t ctx)
{
    if (!ctx)
        return SUDA_ERROR_INVALID_VALUE;
    suda_context_obj_t *cobj = (suda_context_obj_t *)ctx;
    if (cobj->command_pool != VK_NULL_HANDLE)
        g_vk.vkDestroyCommandPool(cobj->vk_device, cobj->command_pool, NULL);
    free(cobj);
    return SUDA_SUCCESS;
}

suda_result_t suda_vk_context_push_current(suda_context_t ctx)
{
    if (!ctx)
        return SUDA_ERROR_INVALID_VALUE;
    g_current_context = ctx;
    return SUDA_SUCCESS;
}

suda_result_t suda_vk_context_pop_current(suda_context_t *ctx)
{
    if (!ctx)
        return SUDA_ERROR_INVALID_VALUE;
    *ctx = g_current_context;
    g_current_context = NULL;
    return SUDA_SUCCESS;
}

suda_result_t suda_vk_context_get_current(suda_context_t *ctx)
{
    if (!ctx)
        return SUDA_ERROR_INVALID_VALUE;
    *ctx = g_current_context;
    return g_current_context ? SUDA_SUCCESS : SUDA_ERROR_INVALID_CONTEXT;
}

suda_result_t suda_vk_context_synchronize(void)
{
    if (!g_vk_initialized)
        return SUDA_ERROR_NOT_INITIALIZED;
    return g_vk.vkDeviceWaitIdle(g_vk_device) == VK_SUCCESS
               ? SUDA_SUCCESS : SUDA_ERROR_UNKNOWN;
}

/* =========================================================================
 * Command-buffer helpers (one-shot synchronous submission)
 * ========================================================================= */

static VkCommandBuffer vk_oneshot_begin(void)
{
    VkCommandBufferAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = g_vk_cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cb = VK_NULL_HANDLE;
    if (g_vk.vkAllocateCommandBuffers(g_vk_device, &ai, &cb) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (g_vk.vkBeginCommandBuffer(cb, &bi) != VK_SUCCESS) {
        g_vk.vkFreeCommandBuffers(g_vk_device, g_vk_cmd_pool, 1, &cb);
        return VK_NULL_HANDLE;
    }
    return cb;
}

static suda_result_t vk_oneshot_end_submit(VkCommandBuffer cb)
{
    if (g_vk.vkEndCommandBuffer(cb) != VK_SUCCESS) {
        g_vk.vkFreeCommandBuffers(g_vk_device, g_vk_cmd_pool, 1, &cb);
        return SUDA_ERROR_UNKNOWN;
    }
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cb,
    };
    suda_result_t r = SUDA_SUCCESS;
    if (g_vk.vkQueueSubmit(g_vk_queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS)
        r = SUDA_ERROR_UNKNOWN;
    if (g_vk.vkQueueWaitIdle(g_vk_queue) != VK_SUCCESS)
        r = SUDA_ERROR_UNKNOWN;
    g_vk.vkFreeCommandBuffers(g_vk_device, g_vk_cmd_pool, 1, &cb);
    return r;
}

/* =========================================================================
 * Buffer / memory helpers
 * ========================================================================= */

static int vk_find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags required,
                               VkMemoryPropertyFlags preferred, uint32_t *out)
{
    int best = -1;
    for (uint32_t i = 0; i < g_vk_mem_props.memoryTypeCount; i++) {
        if (!(type_bits & (1u << i)))
            continue;
        VkMemoryPropertyFlags f = g_vk_mem_props.memoryTypes[i].propertyFlags;
        if ((f & required) != required)
            continue;
        if (preferred && (f & preferred) == preferred) {
            *out = i;
            return 1;
        }
        if (best < 0)
            best = (int)i;
    }
    if (best >= 0) {
        *out = (uint32_t)best;
        return 1;
    }
    return 0;
}

/* Create a buffer + bound memory. On success fills *buf, *mem and reports the
 * chosen memory's host-visibility/coherence. */
static suda_result_t vk_create_buffer(VkDeviceSize size, VkBufferUsageFlags usage,
                                      VkMemoryPropertyFlags required,
                                      VkMemoryPropertyFlags preferred,
                                      VkBuffer *buf, VkDeviceMemory *mem,
                                      int *host_visible, int *host_coherent)
{
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    if (g_vk.vkCreateBuffer(g_vk_device, &bci, NULL, buf) != VK_SUCCESS)
        return SUDA_ERROR_OUT_OF_MEMORY;

    VkMemoryRequirements req;
    g_vk.vkGetBufferMemoryRequirements(g_vk_device, *buf, &req);

    uint32_t type;
    if (!vk_find_memory_type(req.memoryTypeBits, required, preferred, &type)) {
        g_vk.vkDestroyBuffer(g_vk_device, *buf, NULL);
        *buf = VK_NULL_HANDLE;
        return SUDA_ERROR_OUT_OF_MEMORY;
    }

    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = type,
    };
    if (g_vk.vkAllocateMemory(g_vk_device, &mai, NULL, mem) != VK_SUCCESS) {
        g_vk.vkDestroyBuffer(g_vk_device, *buf, NULL);
        *buf = VK_NULL_HANDLE;
        return SUDA_ERROR_OUT_OF_MEMORY;
    }
    if (g_vk.vkBindBufferMemory(g_vk_device, *buf, *mem, 0) != VK_SUCCESS) {
        g_vk.vkFreeMemory(g_vk_device, *mem, NULL);
        g_vk.vkDestroyBuffer(g_vk_device, *buf, NULL);
        *buf = VK_NULL_HANDLE;
        *mem = VK_NULL_HANDLE;
        return SUDA_ERROR_UNKNOWN;
    }

    VkMemoryPropertyFlags f = g_vk_mem_props.memoryTypes[type].propertyFlags;
    if (host_visible)
        *host_visible = (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
    if (host_coherent)
        *host_coherent = (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    return SUDA_SUCCESS;
}

/* =========================================================================
 * Memory management
 * ========================================================================= */

typedef struct suda_mem_obj {
    uint32_t       magic;
    VkBuffer       vk_buffer;
    VkDeviceMemory vk_memory;
    VkDevice       vk_device;
    size_t         size;
    int            host_visible;
    int            host_coherent;
} suda_mem_obj_t;

suda_result_t suda_vk_mem_alloc(void **dptr_out, size_t size)
{
    if (!dptr_out || size == 0)
        return SUDA_ERROR_INVALID_VALUE;
    if (!g_vk_initialized)
        return SUDA_ERROR_NOT_INITIALIZED;

    suda_mem_obj_t *mobj = calloc(1, sizeof(*mobj));
    if (!mobj)
        return SUDA_ERROR_OUT_OF_MEMORY;
    mobj->magic = SUDA_MEM_MAGIC;
    mobj->vk_device = g_vk_device;
    mobj->size = size;

    suda_result_t r = vk_create_buffer(
        size,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        0, /* no required flags */
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        &mobj->vk_buffer, &mobj->vk_memory,
        &mobj->host_visible, &mobj->host_coherent);
    if (r != SUDA_SUCCESS) {
        free(mobj);
        return r;
    }

    *dptr_out = mobj;
    return SUDA_SUCCESS;
}

suda_result_t suda_vk_mem_free(void *dptr)
{
    if (!dptr)
        return SUDA_ERROR_INVALID_VALUE;
    suda_mem_obj_t *mobj = (suda_mem_obj_t *)dptr;
    if (mobj->magic != SUDA_MEM_MAGIC)
        return SUDA_ERROR_INVALID_VALUE;
    if (mobj->vk_memory != VK_NULL_HANDLE)
        g_vk.vkFreeMemory(mobj->vk_device, mobj->vk_memory, NULL);
    if (mobj->vk_buffer != VK_NULL_HANDLE)
        g_vk.vkDestroyBuffer(mobj->vk_device, mobj->vk_buffer, NULL);
    mobj->magic = 0;
    free(mobj);
    return SUDA_SUCCESS;
}

/* Copy host -> device buffer. Uses direct mapping when host-visible, else a
 * staging buffer + device copy. */
static suda_result_t vk_copy_host_to_device(suda_mem_obj_t *mobj, const void *src,
                                            size_t count)
{
    SUDA_DBG("memcpy H2D: %zu bytes\n", count);
    if (count > mobj->size)
        return SUDA_ERROR_INVALID_VALUE;

    if (mobj->host_visible) {
        void *mapped = NULL;
        if (g_vk.vkMapMemory(g_vk_device, mobj->vk_memory, 0, count, 0, &mapped)
            != VK_SUCCESS)
            return SUDA_ERROR_MAP_FAILED;
        memcpy(mapped, src, count);
        if (!mobj->host_coherent) {
            VkMappedMemoryRange mr = {
                .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
                .memory = mobj->vk_memory,
                .offset = 0,
                .size = count,
            };
            g_vk.vkFlushMappedMemoryRanges(g_vk_device, 1, &mr);
        }
        g_vk.vkUnmapMemory(g_vk_device, mobj->vk_memory);
        return SUDA_SUCCESS;
    }

    /* Device-local: stage through a host-visible buffer. */
    VkBuffer stage = VK_NULL_HANDLE;
    VkDeviceMemory stage_mem = VK_NULL_HANDLE;
    int hv = 0, hc = 0;
    suda_result_t r = vk_create_buffer(
        count, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        0, &stage, &stage_mem, &hv, &hc);
    if (r != SUDA_SUCCESS)
        return r;

    void *mapped = NULL;
    if (g_vk.vkMapMemory(g_vk_device, stage_mem, 0, count, 0, &mapped) != VK_SUCCESS) {
        g_vk.vkFreeMemory(g_vk_device, stage_mem, NULL);
        g_vk.vkDestroyBuffer(g_vk_device, stage, NULL);
        return SUDA_ERROR_MAP_FAILED;
    }
    memcpy(mapped, src, count);
    g_vk.vkUnmapMemory(g_vk_device, stage_mem);

    VkCommandBuffer cb = vk_oneshot_begin();
    if (cb == VK_NULL_HANDLE) {
        g_vk.vkFreeMemory(g_vk_device, stage_mem, NULL);
        g_vk.vkDestroyBuffer(g_vk_device, stage, NULL);
        return SUDA_ERROR_UNKNOWN;
    }
    VkBufferCopy region = { .srcOffset = 0, .dstOffset = 0, .size = count };
    g_vk.vkCmdCopyBuffer(cb, stage, mobj->vk_buffer, 1, &region);
    r = vk_oneshot_end_submit(cb);

    g_vk.vkFreeMemory(g_vk_device, stage_mem, NULL);
    g_vk.vkDestroyBuffer(g_vk_device, stage, NULL);
    return r;
}

/* Copy device buffer -> host. */
static suda_result_t vk_copy_device_to_host(suda_mem_obj_t *mobj, void *dst,
                                            size_t count)
{
    SUDA_DBG("memcpy D2H: %zu bytes\n", count);
    if (count > mobj->size)
        return SUDA_ERROR_INVALID_VALUE;

    if (mobj->host_visible) {
        void *mapped = NULL;
        if (g_vk.vkMapMemory(g_vk_device, mobj->vk_memory, 0, count, 0, &mapped)
            != VK_SUCCESS)
            return SUDA_ERROR_MAP_FAILED;
        if (!mobj->host_coherent) {
            VkMappedMemoryRange mr = {
                .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
                .memory = mobj->vk_memory,
                .offset = 0,
                .size = count,
            };
            g_vk.vkInvalidateMappedMemoryRanges(g_vk_device, 1, &mr);
        }
        memcpy(dst, mapped, count);
        g_vk.vkUnmapMemory(g_vk_device, mobj->vk_memory);
        return SUDA_SUCCESS;
    }

    VkBuffer stage = VK_NULL_HANDLE;
    VkDeviceMemory stage_mem = VK_NULL_HANDLE;
    int hv = 0, hc = 0;
    suda_result_t r = vk_create_buffer(
        count, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        0, &stage, &stage_mem, &hv, &hc);
    if (r != SUDA_SUCCESS)
        return r;

    VkCommandBuffer cb = vk_oneshot_begin();
    if (cb == VK_NULL_HANDLE) {
        g_vk.vkFreeMemory(g_vk_device, stage_mem, NULL);
        g_vk.vkDestroyBuffer(g_vk_device, stage, NULL);
        return SUDA_ERROR_UNKNOWN;
    }
    VkBufferCopy region = { .srcOffset = 0, .dstOffset = 0, .size = count };
    g_vk.vkCmdCopyBuffer(cb, mobj->vk_buffer, stage, 1, &region);
    r = vk_oneshot_end_submit(cb);
    if (r != SUDA_SUCCESS) {
        g_vk.vkFreeMemory(g_vk_device, stage_mem, NULL);
        g_vk.vkDestroyBuffer(g_vk_device, stage, NULL);
        return r;
    }

    void *mapped = NULL;
    if (g_vk.vkMapMemory(g_vk_device, stage_mem, 0, count, 0, &mapped) != VK_SUCCESS) {
        g_vk.vkFreeMemory(g_vk_device, stage_mem, NULL);
        g_vk.vkDestroyBuffer(g_vk_device, stage, NULL);
        return SUDA_ERROR_MAP_FAILED;
    }
    memcpy(dst, mapped, count);
    g_vk.vkUnmapMemory(g_vk_device, stage_mem);

    g_vk.vkFreeMemory(g_vk_device, stage_mem, NULL);
    g_vk.vkDestroyBuffer(g_vk_device, stage, NULL);
    return SUDA_SUCCESS;
}

static suda_result_t vk_copy_device_to_device(suda_mem_obj_t *dst,
                                              suda_mem_obj_t *src, size_t count)
{
    if (count > dst->size || count > src->size)
        return SUDA_ERROR_INVALID_VALUE;
    VkCommandBuffer cb = vk_oneshot_begin();
    if (cb == VK_NULL_HANDLE)
        return SUDA_ERROR_UNKNOWN;
    VkBufferCopy region = { .srcOffset = 0, .dstOffset = 0, .size = count };
    g_vk.vkCmdCopyBuffer(cb, src->vk_buffer, dst->vk_buffer, 1, &region);
    return vk_oneshot_end_submit(cb);
}

suda_result_t suda_vk_memcpy(void *dst, const void *src, size_t count, int kind)
{
    if (!dst || !src || count == 0)
        return SUDA_ERROR_INVALID_VALUE;
    if (!g_vk_initialized)
        return SUDA_ERROR_NOT_INITIALIZED;

    if (kind == 1) { /* H2D */
        suda_mem_obj_t *d = (suda_mem_obj_t *)dst;
        if (d->magic != SUDA_MEM_MAGIC)
            return SUDA_ERROR_INVALID_VALUE;
        return vk_copy_host_to_device(d, src, count);
    }
    if (kind == 2) { /* D2H */
        suda_mem_obj_t *s = (suda_mem_obj_t *)src;
        if (s->magic != SUDA_MEM_MAGIC)
            return SUDA_ERROR_INVALID_VALUE;
        return vk_copy_device_to_host(s, dst, count);
    }
    if (kind == 3) { /* D2D */
        suda_mem_obj_t *d = (suda_mem_obj_t *)dst;
        suda_mem_obj_t *s = (suda_mem_obj_t *)src;
        if (d->magic != SUDA_MEM_MAGIC || s->magic != SUDA_MEM_MAGIC)
            return SUDA_ERROR_INVALID_VALUE;
        return vk_copy_device_to_device(d, s, count);
    }
    memcpy(dst, src, count);
    return SUDA_SUCCESS;
}

suda_result_t suda_vk_memset(void *dptr, int value, size_t count)
{
    if (!dptr || count == 0)
        return SUDA_ERROR_INVALID_VALUE;
    if (!g_vk_initialized)
        return SUDA_ERROR_NOT_INITIALIZED;

    suda_mem_obj_t *mobj = (suda_mem_obj_t *)dptr;
    if (mobj->magic != SUDA_MEM_MAGIC)
        return SUDA_ERROR_INVALID_VALUE;
    if (count > mobj->size)
        return SUDA_ERROR_INVALID_VALUE;

    if (mobj->host_visible) {
        void *mapped = NULL;
        if (g_vk.vkMapMemory(g_vk_device, mobj->vk_memory, 0, count, 0,
                             &mapped) != VK_SUCCESS)
            return SUDA_ERROR_MAP_FAILED;
        memset(mapped, value, count);
        if (!mobj->host_coherent) {
            VkMappedMemoryRange mr = {
                .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
                .memory = mobj->vk_memory,
                .offset = 0,
                .size = count,
            };
            g_vk.vkFlushMappedMemoryRanges(g_vk_device, 1, &mr);
        }
        g_vk.vkUnmapMemory(g_vk_device, mobj->vk_memory);
        return SUDA_SUCCESS;
    }

    void *stage = malloc(count);
    if (!stage)
        return SUDA_ERROR_OUT_OF_MEMORY;
    memset(stage, value, count);
    suda_result_t r = vk_copy_host_to_device(mobj, stage, count);
    free(stage);
    return r;
}

/* =========================================================================
 * Module / function loading
 * ========================================================================= */

struct suda_module_obj {
    const char *source;     /* PTX text (owned) */
    size_t      source_size;
    struct suda_module_obj *next;
};
typedef struct suda_module_obj suda_module_obj_t;

struct suda_function_obj {
    suda_module_t        module;
    char                *name;
    suda_ptx_signature_t sig;
    struct suda_function_obj *next;

    int                  built;
    unsigned             block_x, block_y, block_z;
    VkShaderModule       shader_module;
    VkDescriptorSetLayout descriptor_set_layout;
    VkPipelineLayout     pipeline_layout;
    VkPipeline           pipeline;
};
typedef struct suda_function_obj suda_function_obj_t;

suda_result_t suda_vk_module_load_data(suda_module_t *module,
                                       const void *image, size_t image_size)
{
    if (!module || !image)
        return SUDA_ERROR_INVALID_VALUE;
    if (!g_vk_initialized)
        return SUDA_ERROR_NOT_INITIALIZED;

    suda_module_obj_t *mobj = calloc(1, sizeof(*mobj));
    if (!mobj)
        return SUDA_ERROR_OUT_OF_MEMORY;

    size_t n = strlen((const char *)image) + 1;
    char *copy = malloc(n);
    if (!copy) {
        free(mobj);
        return SUDA_ERROR_OUT_OF_MEMORY;
    }
    memcpy(copy, image, n);
    mobj->source = copy;
    mobj->source_size = image_size;
    mobj->next = g_module_list;
    g_module_list = mobj;

    *module = (suda_module_t)mobj;
    return SUDA_SUCCESS;
}

suda_result_t suda_vk_module_load_file(suda_module_t *module, const char *fname)
{
    if (!module || !fname)
        return SUDA_ERROR_INVALID_VALUE;
    if (!g_vk_initialized)
        return SUDA_ERROR_NOT_INITIALIZED;

    FILE *f = fopen(fname, "rb");
    if (!f)
        return SUDA_ERROR_FILE_NOT_FOUND;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return SUDA_ERROR_INVALID_PTX; }
    char *buf = malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return SUDA_ERROR_OUT_OF_MEMORY; }
    size_t rd = fread(buf, 1, (size_t)sz, f);
    buf[rd] = '\0';
    fclose(f);
    suda_result_t r = suda_vk_module_load_data(module, buf, rd);
    free(buf);
    return r;
}

suda_result_t suda_vk_module_unload(suda_module_t module)
{
    if (!module)
        return SUDA_ERROR_INVALID_VALUE;
    suda_module_obj_t *mobj = (suda_module_obj_t *)module;
    struct suda_module_obj **pp = &g_module_list;
    while (*pp && *pp != mobj)
        pp = &(*pp)->next;
    if (*pp == mobj)
        *pp = mobj->next;
    free((void *)mobj->source);
    free(mobj);
    return SUDA_SUCCESS;
}

static void vk_function_release(suda_function_obj_t *fobj)
{
    if (fobj->pipeline != VK_NULL_HANDLE)
        g_vk.vkDestroyPipeline(g_vk_device, fobj->pipeline, NULL);
    if (fobj->pipeline_layout != VK_NULL_HANDLE)
        g_vk.vkDestroyPipelineLayout(g_vk_device, fobj->pipeline_layout, NULL);
    if (fobj->descriptor_set_layout != VK_NULL_HANDLE)
        g_vk.vkDestroyDescriptorSetLayout(g_vk_device, fobj->descriptor_set_layout, NULL);
    if (fobj->shader_module != VK_NULL_HANDLE)
        g_vk.vkDestroyShaderModule(g_vk_device, fobj->shader_module, NULL);
    fobj->pipeline = VK_NULL_HANDLE;
    fobj->pipeline_layout = VK_NULL_HANDLE;
    fobj->descriptor_set_layout = VK_NULL_HANDLE;
    fobj->shader_module = VK_NULL_HANDLE;
    fobj->built = 0;
}

static void vk_release_all_objects(void)
{
    while (g_function_list) {
        suda_function_obj_t *f = g_function_list;
        g_function_list = f->next;
        vk_function_release(f);
        free(f->name);
        free(f);
    }
    while (g_module_list) {
        suda_module_obj_t *m = g_module_list;
        g_module_list = m->next;
        free((void *)m->source);
        free(m);
    }
}

suda_result_t suda_vk_module_get_function(suda_function_t *fn,
                                          suda_module_t module,
                                          const char *name)
{
    if (!fn || !module || !name)
        return SUDA_ERROR_INVALID_VALUE;

    suda_module_obj_t *mobj = (suda_module_obj_t *)module;
    suda_function_obj_t *fobj = calloc(1, sizeof(*fobj));
    if (!fobj)
        return SUDA_ERROR_OUT_OF_MEMORY;

    fobj->module = module;
    size_t n = strlen(name) + 1;
    fobj->name = malloc(n);
    if (!fobj->name) {
        free(fobj);
        return SUDA_ERROR_OUT_OF_MEMORY;
    }
    memcpy(fobj->name, name, n);

    if (suda_ptx2spv_parse_signature(mobj->source, name, &fobj->sig) != SUDA_SUCCESS) {
        free(fobj->name);
        free(fobj);
        return SUDA_ERROR_INVALID_PTX;
    }

    fobj->next = g_function_list;
    g_function_list = fobj;

    *fn = (suda_function_t)fobj;
    return SUDA_SUCCESS;
}

suda_result_t suda_vk_func_get_attribute(int *pi, suda_function_attribute_t attrib,
                                         suda_function_t hfunc)
{
    if (!pi || !hfunc)
        return SUDA_ERROR_INVALID_VALUE;
    suda_function_obj_t *fobj = (suda_function_obj_t *)hfunc;
    switch (attrib) {
    case SUDA_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: *pi = 1024; break;
    case SUDA_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES:     *pi = 0; break;
    case SUDA_FUNC_ATTRIBUTE_CONST_SIZE_BYTES:      *pi = 0; break;
    case SUDA_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES:      *pi = 0; break;
    case SUDA_FUNC_ATTRIBUTE_NUM_REGS:              *pi = 0; break;
    case SUDA_FUNC_ATTRIBUTE_PTX_VERSION:           *pi = 70; break;
    case SUDA_FUNC_ATTRIBUTE_BINARY_VERSION:        *pi = 0; break;
    case SUDA_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: *pi = 0; break;
    case SUDA_FUNC_ATTRIBUTE_PREFERRED_SHMEM_CARVEOUT: *pi = 0; break;
    default: return SUDA_ERROR_INVALID_VALUE;
    }
    (void)fobj;
    return SUDA_SUCCESS;
}

/* =========================================================================
 * Pipeline construction
 * ========================================================================= */

static uint64_t vk_shader_key(const char *ptx, const char *entry,
                              unsigned bx, unsigned by, unsigned bz)
{
    uint64_t h = 1469598103934665603ull;
    h = suda_hash_fnv1a_64(ptx, strlen(ptx), h);
    h = suda_hash_fnv1a_64(entry, strlen(entry), h);
    uint32_t dims[3] = { bx, by, bz };
    h = suda_hash_fnv1a_64(dims, sizeof(dims), h);
    return h;
}

/* Build (or reuse) the pipeline for a function with the given block dims. */
static suda_result_t vk_build_pipeline(suda_function_obj_t *fobj,
                                       unsigned bx, unsigned by, unsigned bz)
{
    if (fobj->built && fobj->block_x == bx && fobj->block_y == by &&
        fobj->block_z == bz)
        return SUDA_SUCCESS;

    vk_function_release(fobj);

    suda_module_obj_t *mobj = (suda_module_obj_t *)fobj->module;
    uint64_t key = vk_shader_key(mobj->source, fobj->name, bx, by, bz);

    uint32_t *spirv = NULL;
    size_t spirv_bytes = 0;
    suda_spirv_binary_t compiled;
    suda_spirv_binary_init(&compiled);
    int cache_owned = 0;

    if (suda_shader_cache_lookup(&g_shader_cache, key, &spirv, &spirv_bytes)) {
        cache_owned = 1;
    } else {
        suda_result_t r = suda_ptx2spv_compile_ex(mobj->source, &fobj->sig,
                                                  bx, by, bz, &compiled);
        if (r != SUDA_SUCCESS)
            return r;
        spirv = compiled.words;
        spirv_bytes = compiled.count * sizeof(uint32_t);
        suda_shader_cache_insert(&g_shader_cache, key, spirv, compiled.count);
    }
    if (!spirv || spirv_bytes == 0) {
        suda_spirv_binary_destroy(&compiled);
        return SUDA_ERROR_INVALID_PTX;
    }

    SUDA_DBG("pipeline: entry=%s block=%ux%ux%u spirv=%zu words\n",
             fobj->name, bx, by, bz, spirv_bytes / sizeof(uint32_t));

    suda_result_t result = SUDA_SUCCESS;

    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spirv_bytes,
        .pCode = spirv,
    };
    if (g_vk.vkCreateShaderModule(g_vk_device, &smci, NULL, &fobj->shader_module)
        != VK_SUCCESS) {
        result = SUDA_ERROR_INITIALIZATION_FAILED;
        goto done;
    }

    /* Descriptor set layout: one storage buffer per buffer param, plus one for
     * the packed scalar args buffer. */
    {
        uint32_t nbind = (uint32_t)fobj->sig.buffer_count +
                         (fobj->sig.scalar_count > 0 ? 1u : 0u);
        if (nbind == 0)
            nbind = 1; /* Vulkan requires at least one binding if we use a set */
        VkDescriptorSetLayoutBinding bindings[SUDA_PTX_MAX_PARAMS + 1];
        for (uint32_t i = 0; i < nbind; i++) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            bindings[i].pImmutableSamplers = NULL;
        }
        VkDescriptorSetLayoutCreateInfo dslci = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = nbind,
            .pBindings = bindings,
        };
        if (g_vk.vkCreateDescriptorSetLayout(g_vk_device, &dslci, NULL,
                                             &fobj->descriptor_set_layout) != VK_SUCCESS) {
            result = SUDA_ERROR_INITIALIZATION_FAILED;
            goto done;
        }
    }

    {
        VkPipelineLayoutCreateInfo plci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1,
            .pSetLayouts = &fobj->descriptor_set_layout,
        };
        if (g_vk.vkCreatePipelineLayout(g_vk_device, &plci, NULL,
                                        &fobj->pipeline_layout) != VK_SUCCESS) {
            result = SUDA_ERROR_INITIALIZATION_FAILED;
            goto done;
        }
    }

    {
        VkComputePipelineCreateInfo cpci;
        memset(&cpci, 0, sizeof(cpci));
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = fobj->shader_module;
        cpci.stage.pName = fobj->sig.entry;
        cpci.layout = fobj->pipeline_layout;
        if (g_vk.vkCreateComputePipelines(g_vk_device, VK_NULL_HANDLE, 1, &cpci,
                                          NULL, &fobj->pipeline) != VK_SUCCESS) {
            result = SUDA_ERROR_INITIALIZATION_FAILED;
            goto done;
        }
    }

    fobj->block_x = bx;
    fobj->block_y = by;
    fobj->block_z = bz;
    fobj->built = 1;

done:
    if (result != SUDA_SUCCESS)
        suda_dump_spirv(spirv, spirv_bytes / sizeof(uint32_t),
                        "Vulkan pipeline creation failed");
    (void)cache_owned;
    suda_spirv_binary_destroy(&compiled);
    if (result != SUDA_SUCCESS)
        vk_function_release(fobj);
    return result;
}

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
                                    void **kernel_params)
{
    (void)stream;
    (void)shared_mem_bytes;
    if (!f)
        return SUDA_ERROR_INVALID_VALUE;
    if (!g_vk_initialized)
        return SUDA_ERROR_NOT_INITIALIZED;
    if (!kernel_params)
        return SUDA_ERROR_INVALID_VALUE;

    suda_function_obj_t *fobj = (suda_function_obj_t *)f;
    suda_result_t r = vk_build_pipeline(fobj, block_dim_x, block_dim_y, block_dim_z);
    if (r != SUDA_SUCCESS)
        return r;

    const suda_ptx_signature_t *sig = &fobj->sig;
    uint32_t nbind = (uint32_t)sig->buffer_count +
                     (sig->scalar_count > 0 ? 1u : 0u);
    if (nbind == 0)
        nbind = 1;

    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    VkDescriptorSet desc_set = VK_NULL_HANDLE;
    VkBuffer args_buf = VK_NULL_HANDLE;
    VkDeviceMemory args_mem = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    suda_result_t result = SUDA_SUCCESS;

    /* Descriptor pool + set. */
    {
        VkDescriptorPoolSize psize = {
            .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = nbind,
        };
        VkDescriptorPoolCreateInfo dpci = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .maxSets = 1,
            .poolSizeCount = 1,
            .pPoolSizes = &psize,
        };
        if (g_vk.vkCreateDescriptorPool(g_vk_device, &dpci, NULL, &desc_pool)
            != VK_SUCCESS)
            return SUDA_ERROR_OUT_OF_MEMORY;
        VkDescriptorSetAllocateInfo dsai = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = desc_pool,
            .descriptorSetCount = 1,
            .pSetLayouts = &fobj->descriptor_set_layout,
        };
        if (g_vk.vkAllocateDescriptorSets(g_vk_device, &dsai, &desc_set)
            != VK_SUCCESS) {
            g_vk.vkDestroyDescriptorPool(g_vk_device, desc_pool, NULL);
            return SUDA_ERROR_OUT_OF_MEMORY;
        }
    }

    /* Build descriptor writes. */
    VkWriteDescriptorSet writes[SUDA_PTX_MAX_PARAMS + 1];
    VkDescriptorBufferInfo buf_infos[SUDA_PTX_MAX_PARAMS + 1];
    memset(writes, 0, sizeof(writes));
    int nwrites = 0;
    int scalar_slot = 0;
    void *args_host = NULL;

    if (sig->scalar_count > 0) {
        size_t args_bytes = (size_t)sig->scalar_count * 4;
        int hv = 0, hc = 0;
        r = vk_create_buffer(args_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                             0, &args_buf, &args_mem, &hv, &hc);
        if (r != SUDA_SUCCESS) { result = r; goto cleanup; }
        if (g_vk.vkMapMemory(g_vk_device, args_mem, 0, args_bytes, 0, &args_host)
            != VK_SUCCESS) {
            result = SUDA_ERROR_MAP_FAILED;
            goto cleanup;
        }
        memset(args_host, 0, args_bytes);
    }

    for (int i = 0; i < sig->param_count; i++) {
        const suda_ptx_param_t *p = &sig->params[i];
        if (p->kind == SUDA_PTX_PARAM_BUFFER) {
            suda_mem_obj_t *mobj = *(suda_mem_obj_t **)kernel_params[i];
            if (!mobj || mobj->magic != SUDA_MEM_MAGIC) {
                result = SUDA_ERROR_INVALID_VALUE;
                goto cleanup;
            }
            int b = 0;
            for (int j = 0; j < i; j++)
                if (sig->params[j].kind == SUDA_PTX_PARAM_BUFFER)
                    b++;
            buf_infos[nwrites].buffer = mobj->vk_buffer;
            buf_infos[nwrites].offset = 0;
            buf_infos[nwrites].range = VK_WHOLE_SIZE;
            writes[nwrites].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[nwrites].dstSet = desc_set;
            writes[nwrites].dstBinding = (uint32_t)b;
            writes[nwrites].descriptorCount = 1;
            writes[nwrites].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[nwrites].pBufferInfo = &buf_infos[nwrites];
            nwrites++;
        } else {
            /* Pack the scalar (u32 or f32) into the args buffer. */
            if (args_host) {
                if (p->kind == SUDA_PTX_PARAM_F32) {
                    float v = *(float *)kernel_params[i];
                    memcpy((char *)args_host + scalar_slot * 4, &v, 4);
                } else {
                    uint32_t v = *(uint32_t *)kernel_params[i];
                    memcpy((char *)args_host + scalar_slot * 4, &v, 4);
                }
            }
            scalar_slot++;
        }
    }

    if (args_host) {
        g_vk.vkUnmapMemory(g_vk_device, args_mem);
        args_host = NULL;
        buf_infos[nwrites].buffer = args_buf;
        buf_infos[nwrites].offset = 0;
        buf_infos[nwrites].range = VK_WHOLE_SIZE;
        writes[nwrites].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[nwrites].dstSet = desc_set;
        writes[nwrites].dstBinding = (uint32_t)sig->buffer_count;
        writes[nwrites].descriptorCount = 1;
        writes[nwrites].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[nwrites].pBufferInfo = &buf_infos[nwrites];
        nwrites++;
    }

    if (nwrites > 0)
        g_vk.vkUpdateDescriptorSets(g_vk_device, (uint32_t)nwrites, writes, 0, NULL);

    /* Record + submit the dispatch. */
    SUDA_DBG("dispatch: grid=%ux%ux%u block=%ux%ux%u binds=%u\n",
             grid_dim_x, grid_dim_y, grid_dim_z,
             block_dim_x, block_dim_y, block_dim_z, nbind);
    cb = vk_oneshot_begin();
    if (cb == VK_NULL_HANDLE) { result = SUDA_ERROR_UNKNOWN; goto cleanup; }
    g_vk.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, fobj->pipeline);
    g_vk.vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                 fobj->pipeline_layout, 0, 1, &desc_set, 0, NULL);
    g_vk.vkCmdDispatch(cb, grid_dim_x, grid_dim_y, grid_dim_z);
    result = vk_oneshot_end_submit(cb);
    cb = VK_NULL_HANDLE;
    if (result != SUDA_SUCCESS) {
        fprintf(stderr, "[suda] dispatch failed (result=%d)\n", (int)result);
        suda_module_obj_t *mobj = (suda_module_obj_t *)fobj->module;
        suda_spirv_binary_t tmp;
        suda_spirv_binary_init(&tmp);
        if (suda_ptx2spv_compile_ex(mobj->source, &fobj->sig, block_dim_x,
                                    block_dim_y, block_dim_z, &tmp)
            == SUDA_SUCCESS)
            suda_dump_spirv(tmp.words, tmp.count, "dispatch failed");
        suda_spirv_binary_destroy(&tmp);
    }

cleanup:
    if (args_host)
        g_vk.vkUnmapMemory(g_vk_device, args_mem);
    if (args_buf != VK_NULL_HANDLE)
        g_vk.vkDestroyBuffer(g_vk_device, args_buf, NULL);
    if (args_mem != VK_NULL_HANDLE)
        g_vk.vkFreeMemory(g_vk_device, args_mem, NULL);
    if (desc_pool != VK_NULL_HANDLE)
        g_vk.vkDestroyDescriptorPool(g_vk_device, desc_pool, NULL);
    return result;
}

/* =========================================================================
 * Stream management
 * ========================================================================= */

typedef struct suda_stream_obj {
    VkCommandBuffer cmd_buffer;
    VkCommandPool   cmd_pool;
    VkFence         fence;
    VkDevice        vk_device;
} suda_stream_obj_t;

suda_result_t suda_vk_stream_create(suda_stream_t *stream)
{
    if (!stream)
        return SUDA_ERROR_INVALID_VALUE;
    if (!g_vk_initialized)
        return SUDA_ERROR_NOT_INITIALIZED;

    suda_stream_obj_t *sobj = calloc(1, sizeof(*sobj));
    if (!sobj)
        return SUDA_ERROR_OUT_OF_MEMORY;
    sobj->vk_device = g_vk_device;

    VkCommandPoolCreateInfo cp = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = g_vk_queue_family_index,
        .flags = 0,
    };
    if (g_vk.vkCreateCommandPool(g_vk_device, &cp, NULL, &sobj->cmd_pool)
        != VK_SUCCESS) {
        free(sobj);
        return SUDA_ERROR_INITIALIZATION_FAILED;
    }
    VkCommandBufferAllocateInfo cba = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = sobj->cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    if (g_vk.vkAllocateCommandBuffers(g_vk_device, &cba, &sobj->cmd_buffer)
        != VK_SUCCESS) {
        g_vk.vkDestroyCommandPool(g_vk_device, sobj->cmd_pool, NULL);
        free(sobj);
        return SUDA_ERROR_OUT_OF_MEMORY;
    }
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (g_vk.vkCreateFence(g_vk_device, &fci, NULL, &sobj->fence) != VK_SUCCESS) {
        g_vk.vkDestroyCommandPool(g_vk_device, sobj->cmd_pool, NULL);
        free(sobj);
        return SUDA_ERROR_OUT_OF_MEMORY;
    }
    *stream = (suda_stream_t)sobj;
    return SUDA_SUCCESS;
}

suda_result_t suda_vk_stream_destroy(suda_stream_t stream)
{
    if (!stream)
        return SUDA_ERROR_INVALID_VALUE;
    suda_stream_obj_t *sobj = (suda_stream_obj_t *)stream;
    if (sobj->fence != VK_NULL_HANDLE)
        g_vk.vkDestroyFence(sobj->vk_device, sobj->fence, NULL);
    if (sobj->cmd_pool != VK_NULL_HANDLE)
        g_vk.vkDestroyCommandPool(sobj->vk_device, sobj->cmd_pool, NULL);
    free(sobj);
    return SUDA_SUCCESS;
}

suda_result_t suda_vk_stream_synchronize(suda_stream_t stream)
{
    if (!stream)
        return SUDA_ERROR_INVALID_VALUE;
    if (g_vk.vkQueueWaitIdle(g_vk_queue) != VK_SUCCESS)
        return SUDA_ERROR_UNKNOWN;
    return SUDA_SUCCESS;
}

suda_result_t suda_vk_stream_query(suda_stream_t stream)
{
    if (!stream)
        return SUDA_ERROR_INVALID_VALUE;
    /* Kernels are submitted and completed synchronously (queue wait idle), so a
     * stream is always quiescent by the time control returns to the caller. */
    return SUDA_SUCCESS;
}

/* =========================================================================
 * Event management
 * ========================================================================= */

typedef struct suda_event_obj {
    VkFence  fence;
    VkDevice vk_device;
    uint64_t t_ns;      /* monotonic timestamp captured at record time */
    int      recorded;
} suda_event_obj_t;

static uint64_t suda_now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

suda_result_t suda_vk_event_create(suda_event_t *event)
{
    if (!event)
        return SUDA_ERROR_INVALID_VALUE;
    if (!g_vk_initialized)
        return SUDA_ERROR_NOT_INITIALIZED;

    suda_event_obj_t *eobj = calloc(1, sizeof(*eobj));
    if (!eobj)
        return SUDA_ERROR_OUT_OF_MEMORY;
    eobj->vk_device = g_vk_device;
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
                              .flags = VK_FENCE_CREATE_SIGNALED_BIT };
    if (g_vk.vkCreateFence(g_vk_device, &fci, NULL, &eobj->fence) != VK_SUCCESS) {
        free(eobj);
        return SUDA_ERROR_OUT_OF_MEMORY;
    }
    *event = (suda_event_t)eobj;
    return SUDA_SUCCESS;
}

suda_result_t suda_vk_event_destroy(suda_event_t event)
{
    if (!event)
        return SUDA_ERROR_INVALID_VALUE;
    suda_event_obj_t *eobj = (suda_event_obj_t *)event;
    if (eobj->fence != VK_NULL_HANDLE)
        g_vk.vkDestroyFence(eobj->vk_device, eobj->fence, NULL);
    free(eobj);
    return SUDA_SUCCESS;
}

suda_result_t suda_vk_event_record(suda_event_t event, suda_stream_t stream)
{
    (void)stream; /* all work is synchronous; the stream is already drained */
    if (!event)
        return SUDA_ERROR_INVALID_VALUE;
    suda_event_obj_t *eobj = (suda_event_obj_t *)event;
    eobj->t_ns = suda_now_ns();
    eobj->recorded = 1;
    return SUDA_SUCCESS;
}

suda_result_t suda_vk_event_synchronize(suda_event_t event)
{
    if (!event)
        return SUDA_ERROR_INVALID_VALUE;
    return g_vk.vkDeviceWaitIdle(g_vk_device) == VK_SUCCESS
               ? SUDA_SUCCESS : SUDA_ERROR_UNKNOWN;
}

suda_result_t suda_vk_event_query(suda_event_t event)
{
    if (!event)
        return SUDA_ERROR_INVALID_VALUE;
    suda_event_obj_t *eobj = (suda_event_obj_t *)event;
    return eobj->recorded ? SUDA_SUCCESS : SUDA_ERROR_NOT_READY;
}

suda_result_t suda_vk_event_elapsed_time(float *ms, suda_event_t start,
                                         suda_event_t end)
{
    if (!ms || !start || !end)
        return SUDA_ERROR_INVALID_VALUE;
    suda_event_obj_t *s = (suda_event_obj_t *)start;
    suda_event_obj_t *e = (suda_event_obj_t *)end;
    if (!s->recorded || !e->recorded)
        return SUDA_ERROR_NOT_READY;
    *ms = (e->t_ns >= s->t_ns) ? (float)(e->t_ns - s->t_ns) / 1.0e6f : 0.0f;
    return SUDA_SUCCESS;
}
