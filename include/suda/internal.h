#ifndef SUDA_INTERNAL_H
#define SUDA_INTERNAL_H

/*
 * suda/internal.h — Internal headers shared across SUDA modules.
 *
 * These are not part of the public ABI and must not be included by consumers
 * of the SUDA library.
 */

#include "suda/abi.h"

#include <pthread.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Vulkan backend opaque types (forward declarations) ---- */

struct suda_vk_instance;
struct suda_vk_physical_device;
struct suda_vk_device;
struct suda_vk_queue;
struct suda_vk_command_pool;
struct suda_vk_buffer;
struct suda_vk_memory;
struct suda_vk_shader_module;
struct suda_vk_pipeline;
struct suda_vk_descriptor_set_layout;
struct suda_vk_descriptor_pool;
struct suda_vk_descriptor_set;
struct suda_vk_fence;
struct suda_vk_semaphore;

/* ---- Bounded in-memory shader cache (ring buffer) ---- */

#define SUDA_SHADER_CACHE_MAX_ENTRIES  64
#define SUDA_SHADER_CACHE_MAX_BYTES    (16 * 1024 * 1024) /* 16 MiB default */

typedef struct suda_shader_cache_entry {
    uint64_t        key;            /* hash of the PTX/SPIR-V source */
    uint32_t       *spirv;          /* owned SPIR-V binary */
    size_t          spirv_words;    /* number of uint32 words */
    size_t          spirv_bytes;    /* size in bytes */
    uint64_t        last_used;      /* LRU timestamp */
    int             valid;          /* 1 if slot is occupied */
} suda_shader_cache_entry_t;

typedef struct suda_shader_cache {
    suda_shader_cache_entry_t entries[SUDA_SHADER_CACHE_MAX_ENTRIES];
    size_t                    count;        /* occupied slots */
    size_t                    total_bytes;  /* total bytes stored */
    uint64_t                  tick;         /* monotonic LRU clock */
    pthread_mutex_t           lock;         /* guards all fields above */
    int                       lock_ready;   /* 1 once lock is initialized */
} suda_shader_cache_t;

/* Cache operations (implemented in src/vk/shader_cache.c).
 *
 * All operations are internally synchronized via the cache's pthread mutex.
 * suda_shader_cache_init() must be called once before any other operation and
 * suda_shader_cache_destroy() releases the mutex. */
void  suda_shader_cache_init(suda_shader_cache_t *cache);
void  suda_shader_cache_destroy(suda_shader_cache_t *cache);
int   suda_shader_cache_lookup(suda_shader_cache_t *cache, uint64_t key,
                               uint32_t **spirv_out, size_t *bytes_out);
/* Insert a compiled shader. Entries larger than SUDA_SHADER_CACHE_MAX_BYTES are
 * rejected (never cached) so a single oversized shader can never evict the
 * whole cache — Zero-Bloat / Anti-SSD-Wear. Returns 1 if cached, 0 if skipped. */
int   suda_shader_cache_insert(suda_shader_cache_t *cache, uint64_t key,
                               const uint32_t *spirv, size_t words);
void  suda_shader_cache_evict_lru(suda_shader_cache_t *cache);
void  suda_shader_cache_reset(suda_shader_cache_t *cache);

/* ---- Simple FNV-1a 64-bit hash for shader keys ---- */
uint64_t suda_hash_fnv1a_64(const void *data, size_t len, uint64_t seed);

#ifdef __cplusplus
}
#endif

#endif /* SUDA_INTERNAL_H */