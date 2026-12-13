/*
 * suda/vk/shader_cache.c — Bounded in-memory shader cache (ring buffer).
 *
 * Caches compiled SPIR-V shaders keyed by a hash of the PTX/SPIR-V source.
 * Bounded in-memory by default: never dumps gigabytes of JIT cache to disk,
 * satisfying the Zero-Bloat & Anti-SSD-Wear rule.
 *
 * Thread-safety: every public operation takes the cache's pthread mutex. The
 * internal *_nolock helpers assume the caller already holds it.
 *
 * LGPL-3.0-or-later.
 */

#include "suda/internal.h"

#include <stdlib.h>
#include <string.h>

/* Simple FNV-1a 64-bit hash. */
uint64_t suda_hash_fnv1a_64(const void *data, size_t len, uint64_t seed)
{
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = seed;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 0x100000001B3ull; /* FNV prime */
    }
    return h;
}

/* ---- Locking helpers ---------------------------------------------------- */

static void cache_lock(suda_shader_cache_t *cache)
{
    if (cache->lock_ready)
        pthread_mutex_lock(&cache->lock);
}

static void cache_unlock(suda_shader_cache_t *cache)
{
    if (cache->lock_ready)
        pthread_mutex_unlock(&cache->lock);
}

void suda_shader_cache_init(suda_shader_cache_t *cache)
{
    if (!cache)
        return;
    memset(cache, 0, sizeof(*cache));
    if (pthread_mutex_init(&cache->lock, NULL) == 0)
        cache->lock_ready = 1;
}

void suda_shader_cache_destroy(suda_shader_cache_t *cache)
{
    if (!cache)
        return;
    suda_shader_cache_reset(cache);
    if (cache->lock_ready) {
        pthread_mutex_destroy(&cache->lock);
        cache->lock_ready = 0;
    }
}

/* ---- Internal (lock held) ----------------------------------------------- */

static void evict_lru_nolock(suda_shader_cache_t *cache)
{
    if (cache->count == 0)
        return;

    size_t lru = (size_t)-1;
    uint64_t oldest = UINT64_MAX;
    for (size_t i = 0; i < cache->count; i++) {
        if (!cache->entries[i].valid)
            continue;
        if (cache->entries[i].last_used < oldest) {
            oldest = cache->entries[i].last_used;
            lru = i;
        }
    }
    if (lru == (size_t)-1)
        return;

    size_t freed_bytes = cache->entries[lru].spirv_bytes;
    free(cache->entries[lru].spirv);
    cache->entries[lru].spirv = NULL;
    cache->entries[lru].valid = 0;
    cache->entries[lru].key = 0;
    cache->entries[lru].spirv_words = 0;
    cache->entries[lru].spirv_bytes = 0;
    cache->entries[lru].last_used = 0;
    if (cache->total_bytes >= freed_bytes)
        cache->total_bytes -= freed_bytes;
    else
        cache->total_bytes = 0;
    while (cache->count > 0 && !cache->entries[cache->count - 1].valid)
        cache->count--;
}

static void reset_nolock(suda_shader_cache_t *cache)
{
    for (size_t i = 0; i < cache->count; i++) {
        if (cache->entries[i].valid) {
            free(cache->entries[i].spirv);
            cache->entries[i].spirv = NULL;
            cache->entries[i].valid = 0;
            cache->entries[i].key = 0;
            cache->entries[i].spirv_words = 0;
            cache->entries[i].spirv_bytes = 0;
            cache->entries[i].last_used = 0;
        }
    }
    cache->count = 0;
    cache->total_bytes = 0;
    cache->tick = 0;
}

/* ---- Public (locking) --------------------------------------------------- */

int suda_shader_cache_lookup(suda_shader_cache_t *cache, uint64_t key,
                             uint32_t **spirv_out, size_t *bytes_out)
{
    if (!cache || !spirv_out || !bytes_out)
        return 0;

    cache_lock(cache);
    int hit = 0;
    for (size_t i = 0; i < cache->count; i++) {
        suda_shader_cache_entry_t *e = &cache->entries[i];
        if (!e->valid)
            continue;
        if (e->key == key) {
            e->last_used = ++cache->tick;
            *spirv_out = e->spirv;
            *bytes_out = e->spirv_bytes;
            hit = 1;
            break;
        }
    }
    cache_unlock(cache);
    return hit;
}

int suda_shader_cache_insert(suda_shader_cache_t *cache, uint64_t key,
                             const uint32_t *spirv, size_t words)
{
    if (!cache || !spirv || words == 0)
        return 0;

    size_t bytes = words * sizeof(uint32_t);

    /* Zero-Bloat / Anti-SSD-Wear: a single entry that cannot fit the byte
     * budget is rejected outright. We must never evict the entire cache just
     * to squeeze in one oversized shader. */
    if (bytes > SUDA_SHADER_CACHE_MAX_BYTES)
        return 0;

    cache_lock(cache);

    /* Replace in place if the key already exists. */
    for (size_t i = 0; i < cache->count; i++) {
        suda_shader_cache_entry_t *e = &cache->entries[i];
        if (!e->valid || e->key != key)
            continue;
        uint32_t *copy = malloc(bytes);
        if (!copy) {
            cache_unlock(cache);
            return 0;
        }
        memcpy(copy, spirv, bytes);
        cache->total_bytes -= e->spirv_bytes;
        free(e->spirv);
        e->spirv = copy;
        e->spirv_words = words;
        e->spirv_bytes = bytes;
        e->last_used = ++cache->tick;
        cache->total_bytes += bytes;
        cache_unlock(cache);
        return 1;
    }

    /* Evict LRU entries until the new entry fits both budgets. */
    while ((cache->count >= SUDA_SHADER_CACHE_MAX_ENTRIES ||
            cache->total_bytes + bytes > SUDA_SHADER_CACHE_MAX_BYTES) &&
           cache->count > 0) {
        evict_lru_nolock(cache);
    }

    /* Find a free slot. */
    size_t slot = (size_t)-1;
    for (size_t i = 0; i < SUDA_SHADER_CACHE_MAX_ENTRIES; i++) {
        if (!cache->entries[i].valid) {
            slot = i;
            break;
        }
    }
    if (slot == (size_t)-1) {
        cache_unlock(cache);
        return 0;
    }

    uint32_t *copy = malloc(bytes);
    if (!copy) {
        cache_unlock(cache);
        return 0;
    }
    memcpy(copy, spirv, bytes);

    suda_shader_cache_entry_t *e = &cache->entries[slot];
    e->spirv = copy;
    e->key = key;
    e->spirv_words = words;
    e->spirv_bytes = bytes;
    e->last_used = ++cache->tick;
    e->valid = 1;
    if (slot >= cache->count)
        cache->count = slot + 1;
    cache->total_bytes += bytes;

    cache_unlock(cache);
    return 1;
}

void suda_shader_cache_evict_lru(suda_shader_cache_t *cache)
{
    if (!cache)
        return;
    cache_lock(cache);
    evict_lru_nolock(cache);
    cache_unlock(cache);
}

void suda_shader_cache_reset(suda_shader_cache_t *cache)
{
    if (!cache)
        return;
    cache_lock(cache);
    reset_nolock(cache);
    cache_unlock(cache);
}
