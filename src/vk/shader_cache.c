/*
 * suda/vk/shader_cache.c — Bounded in-memory shader cache (ring buffer).
 *
 * Caches compiled SPIR-V shaders keyed by a hash of the PTX/SPIR-V source.
 * Bounded in-memory by default: never dumps gigabytes of JIT cache to disk,
 * satisfying the Zero-Bloat & Anti-SSD-Wear rule.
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

/* Look up a shader cache entry by key. Returns 1 on hit, 0 on miss. */
int suda_shader_cache_lookup(suda_shader_cache_t *cache, uint64_t key,
                             uint32_t **spirv_out, size_t *bytes_out)
{
    if (!cache || !spirv_out || !bytes_out)
        return 0;

    for (size_t i = 0; i < cache->count; i++) {
        suda_shader_cache_entry_t *e = &cache->entries[i];
        if (!e->valid)
            continue;
        if (e->key == key) {
            e->last_used = ++cache->tick;
            *spirv_out = e->spirv;
            *bytes_out = e->spirv_bytes;
            return 1;
        }
    }
    return 0;
}

/* Insert or replace an entry. Evicts LRU when full or over byte budget. */
void suda_shader_cache_insert(suda_shader_cache_t *cache, uint64_t key,
                              const uint32_t *spirv, size_t words)
{
    if (!cache || !spirv || words == 0)
        return;

    size_t bytes = words * sizeof(uint32_t);

    /* Check if key already exists — replace in place. */
    for (size_t i = 0; i < cache->count; i++) {
        suda_shader_cache_entry_t *e = &cache->entries[i];
        if (!e->valid)
            continue;
        if (e->key == key) {
            free(e->spirv);
            e->spirv = malloc(bytes);
            if (!e->spirv)
                return;
            memcpy(e->spirv, spirv, bytes);
            e->spirv_words = words;
            e->spirv_bytes = bytes;
            e->last_used = ++cache->tick;
            return;
        }
    }

    /* Evict LRU entries while over budget. */
    while (cache->count >= SUDA_SHADER_CACHE_MAX_ENTRIES ||
           cache->total_bytes + bytes > SUDA_SHADER_CACHE_MAX_BYTES) {
        suda_shader_cache_evict_lru(cache);
        if (cache->count == 0)
            break;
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
        /* All slots valid; evict LRU and reuse that slot. */
        suda_shader_cache_evict_lru(cache);
        for (size_t i = 0; i < SUDA_SHADER_CACHE_MAX_ENTRIES; i++) {
            if (!cache->entries[i].valid) {
                slot = i;
                break;
            }
        }
        if (slot == (size_t)-1)
            return; /* cannot insert */
    }

    suda_shader_cache_entry_t *e = &cache->entries[slot];
    e->spirv = malloc(bytes);
    if (!e->spirv)
        return;
    memcpy(e->spirv, spirv, bytes);
    e->key = key;
    e->spirv_words = words;
    e->spirv_bytes = bytes;
    e->last_used = ++cache->tick;
    e->valid = 1;
    if (slot >= cache->count)
        cache->count = slot + 1;
    cache->total_bytes += bytes;
}

/* Evict the least-recently-used entry. */
void suda_shader_cache_evict_lru(suda_shader_cache_t *cache)
{
    if (!cache || cache->count == 0)
        return;

    size_t lru = (size_t)-1;
    uint64_t oldest = UINT64_MAX;
    size_t freed_bytes = 0;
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

    freed_bytes = cache->entries[lru].spirv_bytes;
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
    /* Compact count. */
    while (cache->count > 0 && !cache->entries[cache->count - 1].valid)
        cache->count--;
}

/* Reset / clear the entire cache. */
void suda_shader_cache_reset(suda_shader_cache_t *cache)
{
    if (!cache)
        return;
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
