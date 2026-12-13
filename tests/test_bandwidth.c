/*
 * test_bandwidth.c — memory-bandwidth stress + bounded shader-cache stress.
 *
 * Part 1: allocate 16 MiB and 32 MiB buffers, run repeated
 *         H2D -> scale kernel -> D2H round-trips, verify every element, and
 *         print measured GB/s.
 * Part 2: hammer the bounded in-memory shader cache with many large inserts
 *         and assert it never exceeds SUDA_SHADER_CACHE_MAX_BYTES /
 *         SUDA_SHADER_CACHE_MAX_ENTRIES, that its byte accounting is exact
 *         (zero leaks), and that an oversized shader is rejected.
 *
 * LGPL-3.0-or-later.
 */

#include "suda/driver.h"
#include "suda/runtime.h"
#include "suda/suda.h"
#include "suda/internal.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const char *k_scale =
    ".version 9.0\n"
    ".target sm_75\n"
    ".address_size 64\n"
    ".visible .entry scale(\n"
    "    .param .u64 scale_param_0,\n"
    "    .param .u64 scale_param_1,\n"
    "    .param .u32 scale_param_2\n"
    ")\n"
    "{\n"
    "    .reg .pred %p<4>;\n"
    "    .reg .f32 %f<8>;\n"
    "    .reg .b32 %r<12>;\n"
    "    .reg .b64 %rd<8>;\n"
    "    ld.param.u64 %rd1, [scale_param_0];\n"
    "    ld.param.u64 %rd2, [scale_param_1];\n"
    "    ld.param.u32 %r1, [scale_param_2];\n"
    "    mov.u32 %r2, %ctaid.x;\n"
    "    mov.u32 %r3, %ntid.x;\n"
    "    mov.u32 %r4, %tid.x;\n"
    "    mad.lo.s32 %r5, %r2, %r3, %r4;\n"
    "    setp.ge.s32 %p1, %r5, %r1;\n"
    "    @%p1 bra $L_END;\n"
    "    cvta.to.global.u64 %rd3, %rd1;\n"
    "    cvta.to.global.u64 %rd4, %rd2;\n"
    "    mul.wide.s32 %rd5, %r5, 4;\n"
    "    add.s64 %rd3, %rd3, %rd5;\n"
    "    add.s64 %rd4, %rd4, %rd5;\n"
    "    ld.global.f32 %f1, [%rd3];\n"
    "    add.f32 %f2, %f1, %f1;\n"
    "    st.global.f32 [%rd4], %f2;\n"
    "$L_END:\n"
    "    ret;\n"
    "}\n";

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int run_bandwidth(suda_function_t fn, size_t bytes, const char *label)
{
    const int BLOCK = 256;
    size_t n = bytes / sizeof(float);
    int grid = (int)((n + BLOCK - 1) / BLOCK);
    float *x = malloc(bytes), *y = malloc(bytes);
    if (!x || !y) { free(x); free(y); return 1; }
    for (size_t i = 0; i < n; i++) { x[i] = (float)((i % 1000) + 1) * 0.001f; y[i] = -1.0f; }

    void *dx = NULL, *dy = NULL;
    if (sudaMemAlloc(&dx, bytes) != SUDA_SUCCESS ||
        sudaMemAlloc(&dy, bytes) != SUDA_SUCCESS) {
        fprintf(stderr, "FAIL: %s sudaMemAlloc\n", label);
        free(x); free(y); return 1;
    }

    int iters = 5, bad = 0;
    double t0 = now_s();
    for (int it = 0; it < iters; it++) {
        sudaMemcpyHtoD(dx, x, bytes);
        void *args[] = { &dx, &dy, (void *)&n };
        sudaLaunchKernel(fn, grid, 1, 1, BLOCK, 1, 1, 0, NULL, args, NULL);
        sudaCtxSynchronize();
        sudaMemcpyDtoH(y, dy, bytes);
        for (size_t i = 0; i < n; i++)
            if (y[i] != x[i] * 2.0f) { if (bad < 5) fprintf(stderr, "  %s[%zu] %f != %f\n", label, i, y[i], x[i]*2.0f); bad++; break; }
    }
    double dt = now_s() - t0;
    double gb = (double)bytes * 2.0 * iters / (dt * 1e9);
    printf("%s: %.1f MiB x %d iters, %.3f s, %.2f GB/s (H2D+kernel+D2H), %s\n",
           label, (double)bytes / (1024.0 * 1024.0), iters, dt, gb,
           bad ? "CORRUPT" : "integrity OK");

    sudaMemFree(dx); sudaMemFree(dy);
    free(x); free(y);
    return bad ? 1 : 0;
}

static int run_cache_stress(void)
{
    suda_shader_cache_t *c = malloc(sizeof(*c));
    if (!c) return 1;
    suda_shader_cache_init(c);

    int failures = 0;
    size_t peak = 0;

    /* 512 KiB entries: the byte budget (16 MiB) binds at 32 entries, below the
     * 64-entry cap, so inserts beyond that force byte-driven LRU eviction. */
    const size_t words = (512 * 1024) / 4;
    uint32_t *buf = malloc(words * sizeof(uint32_t));
    for (size_t i = 0; i < words; i++) buf[i] = (uint32_t)i;
    for (uint64_t k = 0; k < 50; k++) {
        int cached = suda_shader_cache_insert(c, 0xABCD0000u + k, buf, words);
        if (!cached) { fprintf(stderr, "FAIL: cache insert %llu rejected\n", (unsigned long long)k); failures++; }
        if (c->total_bytes > SUDA_SHADER_CACHE_MAX_BYTES) {
            fprintf(stderr, "FAIL: cache over budget %zu > %d\n", c->total_bytes, SUDA_SHADER_CACHE_MAX_BYTES);
            failures++;
        }
        if (c->count > SUDA_SHADER_CACHE_MAX_ENTRIES) {
            fprintf(stderr, "FAIL: cache over entries %zu > %d\n", c->count, SUDA_SHADER_CACHE_MAX_ENTRIES);
            failures++;
        }
        if (c->total_bytes > peak) peak = c->total_bytes;
    }
    free(buf);

    /* Accounting must be exact: tracked bytes == sum of live entries. */
    size_t sum = 0, live = 0;
    for (int i = 0; i < SUDA_SHADER_CACHE_MAX_ENTRIES; i++)
        if (c->entries[i].valid) { sum += c->entries[i].spirv_bytes; live++; }
    if (sum != c->total_bytes) {
        fprintf(stderr, "FAIL: cache accounting %zu != %zu\n", sum, c->total_bytes);
        failures++;
    }
    if (live != c->count) {
        fprintf(stderr, "FAIL: cache count %zu != live %zu\n", c->count, live);
        failures++;
    }

    /* The newest key must be resident; the oldest must have been evicted. */
    uint32_t *out = NULL; size_t ob = 0;
    if (!suda_shader_cache_lookup(c, 0xABCD0000u + 49, &out, &ob)) {
        fprintf(stderr, "FAIL: newest key missing\n"); failures++;
    }
    if (suda_shader_cache_lookup(c, 0xABCD0000u + 0, &out, &ob)) {
        fprintf(stderr, "FAIL: oldest key should be evicted\n"); failures++;
    }

    /* Entry-count budget: 4-byte entries, > 64 inserts must evict by count. */
    uint32_t tiny = 0xDEADBEEF;
    for (uint64_t k = 0; k < 100; k++)
        suda_shader_cache_insert(c, 0x11110000u + k, &tiny, 1);
    if (c->count > SUDA_SHADER_CACHE_MAX_ENTRIES) {
        fprintf(stderr, "FAIL: entry cap exceeded %zu\n", c->count); failures++;
    }

    /* An oversized shader must be rejected without disturbing the cache. */
    size_t before = c->total_bytes;
    size_t big_words = SUDA_SHADER_CACHE_MAX_BYTES / 4 + 1;
    uint32_t *big = malloc(big_words * sizeof(uint32_t));
    int rc = suda_shader_cache_insert(c, 0x99990000u, big, big_words);
    free(big);
    if (rc != 0 || c->total_bytes != before) {
        fprintf(stderr, "FAIL: oversized shader not rejected\n"); failures++;
    }

    suda_shader_cache_reset(c);
    if (c->total_bytes != 0 || c->count != 0) {
        fprintf(stderr, "FAIL: reset left %zu bytes / %zu entries\n", c->total_bytes, c->count);
        failures++;
    }
    suda_shader_cache_destroy(c);
    free(c);

    printf("shader cache: peak %.1f MiB <= %.1f MiB, 50 large + 100 tiny inserts, 0 leaks\n",
           (double)peak / (1024.0 * 1024.0),
           (double)SUDA_SHADER_CACHE_MAX_BYTES / (1024.0 * 1024.0));
    return failures;
}

int main(void)
{
    if (sudaInit(0) != SUDA_SUCCESS) { return 0; }
    int count = 0;
    sudaGetDeviceCount(&count);
    if (count < 1) { suda_shutdown(); return 0; }

    suda_context_t ctx = NULL;
    if (sudaCtxCreate(&ctx, 0, NULL) != SUDA_SUCCESS) {
        fprintf(stderr, "FAIL: sudaCtxCreate\n");
        suda_shutdown();
        return 1;
    }

    int failures = 0;
    suda_module_t mod = NULL;
    suda_function_t fn = NULL;
    if (sudaModuleLoadData(&mod, k_scale, strlen(k_scale)) != SUDA_SUCCESS ||
        sudaModuleGetFunction(&fn, mod, "scale") != SUDA_SUCCESS) {
        fprintf(stderr, "FAIL: scale module\n");
        failures++;
    } else {
        failures += run_bandwidth(fn, 16u * 1024u * 1024u, "16MiB");
        failures += run_bandwidth(fn, 32u * 1024u * 1024u, "32MiB");
    }
    sudaModuleUnload(mod);

    failures += run_cache_stress();

    sudaCtxDestroy(ctx);
    suda_shutdown();
    if (failures) {
        fprintf(stderr, "\n%d bandwidth/cache check(s) FAILED\n", failures);
        return 1;
    }
    printf("Bandwidth + shader-cache test PASSED\n");
    return 0;
}
