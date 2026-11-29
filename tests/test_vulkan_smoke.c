/*
 * test_vulkan_smoke.c — Vulkan device-enumeration smoke test.
 *
 * Verifies that suda can enumerate Vulkan compute devices and report their
 * properties through the clean-room driver API. Fails loudly on any error.
 *
 * LGPL-3.0-or-later.
 */

#include "suda/driver.h"
#include "suda/runtime.h"
#include "suda/suda.h"

#include <stdio.h>
#include <string.h>

#define MAX_FAILURES 64

static int failures = 0;

#define CHECK(cond, msg)                                              \
    do {                                                              \
        if (!(cond)) {                                                \
            fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__);   \
            if (++failures > MAX_FAILURES) return 1;                  \
        }                                                             \
    } while (0)

int main(void)
{
    suda_result_t r;

    r = sudaInit(0);
    if (r != SUDA_SUCCESS) {
        fprintf(stderr, "SKIP: sudaInit failed (%d) — Vulkan ICD likely unavailable\n",
                (int)r);
        printf("Vulkan smoke test SKIPPED (no Vulkan ICD).\n");
        return 0;
    }

    int count = -1;
    r = sudaGetDeviceCount(&count);
    if (r != SUDA_SUCCESS || count < 1) {
        fprintf(stderr, "SKIP: no Vulkan compute devices found (count=%d)\n", count);
        printf("Vulkan smoke test SKIPPED (no Vulkan compute devices).\n");
        suda_shutdown();
        return 0;
    }
    CHECK(r == SUDA_SUCCESS, "sudaGetDeviceCount must succeed");
    CHECK(count >= 1, "at least one Vulkan compute device expected");

    printf("Found %d Vulkan compute device(s)\n", count);

    for (int i = 0; i < count; i++) {
        suda_device_t dev = NULL;
        r = sudaDeviceGet(&dev, i);
        CHECK(r == SUDA_SUCCESS, "sudaDeviceGet must succeed");
        CHECK(dev != NULL, "device handle must be non-null");

        suda_device_prop_t prop;
        memset(&prop, 0, sizeof(prop));
        r = sudaDeviceGetProperties(&prop, dev);
        CHECK(r == SUDA_SUCCESS, "sudaDeviceGetProperties must succeed");

        char name[256];
        memset(name, 0, sizeof(name));
        r = sudaDeviceGetName(name, sizeof(name), dev);
        CHECK(r == SUDA_SUCCESS, "sudaDeviceGetName must succeed");
        CHECK(name[0] != '\0', "device name must be non-empty");

        char uuid[128];
        memset(uuid, 0, sizeof(uuid));
        r = sudaDeviceGetUuid(uuid, sizeof(uuid), dev);
        /* GetUuid returns NOT_READY in the stub — that's acceptable. */
        if (r == SUDA_SUCCESS)
            CHECK(uuid[0] != '\0', "uuid must be non-empty if available");

        printf("  Device %d: %s\n"
               "    total_global_mem=%zu bytes\n"
               "    compute capability=%d.%d\n"
               "    max_threads_per_block=%d\n"
               "    warp_size=%d\n"
               "    integrated=%d\n",
               i, prop.name, prop.total_global_mem, prop.major, prop.minor,
               prop.max_threads_per_block, prop.warp_size, prop.integrated);
    }

    /* ---- Context creation smoke test ---- */
    suda_device_t dev0 = NULL;
    r = sudaDeviceGet(&dev0, 0);
    CHECK(r == SUDA_SUCCESS, "sudaDeviceGet(0) must succeed");

    suda_context_t ctx = NULL;
    r = sudaCtxCreate(&ctx, 0, dev0);
    CHECK(r == SUDA_SUCCESS, "sudaCtxCreate must succeed");
    CHECK(ctx != NULL, "context must be non-null");

    suda_context_t cur = NULL;
    r = sudaCtxGetCurrent(&cur);
    CHECK(r == SUDA_SUCCESS || r == SUDA_ERROR_INVALID_CONTEXT,
          "sudaCtxGetCurrent must not error unexpectedly");

    r = sudaCtxPushCurrent(ctx);
    CHECK(r == SUDA_SUCCESS, "sudaCtxPushCurrent must succeed");

    r = sudaCtxGetCurrent(&cur);
    CHECK(r == SUDA_SUCCESS, "sudaCtxGetCurrent must succeed after push");
    CHECK(cur == ctx, "current context must match pushed context");

    r = sudaCtxPopCurrent(&cur);
    CHECK(r == SUDA_SUCCESS, "sudaCtxPopCurrent must succeed");

    r = sudaCtxSynchronize();
    CHECK(r == SUDA_SUCCESS, "sudaCtxSynchronize must succeed");

    r = sudaCtxDestroy(ctx);
    CHECK(r == SUDA_SUCCESS, "sudaCtxDestroy must succeed");

    suda_shutdown();

    if (failures) {
        fprintf(stderr, "\n%d smoke test(s) FAILED\n", failures);
        return 1;
    }
    printf("\nVulkan device-enumeration smoke test PASSED\n");
    return 0;
}
