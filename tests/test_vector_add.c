/*
 * test_vector_add.c — End-to-end Vector Add test for SUDA.
 *
 * Exercises the full PTX -> SPIR-V -> Vulkan compute pipeline through the
 * clean-room driver API shims and verifies the numeric result on the device.
 * Fails loudly on any error.
 *
 * LGPL-3.0-or-later.
 */

#include "suda/driver.h"
#include "suda/runtime.h"
#include "suda/suda.h"
#include "suda/ptx2spv.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N 256

static int failures = 0;

#define CHECK(cond, msg)                                              \
    do {                                                              \
        if (!(cond)) {                                                \
            fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__);   \
            failures++;                                               \
        }                                                             \
    } while (0)

static void expect_success(suda_result_t r, const char *what)
{
    if (r != SUDA_SUCCESS) {
        fprintf(stderr, "FAIL: %s returned %d (%s)\n", what, (int)r,
                sudaGetErrorName(r));
        failures++;
    }
}

int main(void)
{
    suda_result_t r = sudaInit(0);
    if (r != SUDA_SUCCESS) {
        fprintf(stderr, "SKIP: sudaInit failed (%d)\n", (int)r);
        return 0;
    }

    int count = 0;
    expect_success(sudaGetDeviceCount(&count), "sudaGetDeviceCount");
    if (count < 1) {
        fprintf(stderr, "SKIP: no Vulkan compute devices\n");
        suda_shutdown();
        return 0;
    }

    suda_device_prop_t prop;
    memset(&prop, 0, sizeof(prop));
    expect_success(sudaDeviceGetProperties(&prop, 0), "sudaDeviceGetProperties");
    printf("Device 0: %s\n", prop.name);

    suda_context_t ctx = NULL;
    expect_success(sudaCtxCreate(&ctx, 0, NULL), "sudaCtxCreate");

    size_t bytes = N * sizeof(float);
    void *d_a = NULL, *d_b = NULL, *d_c = NULL;
    expect_success(sudaMemAlloc(&d_a, bytes), "sudaMemAlloc A");
    expect_success(sudaMemAlloc(&d_b, bytes), "sudaMemAlloc B");
    expect_success(sudaMemAlloc(&d_c, bytes), "sudaMemAlloc C");

    float *h_a = malloc(bytes);
    float *h_b = malloc(bytes);
    float *h_c = calloc(1, bytes);
    CHECK(h_a && h_b && h_c, "host allocations");
    for (int i = 0; i < N; i++) {
        h_a[i] = (float)i;
        h_b[i] = (float)(2 * i + 1);
    }

    expect_success(sudaMemcpyHtoD(d_a, h_a, bytes), "sudaMemcpyHtoD A");
    expect_success(sudaMemcpyHtoD(d_b, h_b, bytes), "sudaMemcpyHtoD B");

    /* Thread index is %tid.x; launch a single workgroup of N threads. */
    const char *ptx =
        ".version 7.0\n"
        ".target smpx\n"
        ".address_size 64\n"
        "\n"
        ".entry vector_add(\n"
        "    .param .u64 ptr_a,\n"
        "    .param .u64 ptr_b,\n"
        "    .param .u64 ptr_c,\n"
        "    .param .u32 n\n"
        ")\n"
        "{\n"
        "    .u32 tid;\n"
        "    .u32 n_reg;\n"
        "    mov.u32 tid, %tid.x;\n"
        "    ld.param.u32 n_reg, [n];\n"
        "    setp.ge.u32 p, tid, n_reg;\n"
        "    @p ret;\n"
        "    ld.global.f32 %f1, [ptr_a + tid*4];\n"
        "    ld.global.f32 %f2, [ptr_b + tid*4];\n"
        "    add.f32 %f3, %f1, %f2;\n"
        "    st.global.f32 [ptr_c + tid*4], %f3;\n"
        "    ret;\n"
        "}\n";

    suda_module_t mod = NULL;
    expect_success(sudaModuleLoadData(&mod, ptx, strlen(ptx)), "sudaModuleLoadData");

    suda_function_t fn = NULL;
    expect_success(sudaModuleGetFunction(&fn, mod, "vector_add"),
                   "sudaModuleGetFunction");

    void *args[] = { &d_a, &d_b, &d_c, &(int){ N } };
    expect_success(sudaLaunchKernel(fn, 1, 1, 1, N, 1, 1, 0, NULL, args, NULL),
                   "sudaLaunchKernel");
    expect_success(sudaCtxSynchronize(), "sudaCtxSynchronize");

    expect_success(sudaMemcpyDtoH(h_c, d_c, bytes), "sudaMemcpyDtoH C");

    int bad = 0;
    for (int i = 0; i < N; i++) {
        float want = h_a[i] + h_b[i];
        if (fabsf(h_c[i] - want) > 1e-5f) {
            if (bad < 5)
                fprintf(stderr, "  mismatch at %d: got %f want %f\n", i,
                        h_c[i], want);
            bad++;
        }
    }
    CHECK(bad == 0, "vector add produced correct results on device");
    printf("Vector Add: %d/%d elements correct (N=%d)\n", N - bad, N, N);

    sudaModuleUnload(mod);
    sudaMemFree(d_c);
    sudaMemFree(d_b);
    sudaMemFree(d_a);
    sudaCtxDestroy(ctx);
    suda_shutdown();
    free(h_a);
    free(h_b);
    free(h_c);

    if (failures) {
        fprintf(stderr, "\n%d test(s) FAILED\n", failures);
        return 1;
    }
    printf("All Vector Add tests PASSED\n");
    return 0;
}
