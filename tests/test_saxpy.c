/*
 * test_saxpy.c — End-to-end SAXPY (y = a*x + y) test for SUDA.
 *
 * Exercises a DIFFERENT kernel than vector-add: a scalar float parameter
 * (.param .f32 a), a fused multiply-add, and a bounds check. The device result
 * is verified numerically. Fails loudly on any error.
 *
 * LGPL-3.0-or-later.
 */

#include "suda/driver.h"
#include "suda/runtime.h"
#include "suda/suda.h"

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
    if (sudaInit(0) != SUDA_SUCCESS) {
        fprintf(stderr, "SKIP: sudaInit failed\n");
        return 0;
    }
    int count = 0;
    expect_success(sudaGetDeviceCount(&count), "sudaGetDeviceCount");
    if (count < 1) { suda_shutdown(); return 0; }

    suda_context_t ctx = NULL;
    expect_success(sudaCtxCreate(&ctx, 0, NULL), "sudaCtxCreate");

    const float a = 3.5f;
    size_t bytes = N * sizeof(float);
    void *d_x = NULL, *d_y = NULL;
    expect_success(sudaMemAlloc(&d_x, bytes), "sudaMemAlloc X");
    expect_success(sudaMemAlloc(&d_y, bytes), "sudaMemAlloc Y");

    float *h_x = malloc(bytes);
    float *h_y = malloc(bytes);
    float *h_out = calloc(1, bytes);
    CHECK(h_x && h_y && h_out, "host allocations");
    for (int i = 0; i < N; i++) {
        h_x[i] = (float)(i + 1);
        h_y[i] = (float)(i);
    }

    expect_success(sudaMemcpyHtoD(d_x, h_x, bytes), "sudaMemcpyHtoD X");
    expect_success(sudaMemcpyHtoD(d_y, h_y, bytes), "sudaMemcpyHtoD Y");

    const char *ptx =
        ".version 7.0\n"
        ".target smpx\n"
        ".address_size 64\n"
        "\n"
        ".entry saxpy(\n"
        "    .param .f32 a,\n"
        "    .param .u64 ptr_x,\n"
        "    .param .u64 ptr_y,\n"
        "    .param .u32 n\n"
        ")\n"
        "{\n"
        "    .u32 tid;\n"
        "    .u32 n_reg;\n"
        "    mov.u32 tid, %tid.x;\n"
        "    ld.param.u32 n_reg, [n];\n"
        "    setp.ge.u32 p, tid, n_reg;\n"
        "    @p ret;\n"
        "    ld.global.f32 %f1, [ptr_x + tid*4];\n"
        "    ld.global.f32 %f2, [ptr_y + tid*4];\n"
        "    fma.f32 %f3, %f1, a, %f2;\n"
        "    st.global.f32 [ptr_y + tid*4], %f3;\n"
        "    ret;\n"
        "}\n";

    suda_module_t mod = NULL;
    expect_success(sudaModuleLoadData(&mod, ptx, strlen(ptx)), "sudaModuleLoadData");
    suda_function_t fn = NULL;
    expect_success(sudaModuleGetFunction(&fn, mod, "saxpy"), "sudaModuleGetFunction");

    void *args[] = { &(float){ a }, &d_x, &d_y, &(int){ N } };
    expect_success(sudaLaunchKernel(fn, 1, 1, 1, N, 1, 1, 0, NULL, args, NULL),
                   "sudaLaunchKernel");
    expect_success(sudaCtxSynchronize(), "sudaCtxSynchronize");
    expect_success(sudaMemcpyDtoH(h_out, d_y, bytes), "sudaMemcpyDtoH Y");

    int bad = 0;
    for (int i = 0; i < N; i++) {
        float want = a * h_x[i] + h_y[i];
        if (fabsf(h_out[i] - want) > 1e-4f) {
            if (bad < 5)
                fprintf(stderr, "  mismatch at %d: got %f want %f\n", i,
                        h_out[i], want);
            bad++;
        }
    }
    CHECK(bad == 0, "SAXPY produced correct results on device");
    printf("SAXPY: %d/%d elements correct (a=%f, N=%d)\n", N - bad, N, a, N);

    sudaModuleUnload(mod);
    sudaMemFree(d_y);
    sudaMemFree(d_x);
    sudaCtxDestroy(ctx);
    suda_shutdown();
    free(h_x);
    free(h_y);
    free(h_out);

    if (failures) {
        fprintf(stderr, "\n%d SAXPY test(s) FAILED\n", failures);
        return 1;
    }
    printf("SAXPY test PASSED\n");
    return 0;
}
