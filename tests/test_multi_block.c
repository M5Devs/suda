/*
 * test_multi_block.c — Multi-block 2D dispatch test for SUDA.
 *
 * Exercises real SPIR-V builtins across a 2D grid: %ctaid.x/%ctaid.y
 * (WorkgroupId), %nctaid.x (NumWorkgroups), %ntid.x (WorkgroupSize) and
 * %tid.x (LocalInvocationId), plus integer index arithmetic (mad.lo.s32).
 * N = 4096 elements spread across 8 blocks of 512 threads (>1024 total).
 * Every element is checked numerically against a host reference.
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

#define N            4096
#define BLOCK_THREADS 512
#define GRID_X        4
#define GRID_Y        2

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
        h_a[i] = (float)(i % 97) * 0.5f;
        h_b[i] = (float)(i % 31) * 1.25f;
    }

    expect_success(sudaMemcpyHtoD(d_a, h_a, bytes), "sudaMemcpyHtoD A");
    expect_success(sudaMemcpyHtoD(d_b, h_b, bytes), "sudaMemcpyHtoD B");

    /* Global index from a 2D grid: cta_lin = ctaid.y*nctaid.x + ctaid.x,
     * gid = cta_lin*ntid.x + tid.x. */
    const char *ptx =
        ".version 7.0\n"
        ".target smpx\n"
        ".address_size 64\n"
        "\n"
        ".entry multi_block(\n"
        "    .param .u64 ptr_a,\n"
        "    .param .u64 ptr_b,\n"
        "    .param .u64 ptr_c,\n"
        "    .param .u32 n\n"
        ")\n"
        "{\n"
        "    .u32 tid;\n"
        "    .u32 cx;\n"
        "    .u32 cy;\n"
        "    .u32 nx;\n"
        "    .u32 ntid;\n"
        "    .u32 n_reg;\n"
        "    .u32 cta_lin;\n"
        "    .u32 gid;\n"
        "    mov.u32 tid, %tid.x;\n"
        "    mov.u32 cx, %ctaid.x;\n"
        "    mov.u32 cy, %ctaid.y;\n"
        "    mov.u32 nx, %nctaid.x;\n"
        "    mov.u32 ntid, %ntid.x;\n"
        "    ld.param.u32 n_reg, [n];\n"
        "    mad.lo.s32 cta_lin, cy, nx, cx;\n"
        "    mad.lo.s32 gid, cta_lin, ntid, tid;\n"
        "    setp.ge.u32 p, gid, n_reg;\n"
        "    @p ret;\n"
        "    ld.global.f32 %f1, [ptr_a + gid*4];\n"
        "    ld.global.f32 %f2, [ptr_b + gid*4];\n"
        "    add.f32 %f3, %f1, %f2;\n"
        "    st.global.f32 [ptr_c + gid*4], %f3;\n"
        "    ret;\n"
        "}\n";

    suda_module_t mod = NULL;
    expect_success(sudaModuleLoadData(&mod, ptx, strlen(ptx)), "sudaModuleLoadData");
    suda_function_t fn = NULL;
    expect_success(sudaModuleGetFunction(&fn, mod, "multi_block"),
                   "sudaModuleGetFunction");

    void *args[] = { &d_a, &d_b, &d_c, &(int){ N } };
    expect_success(sudaLaunchKernel(fn, GRID_X, GRID_Y, 1, BLOCK_THREADS, 1, 1,
                                    0, NULL, args, NULL),
                   "sudaLaunchKernel");
    expect_success(sudaCtxSynchronize(), "sudaCtxSynchronize");
    expect_success(sudaMemcpyDtoH(h_c, d_c, bytes), "sudaMemcpyDtoH C");

    int bad = 0;
    for (int i = 0; i < N; i++) {
        float want = h_a[i] + h_b[i];
        if (fabsf(h_c[i] - want) > 1e-4f) {
            if (bad < 5)
                fprintf(stderr, "  mismatch at %d: got %f want %f\n", i,
                        h_c[i], want);
            bad++;
        }
    }
    CHECK(bad == 0, "multi-block 2D dispatch produced correct results");
    printf("Multi-block 2D: %d/%d elements correct (grid=%dx%d, block=%d)\n",
           N - bad, N, GRID_X, GRID_Y, BLOCK_THREADS);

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
        fprintf(stderr, "\n%d Multi-block test(s) FAILED\n", failures);
        return 1;
    }
    printf("Multi-block test PASSED\n");
    return 0;
}
