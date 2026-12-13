/*
 * test_shared_reduction.c — End-to-end shared-memory reduction test for SUDA.
 *
 * Exercises a genuinely different class of kernel: workgroup shared memory
 * (.shared), barriers (bar.sync), predicated parallel tree reduction, and a
 * final single-thread store. The device result is verified numerically.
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

#define BLOCK_SIZE 256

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

/* Build the tree-reduction PTX: log2(BLOCK_SIZE) predicated halving steps. */
static void build_ptx(char *buf, size_t cap)
{
    size_t n = 0;
    n += (size_t)snprintf(buf + n, cap - n,
        ".version 7.0\n"
        ".target smpx\n"
        ".address_size 64\n"
        "\n"
        ".shared .f32 smem[%d];\n"
        "\n"
        ".entry shared_reduction(\n"
        "    .param .u64 ptr_input,\n"
        "    .param .u64 ptr_output\n"
        ")\n"
        "{\n"
        "    .u32 lid;\n"
        "    mov.u32 lid, %%tid.x;\n"
        "    ld.global.f32 %%f0, [ptr_input + lid*4];\n"
        "    st.shared.f32 [smem + lid*4], %%f0;\n"
        "    bar.sync;\n", BLOCK_SIZE);

    for (int off = BLOCK_SIZE / 2; off >= 1; off >>= 1) {
        n += (size_t)snprintf(buf + n, cap - n,
            "    setp.lt.u32 p, lid, %d;\n"
            "    @p ld.shared.f32 %%f1, [smem + lid*4];\n"
            "    @p ld.shared.f32 %%f2, [smem + (lid+%d)*4];\n"
            "    @p add.f32 %%f3, %%f1, %%f2;\n"
            "    @p st.shared.f32 [smem + lid*4], %%f3;\n"
            "    bar.sync;\n", off, off);
    }

    n += (size_t)snprintf(buf + n, cap - n,
        "    setp.eq.u32 p, lid, 0;\n"
        "    @p ld.shared.f32 %%f9, [smem];\n"
        "    @p st.global.f32 [ptr_output], %%f9;\n"
        "    ret;\n"
        "}\n");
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

    size_t bytes = BLOCK_SIZE * sizeof(float);
    void *d_in = NULL, *d_out = NULL;
    expect_success(sudaMemAlloc(&d_in, bytes), "sudaMemAlloc input");
    expect_success(sudaMemAlloc(&d_out, sizeof(float)), "sudaMemAlloc output");

    float *h_in = malloc(bytes);
    float h_out = 0.0f;
    CHECK(h_in != NULL, "host allocation");
    double want = 0.0;
    for (int i = 0; i < BLOCK_SIZE; i++) {
        h_in[i] = (float)(i + 1);
        want += h_in[i];
    }

    expect_success(sudaMemcpyHtoD(d_in, h_in, bytes), "sudaMemcpyHtoD input");

    char ptx[8192];
    build_ptx(ptx, sizeof(ptx));

    suda_module_t mod = NULL;
    expect_success(sudaModuleLoadData(&mod, ptx, strlen(ptx)), "sudaModuleLoadData");
    suda_function_t fn = NULL;
    expect_success(sudaModuleGetFunction(&fn, mod, "shared_reduction"),
                   "sudaModuleGetFunction");

    void *args[] = { &d_in, &d_out };
    expect_success(sudaLaunchKernel(fn, 1, 1, 1, BLOCK_SIZE, 1, 1, 0, NULL,
                                    args, NULL),
                   "sudaLaunchKernel");
    expect_success(sudaCtxSynchronize(), "sudaCtxSynchronize");
    expect_success(sudaMemcpyDtoH(&h_out, d_out, sizeof(float)),
                   "sudaMemcpyDtoH output");

    CHECK(fabs((double)h_out - want) < 1e-2,
          "shared reduction sum matches host");
    printf("Shared Reduction: got %f want %f (BLOCK_SIZE=%d)\n",
           (double)h_out, want, BLOCK_SIZE);

    sudaModuleUnload(mod);
    sudaMemFree(d_out);
    sudaMemFree(d_in);
    sudaCtxDestroy(ctx);
    suda_shutdown();
    free(h_in);

    if (failures) {
        fprintf(stderr, "\n%d Shared Reduction test(s) FAILED\n", failures);
        return 1;
    }
    printf("Shared Reduction test PASSED\n");
    return 0;
}
