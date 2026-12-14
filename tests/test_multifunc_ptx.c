/*
 * test_multifunc_ptx.c — Multi-kernel PTX module support for SUDA.
 *
 * A single PTX module declares three distinct `.entry` kernels:
 *   - vec_add:       c[i] = a[i] + b[i]
 *   - saxpy:         y[i] = 2.0*x[i] + y[i]   (immediate alpha)
 *   - shared_reduce: out = sum(in) via .shared + bar.sync tree reduction
 *
 * The module is loaded once; each kernel is resolved by name and launched
 * sequentially on Vulkan. This locks in that registers, labels, `.shared`
 * variables and parameters are not corrupted across entries.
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

/* Build one PTX module containing three kernels plus a module-level
 * .shared array used only by shared_reduce. */
static void build_module(char *buf, size_t cap)
{
    size_t n = 0;
    n += (size_t)snprintf(buf + n, cap - n,
        ".version 7.0\n"
        ".target smpx\n"
        ".address_size 64\n"
        "\n"
        ".shared .f32 smem[%d];\n"
        "\n"
        ".entry vec_add(\n"
        "    .param .u64 pa,\n"
        "    .param .u64 pb,\n"
        "    .param .u64 pc\n"
        ")\n"
        "{\n"
        "    .u32 i;\n"
        "    .f32 fa, fb, fc;\n"
        "    mov.u32 i, %%tid.x;\n"
        "    ld.global.f32 fa, [pa + i*4];\n"
        "    ld.global.f32 fb, [pb + i*4];\n"
        "    add.f32 fc, fa, fb;\n"
        "    st.global.f32 [pc + i*4], fc;\n"
        "    ret;\n"
        "}\n"
        "\n"
        ".entry saxpy(\n"
        "    .param .u64 px,\n"
        "    .param .u64 py\n"
        ")\n"
        "{\n"
        "    .u32 i;\n"
        "    .f32 fx, fy, fr;\n"
        "    mov.u32 i, %%tid.x;\n"
        "    ld.global.f32 fx, [px + i*4];\n"
        "    ld.global.f32 fy, [py + i*4];\n"
        "    fma.rn.f32 fr, fx, 0f40000000, fy;\n"
        "    st.global.f32 [py + i*4], fr;\n"
        "    ret;\n"
        "}\n"
        "\n"
        ".entry shared_reduce(\n"
        "    .param .u64 pin,\n"
        "    .param .u64 pout\n"
        ")\n"
        "{\n"
        "    .u32 lid;\n"
        "    mov.u32 lid, %%tid.x;\n"
        "    ld.global.f32 %%f0, [pin + lid*4];\n"
        "    st.shared.f32 [smem + lid*4], %%f0;\n"
        "    bar.sync;\n", N);

    for (int off = N / 2; off >= 1; off >>= 1) {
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
        "    @p st.global.f32 [pout], %%f9;\n"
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

    size_t bytes = N * sizeof(float);
    void *d_a = NULL, *d_b = NULL, *d_c = NULL;
    void *d_x = NULL, *d_y = NULL, *d_in = NULL, *d_out = NULL;
    expect_success(sudaMemAlloc(&d_a, bytes), "sudaMemAlloc a");
    expect_success(sudaMemAlloc(&d_b, bytes), "sudaMemAlloc b");
    expect_success(sudaMemAlloc(&d_c, bytes), "sudaMemAlloc c");
    expect_success(sudaMemAlloc(&d_x, bytes), "sudaMemAlloc x");
    expect_success(sudaMemAlloc(&d_y, bytes), "sudaMemAlloc y");
    expect_success(sudaMemAlloc(&d_in, bytes), "sudaMemAlloc in");
    expect_success(sudaMemAlloc(&d_out, sizeof(float)), "sudaMemAlloc out");

    float *a = malloc(bytes), *b = malloc(bytes);
    float *x = malloc(bytes), *y = malloc(bytes), *in = malloc(bytes);
    float cgot[N], ygot[N];
    float outgot = 0.0f;
    CHECK(a && b && x && y && in, "host allocation");

    double want_sum = 0.0;
    for (int i = 0; i < N; i++) {
        a[i] = (float)(i + 1) * 0.5f;
        b[i] = (float)(N - i) * 0.25f;
        x[i] = (float)(i) * 0.125f;
        y[i] = (float)(i + 2) * 0.75f;
        in[i] = (float)(i + 1);
        want_sum += in[i];
    }

    expect_success(sudaMemcpyHtoD(d_a, a, bytes), "sudaMemcpyHtoD a");
    expect_success(sudaMemcpyHtoD(d_b, b, bytes), "sudaMemcpyHtoD b");
    expect_success(sudaMemcpyHtoD(d_x, x, bytes), "sudaMemcpyHtoD x");
    expect_success(sudaMemcpyHtoD(d_y, y, bytes), "sudaMemcpyHtoD y");
    expect_success(sudaMemcpyHtoD(d_in, in, bytes), "sudaMemcpyHtoD in");

    char ptx[16384];
    build_module(ptx, sizeof(ptx));

    /* Load the single multi-kernel module ONCE. */
    suda_module_t mod = NULL;
    expect_success(sudaModuleLoadData(&mod, ptx, strlen(ptx)),
                   "sudaModuleLoadData (multi-kernel)");

    /* Resolve all three kernels by name from the same module. */
    suda_function_t f_add = NULL, f_saxpy = NULL, f_reduce = NULL;
    expect_success(sudaModuleGetFunction(&f_add, mod, "vec_add"),
                   "sudaModuleGetFunction vec_add");
    expect_success(sudaModuleGetFunction(&f_saxpy, mod, "saxpy"),
                   "sudaModuleGetFunction saxpy");
    expect_success(sudaModuleGetFunction(&f_reduce, mod, "shared_reduce"),
                   "sudaModuleGetFunction shared_reduce");

    /* Kernel 1: vec_add. */
    void *args_add[] = { &d_a, &d_b, &d_c };
    expect_success(sudaLaunchKernel(f_add, 1, 1, 1, N, 1, 1, 0, NULL,
                                    args_add, NULL), "launch vec_add");

    /* Kernel 2: saxpy. */
    void *args_saxpy[] = { &d_x, &d_y };
    expect_success(sudaLaunchKernel(f_saxpy, 1, 1, 1, N, 1, 1, 0, NULL,
                                    args_saxpy, NULL), "launch saxpy");

    /* Kernel 3: shared_reduce. */
    void *args_reduce[] = { &d_in, &d_out };
    expect_success(sudaLaunchKernel(f_reduce, 1, 1, 1, N, 1, 1, 0, NULL,
                                    args_reduce, NULL), "launch shared_reduce");

    expect_success(sudaCtxSynchronize(), "sudaCtxSynchronize");

    expect_success(sudaMemcpyDtoH(cgot, d_c, bytes), "DtoH c");
    expect_success(sudaMemcpyDtoH(ygot, d_y, bytes), "DtoH y");
    expect_success(sudaMemcpyDtoH(&outgot, d_out, sizeof(float)), "DtoH out");

    /* Exact numerical checks for all three kernels. */
    int add_bad = 0, saxpy_bad = 0;
    for (int i = 0; i < N; i++) {
        float want_c = a[i] + b[i];
        float want_y = 2.0f * x[i] + y[i];
        if (fabsf(cgot[i] - want_c) > 1e-5f) add_bad++;
        if (fabsf(ygot[i] - want_y) > 1e-5f) saxpy_bad++;
    }
    CHECK(add_bad == 0, "vec_add output exact");
    CHECK(saxpy_bad == 0, "saxpy output exact");
    CHECK(fabs((double)outgot - want_sum) < 1e-2,
          "shared_reduce sum matches host");

    printf("Multi-func PTX: vec_add %d/%d, saxpy %d/%d, reduce got %f want %f\n",
           N - add_bad, N, N - saxpy_bad, N, (double)outgot, want_sum);

    sudaModuleUnload(mod);
    sudaMemFree(d_out); sudaMemFree(d_in); sudaMemFree(d_y);
    sudaMemFree(d_x);   sudaMemFree(d_c);  sudaMemFree(d_b);
    sudaMemFree(d_a);
    sudaCtxDestroy(ctx);
    suda_shutdown();
    free(a); free(b); free(x); free(y); free(in);

    if (failures) {
        fprintf(stderr, "\n%d Multi-func PTX test(s) FAILED\n", failures);
        return 1;
    }
    printf("Multi-func PTX test PASSED\n");
    return 0;
}
