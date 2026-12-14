/*
 * test_shared_nvcc.c — nvcc-style .shared addressing regression test.
 *
 * Stock nvcc emits a function-scoped shared array as
 *     .shared .align 4 .b8 name[bytes];      (inside the .entry body)
 * and addresses it via
 *     mov.u32 %r, name; add.s32 %addr, %r, %off; st.shared.f32 [%addr], ...
 * This exercises that exact pattern end-to-end over Vulkan (previously the
 * parser only scanned module-level .shared and produced zeros here).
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

#define N 64

static int failures = 0;
#define CHECK(c, m) do { if (!(c)) { fprintf(stderr, "FAIL: %s (line %d)\n", m, __LINE__); failures++; } } while (0)

static void ok(suda_result_t r, const char *w)
{
    if (r != SUDA_SUCCESS) { fprintf(stderr, "FAIL: %s -> %d\n", w, (int)r); failures++; }
}

/* out[i] = in[i] via a shared-memory round trip using nvcc's addressing. */
static const char *k_ptx =
    ".version 9.0\n"
    ".target sm_75\n"
    ".address_size 64\n"
    ".visible .entry shared_nv(\n"
    "    .param .u64 pin,\n"
    "    .param .u64 pout)\n"
    "{\n"
    "    .reg .pred %p<2>;\n"
    "    .reg .f32 %f<8>;\n"
    "    .reg .b32 %r<8>;\n"
    "    .reg .b64 %rd<10>;\n"
    "    .shared .align 4 .b8 sm[256];\n"
    "    mov.u32 %r1, %tid.x;\n"
    "    ld.param.u64 %rd1, [pin];\n"
    "    cvta.to.global.u64 %rd2, %rd1;\n"
    "    mul.wide.s32 %rd3, %r1, 4;\n"
    "    add.s64 %rd4, %rd2, %rd3;\n"
    "    ld.global.f32 %f1, [%rd4];\n"
    "    mov.u32 %r7, sm;\n"
    "    shl.b32 %r6, %r1, 2;\n"
    "    add.s32 %r2, %r7, %r6;\n"
    "    st.shared.f32 [%r2], %f1;\n"
    "    bar.sync 0;\n"
    "    ld.shared.f32 %f2, [%r2];\n"
    "    ld.param.u64 %rd5, [pout];\n"
    "    cvta.to.global.u64 %rd6, %rd5;\n"
    "    mul.wide.s32 %rd7, %r1, 4;\n"
    "    add.s64 %rd8, %rd6, %rd7;\n"
    "    st.global.f32 [%rd8], %f2;\n"
    "    ret;\n"
    "}\n";

int main(void)
{
    if (sudaInit(0) != SUDA_SUCCESS) { fprintf(stderr, "SKIP: sudaInit\n"); return 0; }
    int cnt = 0;
    ok(sudaGetDeviceCount(&cnt), "sudaGetDeviceCount");
    if (cnt < 1) { suda_shutdown(); return 0; }

    suda_context_t ctx = NULL;
    ok(sudaCtxCreate(&ctx, 0, NULL), "sudaCtxCreate");

    size_t bytes = N * sizeof(float);
    void *d_in = NULL, *d_out = NULL;
    ok(sudaMemAlloc(&d_in, bytes), "alloc in");
    ok(sudaMemAlloc(&d_out, bytes), "alloc out");
    float *h_in = (float *)malloc(bytes), *h_out = (float *)malloc(bytes);
    CHECK(h_in && h_out, "host alloc");
    for (int i = 0; i < N; i++) h_in[i] = (float)(i + 1) * 0.5f;
    ok(sudaMemcpyHtoD(d_in, h_in, bytes), "H2D");

    suda_module_t mod = NULL;
    ok(sudaModuleLoadData(&mod, k_ptx, strlen(k_ptx)), "load");
    suda_function_t fn = NULL;
    ok(sudaModuleGetFunction(&fn, mod, "shared_nv"), "get fn");

    void *args[] = { &d_in, &d_out };
    ok(sudaLaunchKernel(fn, 1, 1, 1, N, 1, 1, 0, NULL, args, NULL), "launch");
    ok(sudaCtxSynchronize(), "sync");
    ok(sudaMemcpyDtoH(h_out, d_out, bytes), "D2H");

    int bad = 0;
    for (int i = 0; i < N; i++)
        if (fabsf(h_out[i] - h_in[i]) > 1e-6f) bad++;
    printf("nvcc-style shared round-trip: %d/%d correct\n", N - bad, N);
    CHECK(bad == 0, "shared round-trip");

    sudaModuleUnload(mod);
    sudaMemFree(d_out); sudaMemFree(d_in);
    sudaCtxDestroy(ctx);
    suda_shutdown();
    free(h_in); free(h_out);

    if (failures) { fprintf(stderr, "\n%d check(s) FAILED\n", failures); return 1; }
    printf("nvcc-style shared test PASSED\n");
    return 0;
}
