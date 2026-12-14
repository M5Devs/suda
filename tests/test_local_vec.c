/*
 * test_local_vec.c — Milestone 0.8 functional test.
 *
 * Exercises two new ptx2spv features end-to-end over Vulkan:
 *
 *   1. `.local` per-thread private depot. Stock nvcc emits
 *          .local .align 4 .b8 __local_depotN[bytes];
 *      and addresses it via
 *          mov.u64 %SPL, __local_depotN; add.s64 %p, %SPL, off; st.local/ld.local
 *      This routes each value through the private depot (out[i] = in[i]).
 *
 *   2. Vectorised ld/st: ld.global.v4.f32 / st.global.v2.f32 etc. Each
 *      thread sums a float4 lane group (out[i] = in[4i]+in[4i+1]+in[4i+2]+in[4i+3]).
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
#define MV 16

static int failures = 0;
#define CHECK(c, m) do { if (!(c)) { fprintf(stderr, "FAIL: %s (line %d)\n", m, __LINE__); failures++; } } while (0)

static void ok(suda_result_t r, const char *w)
{
    if (r != SUDA_SUCCESS) { fprintf(stderr, "FAIL: %s -> %d\n", w, (int)r); failures++; }
}

/* out[i] = in[i] via the private `.local` depot at byte offset 8. */
static const char *k_local_ptx =
    ".version 9.0\n"
    ".target sm_75\n"
    ".address_size 64\n"
    ".local .align 4 .b8 __local_depot0[16];\n"
    ".visible .entry local_rt(\n"
    "    .param .u64 pin,\n"
    "    .param .u64 pout)\n"
    "{\n"
    "    .reg .pred %p<2>;\n"
    "    .reg .f32 %f<8>;\n"
    "    .reg .b32 %r<8>;\n"
    "    .reg .b64 %rd<12>;\n"
    "    mov.u32 %r1, %tid.x;\n"
    "    ld.param.u64 %rd1, [pin];\n"
    "    cvta.to.global.u64 %rd2, %rd1;\n"
    "    mul.wide.s32 %rd3, %r1, 4;\n"
    "    add.s64 %rd4, %rd2, %rd3;\n"
    "    ld.global.f32 %f1, [%rd4];\n"
    "    mov.u64 %rd5, __local_depot0;\n"
    "    add.s64 %rd6, %rd5, 8;\n"
    "    st.local.f32 [%rd6], %f1;\n"
    "    ld.local.f32 %f2, [%rd6];\n"
    "    ld.param.u64 %rd7, [pout];\n"
    "    cvta.to.global.u64 %rd8, %rd7;\n"
    "    mul.wide.s32 %rd9, %r1, 4;\n"
    "    add.s64 %rd10, %rd8, %rd9;\n"
    "    st.global.f32 [%rd10], %f2;\n"
    "    ret;\n"
    "}\n";

/* out[i] = in[4i] + in[4i+1] + in[4i+2] + in[4i+3] via ld.global.v4.f32. */
static const char *k_vec_ptx =
    ".version 9.0\n"
    ".target sm_75\n"
    ".address_size 64\n"
    ".visible .entry vec_sum(\n"
    "    .param .u64 pin,\n"
    "    .param .u64 pout)\n"
    "{\n"
    "    .reg .pred %p<2>;\n"
    "    .reg .f32 %f<8>;\n"
    "    .reg .b32 %r<8>;\n"
    "    .reg .b64 %rd<10>;\n"
    "    mov.u32 %r1, %tid.x;\n"
    "    ld.param.u64 %rd1, [pin];\n"
    "    cvta.to.global.u64 %rd2, %rd1;\n"
    "    mul.wide.s32 %rd3, %r1, 16;\n"
    "    add.s64 %rd4, %rd2, %rd3;\n"
    "    ld.global.v4.f32 {%f1,%f2,%f3,%f4}, [%rd4];\n"
    "    add.f32 %f5, %f1, %f2;\n"
    "    add.f32 %f6, %f3, %f4;\n"
    "    add.f32 %f7, %f5, %f6;\n"
    "    ld.param.u64 %rd5, [pout];\n"
    "    cvta.to.global.u64 %rd6, %rd5;\n"
    "    mul.wide.s32 %rd7, %r1, 4;\n"
    "    add.s64 %rd8, %rd6, %rd7;\n"
    "    st.global.f32 [%rd8], %f7;\n"
    "    ret;\n"
    "}\n";

static void run_local(void *d_in, void *d_out, float *h_in, float *h_out,
                      size_t bytes)
{
    suda_module_t mod = NULL;
    ok(sudaModuleLoadData(&mod, k_local_ptx, strlen(k_local_ptx)), "load local");
    suda_function_t fn = NULL;
    ok(sudaModuleGetFunction(&fn, mod, "local_rt"), "get local_rt");

    void *args[] = { &d_in, &d_out };
    ok(sudaLaunchKernel(fn, 1, 1, 1, N, 1, 1, 0, NULL, args, NULL), "launch local");
    ok(sudaCtxSynchronize(), "sync local");
    ok(sudaMemcpyDtoH(h_out, d_out, bytes), "D2H local");

    int bad = 0;
    for (int i = 0; i < N; i++)
        if (fabsf(h_out[i] - h_in[i]) > 1e-6f) bad++;
    printf(".local depot round-trip: %d/%d correct\n", N - bad, N);
    CHECK(bad == 0, "local round-trip");
    sudaModuleUnload(mod);
}

static void run_vec(void *d_in, void *d_out, float *h_in, float *h_out)
{
    size_t in_bytes = (size_t)MV * 4 * sizeof(float);
    size_t out_bytes = (size_t)MV * sizeof(float);
    ok(sudaMemcpyHtoD(d_in, h_in, in_bytes), "H2D vec");

    suda_module_t mod = NULL;
    ok(sudaModuleLoadData(&mod, k_vec_ptx, strlen(k_vec_ptx)), "load vec");
    suda_function_t fn = NULL;
    ok(sudaModuleGetFunction(&fn, mod, "vec_sum"), "get vec_sum");

    void *args[] = { &d_in, &d_out };
    ok(sudaLaunchKernel(fn, 1, 1, 1, MV, 1, 1, 0, NULL, args, NULL), "launch vec");
    ok(sudaCtxSynchronize(), "sync vec");
    ok(sudaMemcpyDtoH(h_out, d_out, out_bytes), "D2H vec");

    int bad = 0;
    for (int i = 0; i < MV; i++) {
        float want = h_in[4 * i] + h_in[4 * i + 1] + h_in[4 * i + 2] + h_in[4 * i + 3];
        if (fabsf(h_out[i] - want) > 1e-5f) bad++;
    }
    printf("vector ld.global.v4.f32 sum: %d/%d correct\n", MV - bad, MV);
    CHECK(bad == 0, "vector v4 sum");
    sudaModuleUnload(mod);
}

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
    ok(sudaMemcpyHtoD(d_in, h_in, bytes), "H2D local");

    run_local(d_in, d_out, h_in, h_out, bytes);
    run_vec(d_in, d_out, h_in, h_out);

    sudaMemFree(d_out); sudaMemFree(d_in);
    sudaCtxDestroy(ctx);
    suda_shutdown();
    free(h_in); free(h_out);

    if (failures) { fprintf(stderr, "\n%d check(s) FAILED\n", failures); return 1; }
    printf("local + vector test PASSED\n");
    return 0;
}
