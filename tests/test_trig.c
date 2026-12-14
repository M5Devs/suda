/*
 * test_trig.c — sin/cos (RoPE), neg.f32/neg.s32, and SiLU.
 *
 * Kernel `trig` computes sin.approx, cos.approx, SiLU (x / (1 + exp(-x))) and
 * neg.f32 per element; kernel `ineg` computes neg.s32.  Results are checked
 * against sinf/cosf/expf and arithmetic negation on the CPU (|err| < 1e-4).
 *
 * LGPL-3.0-or-later.
 */

#include "suda/driver.h"
#include "suda/runtime.h"
#include "suda/suda.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *k_trig =
    ".version 9.0\n"
    ".target sm_75\n"
    ".address_size 64\n"
    ".visible .entry trig(\n"
    "    .param .u64 p0,\n"
    "    .param .u64 p1,\n"
    "    .param .u32 p2\n"
    ")\n"
    "{\n"
    "    .reg .pred %p<4>;\n"
    "    .reg .f32 %f<24>;\n"
    "    .reg .b32 %r<16>;\n"
    "    .reg .b64 %rd<8>;\n"
    "    ld.param.u64 %rd1, [p0];\n"
    "    ld.param.u64 %rd2, [p1];\n"
    "    ld.param.u32 %r1, [p2];\n"
    "    mov.u32 %r2, %ctaid.x;\n"
    "    mov.u32 %r3, %ntid.x;\n"
    "    mov.u32 %r4, %tid.x;\n"
    "    mad.lo.s32 %r5, %r2, %r3, %r4;\n"
    "    setp.ge.s32 %p1, %r5, %r1;\n"
    "    @%p1 bra $L_end;\n"
    "    cvta.to.global.u64 %rd3, %rd1;\n"
    "    cvta.to.global.u64 %rd4, %rd2;\n"
    "    mul.wide.s32 %rd5, %r5, 4;\n"
    "    add.s64 %rd3, %rd3, %rd5;\n"
    "    ld.global.f32 %f1, [%rd3];\n"
    "    sin.approx.f32 %f2, %f1;\n"
    "    cos.approx.f32 %f3, %f1;\n"
    "    neg.f32 %f4, %f1;\n"
    "    mul.f32 %f5, %f4, 0f3FB8AA3B;\n"
    "    ex2.approx.f32 %f6, %f5;\n"
    "    add.f32 %f7, %f6, 0f3F800000;\n"
    "    div.rn.f32 %f8, %f1, %f7;\n"
    "    mul.wide.s32 %rd6, %r5, 16;\n"
    "    add.s64 %rd7, %rd4, %rd6;\n"
    "    st.global.f32 [%rd7], %f2;\n"
    "    st.global.f32 [%rd7+4], %f3;\n"
    "    st.global.f32 [%rd7+8], %f8;\n"
    "    st.global.f32 [%rd7+12], %f4;\n"
    "$L_end:\n"
    "    ret;\n"
    "}\n";

static const char *k_ineg =
    ".version 9.0\n"
    ".target sm_75\n"
    ".address_size 64\n"
    ".visible .entry ineg(\n"
    "    .param .u64 q0,\n"
    "    .param .u64 q1,\n"
    "    .param .u32 q2\n"
    ")\n"
    "{\n"
    "    .reg .pred %p<4>;\n"
    "    .reg .b32 %r<12>;\n"
    "    .reg .b64 %rd<8>;\n"
    "    ld.param.u64 %rd1, [q0];\n"
    "    ld.param.u64 %rd2, [q1];\n"
    "    ld.param.u32 %r1, [q2];\n"
    "    mov.u32 %r2, %ctaid.x;\n"
    "    mov.u32 %r3, %ntid.x;\n"
    "    mov.u32 %r4, %tid.x;\n"
    "    mad.lo.s32 %r5, %r2, %r3, %r4;\n"
    "    setp.ge.s32 %p1, %r5, %r1;\n"
    "    @%p1 bra $L_end;\n"
    "    cvta.to.global.u64 %rd3, %rd1;\n"
    "    cvta.to.global.u64 %rd4, %rd2;\n"
    "    mul.wide.s32 %rd5, %r5, 4;\n"
    "    add.s64 %rd3, %rd3, %rd5;\n"
    "    add.s64 %rd4, %rd4, %rd5;\n"
    "    ld.global.u32 %r6, [%rd3];\n"
    "    neg.s32 %r7, %r6;\n"
    "    st.global.u32 [%rd4], %r7;\n"
    "$L_end:\n"
    "    ret;\n"
    "}\n";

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

    const int N = 512, BLOCK = 256, GRID = (N + BLOCK - 1) / BLOCK;
    float *x = malloc(sizeof(float) * N);
    float *y = malloc(sizeof(float) * 4 * N);
    for (int i = 0; i < N; i++) x[i] = -6.0f + (float)(i % 121) * 0.1f;

    int failures = 0;

    /* sin / cos / silu / neg.f32 */
    suda_module_t mod = NULL;
    suda_function_t fn = NULL;
    if (sudaModuleLoadData(&mod, k_trig, strlen(k_trig)) != SUDA_SUCCESS ||
        sudaModuleGetFunction(&fn, mod, "trig") != SUDA_SUCCESS) {
        fprintf(stderr, "FAIL: trig module\n");
        failures++;
    } else {
        int n_arg = N;
        void *dx = NULL, *dy = NULL;
        sudaMemAlloc(&dx, sizeof(float) * N);
        sudaMemAlloc(&dy, sizeof(float) * 4 * N);
        sudaMemcpyHtoD(dx, x, sizeof(float) * N);
        void *args[] = { &dx, &dy, (void *)&n_arg };
        sudaLaunchKernel(fn, GRID, 1, 1, BLOCK, 1, 1, 0, NULL, args, NULL);
        sudaCtxSynchronize();
        sudaMemcpyDtoH(y, dy, sizeof(float) * 4 * N);

        int bs = 0, bc = 0, bl = 0, bn = 0;
        for (int i = 0; i < N; i++) {
            float v = x[i];
            if (fabsf(y[i * 4 + 0] - sinf(v)) > 1e-4f) bs++;
            if (fabsf(y[i * 4 + 1] - cosf(v)) > 1e-4f) bc++;
            float silu = v / (1.0f + expf(-v));
            if (fabsf(y[i * 4 + 2] - silu) > 1e-4f) bl++;
            if (fabsf(y[i * 4 + 3] + v) > 1e-4f) bn++;
        }
        printf("sin: %d/%d, cos: %d/%d, silu: %d/%d, neg.f32: %d/%d correct\n",
               N - bs, N, N - bc, N, N - bl, N, N - bn, N);
        if (bs + bc + bl + bn) failures++;
        sudaMemFree(dx); sudaMemFree(dy);
    }
    sudaModuleUnload(mod);

    /* neg.s32 */
    suda_module_t mod2 = NULL;
    suda_function_t fn2 = NULL;
    if (sudaModuleLoadData(&mod2, k_ineg, strlen(k_ineg)) != SUDA_SUCCESS ||
        sudaModuleGetFunction(&fn2, mod2, "ineg") != SUDA_SUCCESS) {
        fprintf(stderr, "FAIL: ineg module\n");
        failures++;
    } else {
        int *ix = malloc(sizeof(int) * N);
        int *iy = malloc(sizeof(int) * N);
        for (int i = 0; i < N; i++) ix[i] = (i % 200) - 100;
        int n_arg = N;
        void *dx = NULL, *dy = NULL;
        sudaMemAlloc(&dx, sizeof(int) * N);
        sudaMemAlloc(&dy, sizeof(int) * N);
        sudaMemcpyHtoD(dx, ix, sizeof(int) * N);
        void *args[] = { &dx, &dy, (void *)&n_arg };
        sudaLaunchKernel(fn2, GRID, 1, 1, BLOCK, 1, 1, 0, NULL, args, NULL);
        sudaCtxSynchronize();
        sudaMemcpyDtoH(iy, dy, sizeof(int) * N);
        int bi = 0;
        for (int i = 0; i < N; i++) if (iy[i] != -ix[i]) bi++;
        printf("neg.s32: %d/%d correct\n", N - bi, N);
        if (bi) failures++;
        sudaMemFree(dx); sudaMemFree(dy);
        free(ix); free(iy);
    }
    sudaModuleUnload(mod2);

    free(x); free(y);
    sudaCtxDestroy(ctx);
    suda_shutdown();
    if (failures) {
        fprintf(stderr, "\n%d trig test(s) FAILED\n", failures);
        return 1;
    }
    printf("Trig/SiLU test PASSED\n");
    return 0;
}
