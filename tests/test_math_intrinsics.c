/*
 * test_math_intrinsics.c — GLSL.std.450 math intrinsics + sub-word loads.
 *
 * Kernel `test_math` exercises ex2/lg2/sqrt/rsqrt/abs/max/min/div lowered to
 * OpExtInst (GLSL.std.450) and OpFDiv.  Kernel `test_subword` exercises
 * ld.global.u8/s8/u16/s16 lowered to a 32-bit word load + shift/mask.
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

static int failures;

static const char *k_math =
    ".version 9.0\n"
    ".target sm_75\n"
    ".address_size 64\n"
    ".visible .entry test_math(\n"
    "    .param .u64 test_math_param_0,\n"
    "    .param .u64 test_math_param_1,\n"
    "    .param .u32 test_math_param_2\n"
    ")\n"
    "{\n"
    "    .reg .pred %p<2>;\n"
    "    .reg .f32 %f<16>;\n"
    "    .reg .b32 %r<12>;\n"
    "    .reg .b64 %rd<8>;\n"
    "    ld.param.u64 %rd1, [test_math_param_0];\n"
    "    ld.param.u64 %rd2, [test_math_param_1];\n"
    "    ld.param.u32 %r1, [test_math_param_2];\n"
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
    "    mul.wide.s32 %rd6, %r5, 32;\n"
    "    add.s64 %rd4, %rd4, %rd6;\n"
    "    ld.global.f32 %f1, [%rd3];\n"
    "    ex2.approx.f32 %f2, %f1;\n"
    "    lg2.approx.f32 %f3, %f1;\n"
    "    sqrt.rn.f32 %f4, %f1;\n"
    "    rsqrt.approx.f32 %f5, %f1;\n"
    "    abs.f32 %f6, %f1;\n"
    "    max.f32 %f7, %f1, 0f3F000000;\n"
    "    min.f32 %f8, %f1, 0f3F000000;\n"
    "    div.rn.f32 %f9, 0f3F800000, %f1;\n"
    "    st.global.f32 [%rd4], %f2;\n"
    "    st.global.f32 [%rd4+4], %f3;\n"
    "    st.global.f32 [%rd4+8], %f4;\n"
    "    st.global.f32 [%rd4+12], %f5;\n"
    "    st.global.f32 [%rd4+16], %f6;\n"
    "    st.global.f32 [%rd4+20], %f7;\n"
    "    st.global.f32 [%rd4+24], %f8;\n"
    "    st.global.f32 [%rd4+28], %f9;\n"
    "$L_end:\n"
    "    ret;\n"
    "}\n";

static const char *k_subword =
    ".version 9.0\n"
    ".target sm_75\n"
    ".address_size 64\n"
    ".visible .entry test_subword(\n"
    "    .param .u64 test_subword_param_0,\n"
    "    .param .u64 test_subword_param_1,\n"
    "    .param .u32 test_subword_param_2\n"
    ")\n"
    "{\n"
    "    .reg .pred %p<2>;\n"
    "    .reg .b32 %r<16>;\n"
    "    .reg .b64 %rd<8>;\n"
    "    ld.param.u64 %rd1, [test_subword_param_0];\n"
    "    ld.param.u64 %rd2, [test_subword_param_1];\n"
    "    ld.param.u32 %r1, [test_subword_param_2];\n"
    "    mov.u32 %r2, %ctaid.x;\n"
    "    mov.u32 %r3, %ntid.x;\n"
    "    mov.u32 %r4, %tid.x;\n"
    "    mad.lo.s32 %r5, %r2, %r3, %r4;\n"
    "    setp.ge.s32 %p1, %r5, %r1;\n"
    "    @%p1 bra $L_end;\n"
    "    cvta.to.global.u64 %rd3, %rd1;\n"
    "    cvta.to.global.u64 %rd4, %rd2;\n"
    "    mul.wide.s32 %rd5, %r5, 8;\n"
    "    add.s64 %rd3, %rd3, %rd5;\n"
    "    mul.wide.s32 %rd6, %r5, 16;\n"
    "    add.s64 %rd4, %rd4, %rd6;\n"
    "    ld.global.u8 %r10, [%rd3];\n"
    "    ld.global.s8 %r11, [%rd3+1];\n"
    "    ld.global.u16 %r12, [%rd3+2];\n"
    "    ld.global.s16 %r13, [%rd3+4];\n"
    "    st.global.u32 [%rd4], %r10;\n"
    "    st.global.u32 [%rd4+4], %r11;\n"
    "    st.global.u32 [%rd4+8], %r12;\n"
    "    st.global.u32 [%rd4+12], %r13;\n"
    "$L_end:\n"
    "    ret;\n"
    "}\n";

static int close_enough(float got, float want)
{
    return fabsf(got - want) <= 1e-3f * (1.0f + fabsf(want));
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

    const int N = 256, BLOCK = 256, GRID = 1;

    /* ---- math intrinsics ---- */
    {
        suda_module_t mod = NULL;
        suda_function_t fn = NULL;
        if (sudaModuleLoadData(&mod, k_math, strlen(k_math)) != SUDA_SUCCESS ||
            sudaModuleGetFunction(&fn, mod, "test_math") != SUDA_SUCCESS) {
            fprintf(stderr, "FAIL: test_math module\n");
            failures++;
        } else {
            float *x = malloc(sizeof(float) * N);
            float *y = malloc(sizeof(float) * N * 8);
            for (int i = 0; i < N; i++)
                x[i] = 0.25f + (float)(i % 100) * 0.0175f; /* 0.25 .. ~1.98 */
            void *dx = NULL, *dy = NULL;
            sudaMemAlloc(&dx, sizeof(float) * N);
            sudaMemAlloc(&dy, sizeof(float) * N * 8);
            sudaMemcpyHtoD(dx, x, sizeof(float) * N);
            void *args[] = { &dx, &dy, (void *)&N };
            suda_result_t r = sudaLaunchKernel(fn, GRID, 1, 1, BLOCK, 1, 1,
                                               0, NULL, args, NULL);
            if (r != SUDA_SUCCESS) { fprintf(stderr, "FAIL: math launch %d\n", (int)r); failures++; }
            sudaCtxSynchronize();
            sudaMemcpyDtoH(y, dy, sizeof(float) * N * 8);

            int bad = 0;
            for (int i = 0; i < N; i++) {
                float v = x[i];
                float ref[8] = {
                    exp2f(v), log2f(v), sqrtf(v), 1.0f / sqrtf(v),
                    fabsf(v), fmaxf(v, 0.5f), fminf(v, 0.5f), 1.0f / v
                };
                for (int k = 0; k < 8; k++)
                    if (!close_enough(y[i * 8 + k], ref[k])) {
                        if (bad < 5)
                            fprintf(stderr, "  math[%d][%d] got %g want %g\n",
                                    i, k, y[i * 8 + k], ref[k]);
                        bad++;
                    }
            }
            printf("math intrinsics (ex2/lg2/sqrt/rsqrt/abs/max/min/div): %d/%d correct\n",
                   N * 8 - bad, N * 8);
            if (bad) failures++;
            free(x); free(y);
            sudaMemFree(dx); sudaMemFree(dy);
        }
        sudaModuleUnload(mod);
    }

    /* ---- sub-word loads ---- */
    {
        suda_module_t mod = NULL;
        suda_function_t fn = NULL;
        if (sudaModuleLoadData(&mod, k_subword, strlen(k_subword)) != SUDA_SUCCESS ||
            sudaModuleGetFunction(&fn, mod, "test_subword") != SUDA_SUCCESS) {
            fprintf(stderr, "FAIL: test_subword module\n");
            failures++;
        } else {
            uint8_t *bytes = malloc(8 * N);
            uint32_t *y = malloc(sizeof(uint32_t) * 4 * N);
            for (int i = 0; i < N; i++) {
                bytes[i * 8 + 0] = 0xC8;            /* u8  = 200   */
                bytes[i * 8 + 1] = 0xC8;            /* s8  = -56   */
                bytes[i * 8 + 2] = 0x34;            /* u16 = 0x1234 */
                bytes[i * 8 + 3] = 0x12;
                bytes[i * 8 + 4] = 0xCD;            /* s16 = 0xABCD */
                bytes[i * 8 + 5] = 0xAB;
                bytes[i * 8 + 6] = 0x00;
                bytes[i * 8 + 7] = 0x00;
            }
            void *dx = NULL, *dy = NULL;
            sudaMemAlloc(&dx, 8 * N);
            sudaMemAlloc(&dy, sizeof(uint32_t) * 4 * N);
            sudaMemcpyHtoD(dx, bytes, 8 * N);
            void *args[] = { &dx, &dy, (void *)&N };
            suda_result_t r = sudaLaunchKernel(fn, GRID, 1, 1, BLOCK, 1, 1,
                                               0, NULL, args, NULL);
            if (r != SUDA_SUCCESS) { fprintf(stderr, "FAIL: subword launch %d\n", (int)r); failures++; }
            sudaCtxSynchronize();
            sudaMemcpyDtoH(y, dy, sizeof(uint32_t) * 4 * N);

            int bad = 0;
            for (int i = 0; i < N; i++) {
                if (y[i * 4 + 0] != 200u) bad++;
                if (y[i * 4 + 1] != 0xFFFFFFC8u) bad++;
                if (y[i * 4 + 2] != 0x1234u) bad++;
                if (y[i * 4 + 3] != 0xFFFFABCDu) bad++;
            }
            if (bad) {
                fprintf(stderr, "  subword[0] got %08x %08x %08x %08x\n",
                        y[0], y[1], y[2], y[3]);
            }
            printf("sub-word loads (u8/s8/u16/s16): %d/%d correct\n",
                   4 * N - bad, 4 * N);
            if (bad) failures++;
            free(bytes); free(y);
            sudaMemFree(dx); sudaMemFree(dy);
        }
        sudaModuleUnload(mod);
    }

    sudaCtxDestroy(ctx);
    suda_shutdown();
    if (failures) {
        fprintf(stderr, "\n%d math-intrinsics test(s) FAILED\n", failures);
        return 1;
    }
    printf("Math intrinsics + sub-word test PASSED\n");
    return 0;
}
