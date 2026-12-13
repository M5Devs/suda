/*
 * test_control.c — nvcc-style control flow, bitwise/predicate ops, and
 * loop-carried pointer stepping.
 *
 * Kernel `control` exercises and.b32/or.b32/xor.b32/shl.b32/shr.s32/shr.u32,
 * and.pred/not.pred, and a full if-else (then-arm ends with an unconditional
 * forward bra past the else-arm).  Kernel `psum` exercises a bottom-tested
 * (do-while) loop whose pointer register is stepped with `add.s64 %rd,%rd,4`,
 * so the provenance byte-offset must be carried through OpPhi.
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

static int failures = 0;

static const char *k_control =
    ".version 9.0\n"
    ".target sm_75\n"
    ".address_size 64\n"
    ".visible .entry control(\n"
    "    .param .u64 control_param_0,\n"
    "    .param .u64 control_param_1,\n"
    "    .param .u32 control_param_2\n"
    ")\n"
    "{\n"
    "    .reg .pred %p<8>;\n"
    "    .reg .b32 %r<16>;\n"
    "    .reg .b64 %rd<8>;\n"
    "    ld.param.u64 %rd1, [control_param_0];\n"
    "    ld.param.u64 %rd2, [control_param_1];\n"
    "    ld.param.u32 %r1, [control_param_2];\n"
    "    mov.u32 %r2, %ctaid.x;\n"
    "    mov.u32 %r3, %ntid.x;\n"
    "    mov.u32 %r4, %tid.x;\n"
    "    mad.lo.s32 %r5, %r2, %r3, %r4;\n"
    "    setp.ge.s32 %p1, %r5, %r1;\n"
    "    @%p1 bra $L_END;\n"
    "    cvta.to.global.u64 %rd3, %rd1;\n"
    "    cvta.to.global.u64 %rd4, %rd2;\n"
    "    mul.wide.s32 %rd5, %r5, 4;\n"
    "    add.s64 %rd3, %rd3, %rd5;\n"
    "    add.s64 %rd4, %rd4, %rd5;\n"
    "    ld.global.u32 %r6, [%rd3];\n"
    "    and.b32 %r7, %r6, 15;\n"
    "    shr.s32 %r8, %r6, 2;\n"
    "    or.b32 %r9, %r7, %r8;\n"
    "    xor.b32 %r10, %r9, 1;\n"
    "    shl.b32 %r11, %r10, 1;\n"
    "    shr.u32 %r12, %r11, 1;\n"
    "    setp.gt.s32 %p2, %r12, 8;\n"
    "    setp.lt.s32 %p3, %r12, 100;\n"
    "    and.pred %p4, %p2, %p3;\n"
    "    not.pred %p5, %p4;\n"
    "    @%p5 bra $L_ELSE;\n"
    "    shl.b32 %r13, %r12, 1;\n"
    "    bra $L_MERGE;\n"
    "$L_ELSE:\n"
    "    add.s32 %r13, %r12, 100;\n"
    "$L_MERGE:\n"
    "    st.global.u32 [%rd4], %r13;\n"
    "$L_END:\n"
    "    ret;\n"
    "}\n";

static const char *k_psum =
    ".version 9.0\n"
    ".target sm_75\n"
    ".address_size 64\n"
    ".visible .entry psum(\n"
    "    .param .u64 psum_param_0,\n"
    "    .param .u64 psum_param_1,\n"
    "    .param .u32 psum_param_2\n"
    ")\n"
    "{\n"
    "    .reg .pred %p<4>;\n"
    "    .reg .f32 %f<4>;\n"
    "    .reg .b32 %r<8>;\n"
    "    .reg .b64 %rd<8>;\n"
    "    ld.param.u64 %rd1, [psum_param_0];\n"
    "    ld.param.u64 %rd2, [psum_param_1];\n"
    "    ld.param.u32 %r1, [psum_param_2];\n"
    "    cvta.to.global.u64 %rd3, %rd1;\n"
    "    cvta.to.global.u64 %rd4, %rd2;\n"
    "    mov.f32 %f1, 0f00000000;\n"
    "    mov.u32 %r2, 0;\n"
    "    setp.lt.u32 %p1, %r2, %r1;\n"
    "    @!%p1 bra $L_END;\n"
    "$L_LOOP:\n"
    "    ld.global.f32 %f2, [%rd3];\n"
    "    add.f32 %f1, %f1, %f2;\n"
    "    add.s64 %rd3, %rd3, 4;\n"
    "    add.u32 %r2, %r2, 1;\n"
    "    setp.lt.u32 %p2, %r2, %r1;\n"
    "    @%p2 bra $L_LOOP;\n"
    "$L_END:\n"
    "    st.global.f32 [%rd4], %f1;\n"
    "    ret;\n"
    "}\n";

static int32_t ref_control(int32_t v)
{
    int32_t a = v & 15;
    int32_t b = v >> 2;
    int32_t c = a | b;
    int32_t d = c ^ 1;
    int32_t e = d << 1;
    int32_t f = e >> 1;
    return (f > 8 && f < 100) ? f * 2 : f + 100;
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

    /* ---- kernel `control`: bitwise + predicate + if-else ---- */
    {
        suda_module_t mod = NULL;
        suda_function_t fn = NULL;
        if (sudaModuleLoadData(&mod, k_control, strlen(k_control)) != SUDA_SUCCESS ||
            sudaModuleGetFunction(&fn, mod, "control") != SUDA_SUCCESS) {
            fprintf(stderr, "FAIL: control module\n");
            failures++;
        } else {
            const int N = 1000, BLOCK = 256, GRID = 4, CAP = GRID * BLOCK;
            int32_t *x = malloc(sizeof(int32_t) * CAP);
            int32_t *y = malloc(sizeof(int32_t) * CAP);
            int32_t *ref = malloc(sizeof(int32_t) * CAP);
            for (int i = 0; i < CAP; i++) {
                x[i] = (i < N) ? (int32_t)((i * 37) & 255) : 0x7BAD;
                y[i] = (int32_t)0x5EED;
                ref[i] = (int32_t)0x5EED;
            }
            for (int i = 0; i < N; i++) ref[i] = ref_control(x[i]);

            void *dx = NULL, *dy = NULL;
            sudaMemAlloc(&dx, sizeof(int32_t) * CAP);
            sudaMemAlloc(&dy, sizeof(int32_t) * CAP);
            sudaMemcpyHtoD(dx, x, sizeof(int32_t) * CAP);
            sudaMemcpyHtoD(dy, y, sizeof(int32_t) * CAP);
            void *args[] = { &dx, &dy, (void *)&N };
            suda_result_t r = sudaLaunchKernel(fn, GRID, 1, 1, BLOCK, 1, 1,
                                               0, NULL, args, NULL);
            if (r != SUDA_SUCCESS) { fprintf(stderr, "FAIL: control launch %d\n", (int)r); failures++; }
            sudaCtxSynchronize();
            sudaMemcpyDtoH(y, dy, sizeof(int32_t) * CAP);

            int bad = 0, oob = 0;
            for (int i = 0; i < N; i++)
                if (y[i] != ref[i]) { if (bad < 5) fprintf(stderr, "  control[%d] got %d want %d\n", i, y[i], ref[i]); bad++; }
            for (int i = N; i < CAP; i++)
                if (y[i] != (int32_t)0x5EED) oob++;
            printf("control (bitwise+pred+if-else): %d/%d correct, %d OOB writes\n",
                   N - bad, N, oob);
            if (bad || oob) failures++;
            free(x); free(y); free(ref);
            sudaMemFree(dx); sudaMemFree(dy);
        }
        sudaModuleUnload(mod);
    }

    /* ---- kernel `psum`: do-while + loop-carried pointer provenance ---- */
    {
        suda_module_t mod = NULL;
        suda_function_t fn = NULL;
        if (sudaModuleLoadData(&mod, k_psum, strlen(k_psum)) != SUDA_SUCCESS ||
            sudaModuleGetFunction(&fn, mod, "psum") != SUDA_SUCCESS) {
            fprintf(stderr, "FAIL: psum module\n");
            failures++;
        } else {
            const int N = 1000;
            float *x = malloc(sizeof(float) * N);
            float *y = malloc(sizeof(float));
            float ref = 0.0f;
            for (int i = 0; i < N; i++) {
                x[i] = (float)((i % 19) - 9) * 0.25f;
                ref += x[i];
            }
            *y = -12345.0f;
            void *dx = NULL, *dy = NULL;
            sudaMemAlloc(&dx, sizeof(float) * N);
            sudaMemAlloc(&dy, sizeof(float));
            sudaMemcpyHtoD(dx, x, sizeof(float) * N);
            sudaMemcpyHtoD(dy, y, sizeof(float));
            void *args[] = { &dx, &dy, (void *)&N };
            suda_result_t r = sudaLaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, NULL, args, NULL);
            if (r != SUDA_SUCCESS) { fprintf(stderr, "FAIL: psum launch %d\n", (int)r); failures++; }
            sudaCtxSynchronize();
            sudaMemcpyDtoH(y, dy, sizeof(float));
            int ok = fabsf(*y - ref) < 1e-3f;
            printf("psum (loop-carried pointer): got %f want %f -> %s\n",
                   *y, ref, ok ? "correct" : "WRONG");
            if (!ok) failures++;
            free(x); free(y);
            sudaMemFree(dx); sudaMemFree(dy);
        }
        sudaModuleUnload(mod);
    }

    sudaCtxDestroy(ctx);
    suda_shutdown();
    if (failures) {
        fprintf(stderr, "\n%d control test(s) FAILED\n", failures);
        return 1;
    }
    printf("Control-flow test PASSED\n");
    return 0;
}
