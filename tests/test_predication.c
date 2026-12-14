/*
 * test_predication.c — general predicated instructions with mixed threads.
 *
 * Kernel `predtest` exercises @p mov, @p add and @p st.global where the
 * predicated values are consumed *after* the guard, so the emitter must
 * produce OpPhi at the merge (values defined on both paths) and guard the
 * store.  Threads take both sides of each predicate (x & 1/2/4).
 *
 * LGPL-3.0-or-later.
 */

#include "suda/driver.h"
#include "suda/runtime.h"
#include "suda/suda.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *k_pred =
    ".version 9.0\n"
    ".target sm_75\n"
    ".address_size 64\n"
    ".visible .entry predtest(\n"
    "    .param .u64 pred_param_0,\n"
    "    .param .u64 pred_param_1,\n"
    "    .param .u32 pred_param_2\n"
    ")\n"
    "{\n"
    "    .reg .pred %p<8>;\n"
    "    .reg .b32 %r<24>;\n"
    "    .reg .b64 %rd<10>;\n"
    "    ld.param.u64 %rd1, [pred_param_0];\n"
    "    ld.param.u64 %rd2, [pred_param_1];\n"
    "    ld.param.u32 %r1, [pred_param_2];\n"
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
    "    ld.global.u32 %r6, [%rd3];\n"
    "    mov.u32 %r7, 111;\n"
    "    and.b32 %r8, %r6, 1;\n"
    "    setp.ne.s32 %p2, %r8, 0;\n"
    "    @%p2 mov.b32 %r7, 222;\n"
    "    mov.u32 %r9, %r6;\n"
    "    and.b32 %r10, %r6, 2;\n"
    "    setp.ne.s32 %p3, %r10, 0;\n"
    "    @%p3 add.s32 %r9, %r9, 1000;\n"
    "    mov.u32 %r11, 0;\n"
    "    mov.u32 %r12, 999;\n"
    "    and.b32 %r13, %r6, 4;\n"
    "    setp.ne.s32 %p4, %r13, 0;\n"
    "    mul.wide.s32 %rd6, %r5, 12;\n"
    "    add.s64 %rd7, %rd4, %rd6;\n"
    "    st.global.u32 [%rd7], %r7;\n"
    "    st.global.u32 [%rd7+4], %r9;\n"
    "    st.global.u32 [%rd7+8], %r11;\n"
    "    @%p4 st.global.u32 [%rd7+8], %r12;\n"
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

    const int N = 256, BLOCK = 256, GRID = 1;
    uint32_t *x = malloc(sizeof(uint32_t) * N);
    uint32_t *y = malloc(sizeof(uint32_t) * 3 * N);
    uint32_t *ref = malloc(sizeof(uint32_t) * 3 * N);
    for (int i = 0; i < N; i++) {
        x[i] = (uint32_t)(i % 8);   /* covers bits 0,1,2 on both sides */
        ref[i * 3 + 0] = (x[i] & 1) ? 222u : 111u;
        ref[i * 3 + 1] = (x[i] & 2) ? x[i] + 1000u : x[i];
        ref[i * 3 + 2] = (x[i] & 4) ? 999u : 0u;
    }

    suda_module_t mod = NULL;
    suda_function_t fn = NULL;
    int failures = 0;
    if (sudaModuleLoadData(&mod, k_pred, strlen(k_pred)) != SUDA_SUCCESS ||
        sudaModuleGetFunction(&fn, mod, "predtest") != SUDA_SUCCESS) {
        fprintf(stderr, "FAIL: predtest module\n");
        failures++;
    } else {
        int n_arg = N;
        void *dx = NULL, *dy = NULL;
        sudaMemAlloc(&dx, sizeof(uint32_t) * N);
        sudaMemAlloc(&dy, sizeof(uint32_t) * 3 * N);
        sudaMemcpyHtoD(dx, x, sizeof(uint32_t) * N);
        void *args[] = { &dx, &dy, (void *)&n_arg };
        suda_result_t r = sudaLaunchKernel(fn, GRID, 1, 1, BLOCK, 1, 1, 0, NULL, args, NULL);
        if (r != SUDA_SUCCESS) { fprintf(stderr, "FAIL: predtest launch %d\n", (int)r); failures++; }
        sudaCtxSynchronize();
        sudaMemcpyDtoH(y, dy, sizeof(uint32_t) * 3 * N);

        int bad = 0;
        for (int i = 0; i < N; i++)
            for (int k = 0; k < 3; k++)
                if (y[i * 3 + k] != ref[i * 3 + k]) {
                    if (bad < 6)
                        fprintf(stderr, "  pred[%d][%d] got %u want %u\n",
                                i, k, y[i * 3 + k], ref[i * 3 + k]);
                    bad++;
                }
        printf("predication (@p mov/@p add/@p st.global): %d/%d correct\n",
               3 * N - bad, 3 * N);
        if (bad) failures++;
        sudaMemFree(dx); sudaMemFree(dy);
    }
    sudaModuleUnload(mod);
    free(x); free(y); free(ref);

    sudaCtxDestroy(ctx);
    suda_shutdown();
    if (failures) {
        fprintf(stderr, "\n%d predication test(s) FAILED\n", failures);
        return 1;
    }
    printf("Predication test PASSED\n");
    return 0;
}
