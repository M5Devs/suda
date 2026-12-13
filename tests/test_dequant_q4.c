/*
 * test_dequant_q4.c — Q4_0-style 4-bit dequantization.
 *
 * Each 32-value block is a little f32 scale `d` followed by 16 bytes of packed
 * nibbles (byte j = value 2j in the low nibble, value 2j+1 in the high nibble).
 * Dequantized value = d * (nibble - 8).  The kernel unpacks u8 nibbles via
 * ld.global.u8 + shift/mask and cvt.rn.f32.s32, then multiplies by d.  Every
 * output is checked for exact equality against the CPU reference.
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

#define BLOCK 256
#define VALUES_PER_BLOCK 32
#define BLOCK_BYTES (4 + 16)   /* f32 scale + 16 packed bytes */

static const char *k_dequant =
    ".version 9.0\n"
    ".target sm_75\n"
    ".address_size 64\n"
    ".visible .entry dequant_q4(\n"
    "    .param .u64 dq_param_0,\n"
    "    .param .u64 dq_param_1,\n"
    "    .param .u32 dq_param_2\n"
    ")\n"
    "{\n"
    "    .reg .pred %p<4>;\n"
    "    .reg .f32 %f<8>;\n"
    "    .reg .b32 %r<24>;\n"
    "    .reg .b64 %rd<12>;\n"
    "    ld.param.u64 %rd1, [dq_param_0];\n"
    "    ld.param.u64 %rd2, [dq_param_1];\n"
    "    ld.param.u32 %r1, [dq_param_2];\n"
    "    mov.u32 %r2, %ctaid.x;\n"
    "    mov.u32 %r3, %ntid.x;\n"
    "    mov.u32 %r4, %tid.x;\n"
    "    mad.lo.s32 %r5, %r2, %r3, %r4;\n"
    "    setp.ge.s32 %p1, %r5, %r1;\n"
    "    @%p1 bra $L_end;\n"
    "    shr.u32 %r6, %r5, 5;\n"
    "    and.b32 %r7, %r5, 31;\n"
    "    mul.lo.s32 %r8, %r6, 20;\n"
    "    shr.u32 %r9, %r7, 1;\n"
    "    add.s32 %r10, %r8, 4;\n"
    "    add.s32 %r10, %r10, %r9;\n"
    "    cvta.to.global.u64 %rd3, %rd1;\n"
    "    cvta.to.global.u64 %rd4, %rd2;\n"
    "    mul.wide.s32 %rd5, %r8, 1;\n"
    "    add.s64 %rd6, %rd3, %rd5;\n"
    "    ld.global.f32 %f1, [%rd6];\n"
    "    mul.wide.s32 %rd7, %r10, 1;\n"
    "    add.s64 %rd8, %rd3, %rd7;\n"
    "    ld.global.u8 %r11, [%rd8];\n"
    "    and.b32 %r14, %r7, 1;\n"
    "    shl.b32 %r14, %r14, 2;\n"
    "    shr.u32 %r15, %r11, %r14;\n"
    "    and.b32 %r15, %r15, 15;\n"
    "    sub.s32 %r16, %r15, 8;\n"
    "    cvt.rn.f32.s32 %f2, %r16;\n"
    "    mul.f32 %f3, %f2, %f1;\n"
    "    mul.wide.s32 %rd9, %r5, 4;\n"
    "    add.s64 %rd10, %rd4, %rd9;\n"
    "    st.global.f32 [%rd10], %f3;\n"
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

    const int blocks = 64;
    const int n_values = blocks * VALUES_PER_BLOCK;
    uint8_t *packed = malloc(blocks * BLOCK_BYTES);
    float *ref = malloc(sizeof(float) * n_values);
    float *got = malloc(sizeof(float) * n_values);
    int nib[VALUES_PER_BLOCK];

    for (int b = 0; b < blocks; b++) {
        uint8_t *blk = packed + b * BLOCK_BYTES;
        float d = (float)(b + 1) * 0.013f;
        memcpy(blk, &d, 4);
        for (int k = 0; k < VALUES_PER_BLOCK; k++) {
            nib[k] = (k * 7 + b * 3) & 15;
            ref[b * VALUES_PER_BLOCK + k] = d * (float)(nib[k] - 8);
        }
        for (int j = 0; j < 16; j++)
            blk[4 + j] = (uint8_t)((nib[2 * j] & 0xF) | ((nib[2 * j + 1] & 0xF) << 4));
    }

    suda_module_t mod = NULL;
    suda_function_t fn = NULL;
    int failures = 0;
    if (sudaModuleLoadData(&mod, k_dequant, strlen(k_dequant)) != SUDA_SUCCESS ||
        sudaModuleGetFunction(&fn, mod, "dequant_q4") != SUDA_SUCCESS) {
        fprintf(stderr, "FAIL: dequant_q4 module\n");
        failures++;
    } else {
        void *dq = NULL, *dy = NULL;
        sudaMemAlloc(&dq, blocks * BLOCK_BYTES);
        sudaMemAlloc(&dy, sizeof(float) * n_values);
        sudaMemcpyHtoD(dq, packed, blocks * BLOCK_BYTES);
        int grid = (n_values + BLOCK - 1) / BLOCK;
        void *args[] = { &dq, &dy, (void *)&n_values };
        suda_result_t r = sudaLaunchKernel(fn, grid, 1, 1, BLOCK, 1, 1, 0, NULL, args, NULL);
        if (r != SUDA_SUCCESS) { fprintf(stderr, "FAIL: dequant launch %d\n", (int)r); failures++; }
        sudaCtxSynchronize();
        sudaMemcpyDtoH(got, dy, sizeof(float) * n_values);

        int bad = 0;
        for (int i = 0; i < n_values; i++) {
            if (got[i] != ref[i]) {   /* exact: same float op on both sides */
                if (bad < 5)
                    fprintf(stderr, "  dequant[%d] got %.9g want %.9g\n",
                            i, got[i], ref[i]);
                bad++;
            }
        }
        printf("q4_0 dequant: %d/%d exact matches\n", n_values - bad, n_values);
        if (bad) failures++;
        sudaMemFree(dq); sudaMemFree(dy);
    }
    sudaModuleUnload(mod);
    free(packed); free(ref); free(got);

    sudaCtxDestroy(ctx);
    suda_shutdown();
    if (failures) {
        fprintf(stderr, "\n%d dequant test(s) FAILED\n", failures);
        return 1;
    }
    printf("Q4_0 dequant test PASSED\n");
    return 0;
}
