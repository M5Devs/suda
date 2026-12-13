/*
 * test_sgemm_tiled.c — 2D tiled SGEMM end-to-end test for SUDA.
 *
 * A hand-written, nvcc-style SGEMM kernel using 16x16 shared-memory tiles,
 * 64-bit pointer arithmetic (cvta.to.global + mul.wide.s32 + add.s64) and a
 * real k-loop (OpLoopMerge/OpPhi).  C = A * B with A:MxK, B:KxN, C:MxN.
 * Every output element is checked against a host reference.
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

#define TILE 16

static int failures = 0;

#define CHECK(cond, msg)                                              \
    do {                                                              \
        if (!(cond)) {                                                \
            fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__);   \
            failures++;                                               \
        }                                                             \
    } while (0)

static const char *k_sgemm =
    ".version 7.0\n"
    ".target smpx\n"
    ".address_size 64\n"
    "\n"
    ".shared .f32 As[256];\n"
    ".shared .f32 Bs[256];\n"
    "\n"
    ".entry sgemm(\n"
    "    .param .u64 ptrA,\n"
    "    .param .u64 ptrB,\n"
    "    .param .u64 ptrC,\n"
    "    .param .u32 M,\n"
    "    .param .u32 N,\n"
    "    .param .u32 K\n"
    ")\n"
    "{\n"
    "    .u32 tx; .u32 ty; .u32 bx; .u32 by;\n"
    "    .u32 row; .u32 col; .u32 idx; .u32 s_idx;\n"
    "    .u32 n_reg; .u32 k_reg;\n"
    "    .u32 k; .u32 ai; .u32 bi; .u32 c_idx;\n"
    "    .f32 av; .f32 bv; .f32 acc;\n"
    "    .u64 gA; .u64 gB; .u64 gC;\n"
    "    .u64 pa; .u64 pb; .u64 pc;\n"
    "    .u64 rd1; .u64 rd2; .u64 rd3;\n"
    "    .pred pk;\n"
    "\n"
    "    mov.u32 tx, %tid.x;\n"
    "    mov.u32 ty, %tid.y;\n"
    "    mov.u32 bx, %ctaid.x;\n"
    "    mov.u32 by, %ctaid.y;\n"
    "    ld.param.u32 n_reg, [N];\n"
    "    ld.param.u32 k_reg, [K];\n"
    "\n"
    "    cvta.to.global.u64 gA, ptrA;\n"
    "    cvta.to.global.u64 gB, ptrB;\n"
    "    cvta.to.global.u64 gC, ptrC;\n"
    "\n"
    "    mad.lo.s32 row, by, 16, ty;\n"
    "    mad.lo.s32 col, bx, 16, tx;\n"
    "\n"
    "    mul.lo.s32 idx, row, k_reg;\n"
    "    add.s32 idx, idx, tx;\n"
    "    mul.wide.s32 rd1, idx, 4;\n"
    "    add.s64 pa, gA, rd1;\n"
    "    ld.global.f32 av, [pa];\n"
    "    mad.lo.s32 s_idx, ty, 16, tx;\n"
    "    st.shared.f32 [As + s_idx*4], av;\n"
    "\n"
    "    mul.lo.s32 idx, ty, n_reg;\n"
    "    add.s32 idx, idx, col;\n"
    "    mul.wide.s32 rd2, idx, 4;\n"
    "    add.s64 pb, gB, rd2;\n"
    "    ld.global.f32 bv, [pb];\n"
    "    st.shared.f32 [Bs + s_idx*4], bv;\n"
    "\n"
    "    bar.sync;\n"
    "\n"
    "    mov.f32 acc, 0f00000000;\n"
    "    mov.u32 k, 0;\n"
    "$KLOOP:\n"
    "    setp.ge.u32 pk, k, k_reg;\n"
    "    @pk bra $KDONE;\n"
    "    mad.lo.s32 ai, ty, 16, k;\n"
    "    ld.shared.f32 av, [As + ai*4];\n"
    "    mad.lo.s32 bi, k, 16, tx;\n"
    "    ld.shared.f32 bv, [Bs + bi*4];\n"
    "    fma.f32 acc, av, bv, acc;\n"
    "    add.u32 k, k, 1;\n"
    "    bra $KLOOP;\n"
    "$KDONE:\n"
    "    mul.lo.s32 c_idx, row, n_reg;\n"
    "    add.s32 c_idx, c_idx, col;\n"
    "    mul.wide.s32 rd3, c_idx, 4;\n"
    "    add.s64 pc, gC, rd3;\n"
    "    st.global.f32 [pc], acc;\n"
    "    ret;\n"
    "}\n";

static int run_case(suda_function_t fn, int M, int N, int K)
{
    size_t asz = (size_t)M * K * sizeof(float);
    size_t bsz = (size_t)K * N * sizeof(float);
    size_t csz = (size_t)M * N * sizeof(float);

    float *A = malloc(asz), *B = malloc(bsz);
    float *C = calloc(1, csz), *R = malloc(csz);
    if (!A || !B || !C || !R) { free(A); free(B); free(C); free(R); return 1; }

    for (int i = 0; i < M * K; i++) A[i] = (float)((i % 13) - 6) * 0.25f;
    for (int i = 0; i < K * N; i++) B[i] = (float)((i % 11) - 5) * 0.5f;

    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            float acc = 0.0f;
            for (int kk = 0; kk < K; kk++)
                acc += A[i * K + kk] * B[kk * N + j];
            R[i * N + j] = acc;
        }

    void *dA = NULL, *dB = NULL, *dC = NULL;
    if (sudaMemAlloc(&dA, asz) != SUDA_SUCCESS ||
        sudaMemAlloc(&dB, bsz) != SUDA_SUCCESS ||
        sudaMemAlloc(&dC, csz) != SUDA_SUCCESS) {
        fprintf(stderr, "FAIL: alloc\n");
        free(A); free(B); free(C); free(R);
        return 1;
    }
    sudaMemcpyHtoD(dA, A, asz);
    sudaMemcpyHtoD(dB, B, bsz);

    int gridX = N / TILE, gridY = M / TILE;
    void *args[] = { &dA, &dB, &dC, &M, &N, &K };
    suda_result_t r = sudaLaunchKernel(fn, gridX, gridY, 1, TILE, TILE, 1,
                                       0, NULL, args, NULL);
    if (r != SUDA_SUCCESS) {
        fprintf(stderr, "FAIL: launch %dx%d K=%d -> %d\n", M, N, K, (int)r);
        failures++;
        sudaMemFree(dA); sudaMemFree(dB); sudaMemFree(dC);
        free(A); free(B); free(C); free(R);
        return 1;
    }
    sudaCtxSynchronize();
    sudaMemcpyDtoH(C, dC, csz);

    int bad = 0;
    for (int i = 0; i < M * N; i++) {
        if (fabsf(C[i] - R[i]) > 1e-3f) {
            if (bad < 5)
                fprintf(stderr, "  C[%d] got %f want %f\n", i, C[i], R[i]);
            bad++;
        }
    }
    printf("  SGEMM %dx%dx%d: %d/%d correct\n", M, N, K, M * N - bad, M * N);
    if (bad) failures++;

    sudaMemFree(dA); sudaMemFree(dB); sudaMemFree(dC);
    free(A); free(B); free(C); free(R);
    return 0;
}

int main(void)
{
    if (sudaInit(0) != SUDA_SUCCESS) {
        fprintf(stderr, "SKIP: sudaInit failed\n");
        return 0;
    }
    int count = 0;
    sudaGetDeviceCount(&count);
    if (count < 1) { suda_shutdown(); return 0; }

    suda_context_t ctx = NULL;
    CHECK(sudaCtxCreate(&ctx, 0, NULL) == SUDA_SUCCESS, "sudaCtxCreate");

    suda_module_t mod = NULL;
    CHECK(sudaModuleLoadData(&mod, k_sgemm, strlen(k_sgemm)) == SUDA_SUCCESS,
          "sudaModuleLoadData");
    suda_function_t fn = NULL;
    CHECK(sudaModuleGetFunction(&fn, mod, "sgemm") == SUDA_SUCCESS,
          "sudaModuleGetFunction");

    if (fn) {
        run_case(fn, 16, 16, 16);
        run_case(fn, 32, 32, 16);
        run_case(fn, 32, 16, 16);
    }

    sudaModuleUnload(mod);
    sudaCtxDestroy(ctx);
    suda_shutdown();

    if (failures) {
        fprintf(stderr, "\n%d SGEMM test(s) FAILED\n", failures);
        return 1;
    }
    printf("Tiled SGEMM test PASSED\n");
    return 0;
}
