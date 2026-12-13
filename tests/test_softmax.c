/*
 * test_softmax.c — multi-row softmax over shared memory.
 *
 * One workgroup per row (grid.x = rows, block.x = n).  Each row does:
 *   max reduction -> exp (ex2.approx after scaling by log2 e) -> sum
 *   reduction -> normalize (div).
 * Reductions use .shared memory + bar.sync.  Every output is checked against
 * the CPU softmax (|err| < 1e-4) and each row must sum to 1.0.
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

#define ROWS  16
#define N     256

static int failures;

/* Build a log2(N) unrolled tree reduction over .shared smem. */
static size_t append_reduction(char *buf, size_t cap, size_t off, int n,
                               const char *op)
{
    for (int step = n / 2; step >= 1; step >>= 1)
        off += (size_t)snprintf(buf + off, cap - off,
            "    setp.lt.u32 p, lid, %d;\n"
            "    @p ld.shared.f32 a, [smem + lid*4];\n"
            "    @p ld.shared.f32 b, [smem + (lid+%d)*4];\n"
            "    @p %s o, a, b;\n"
            "    @p st.shared.f32 [smem + lid*4], o;\n"
            "    bar.sync;\n", step, step, op);
    return off;
}

static void build_ptx(char *buf, size_t cap, int n)
{
    size_t off = 0;
    off += (size_t)snprintf(buf + off, cap - off,
        ".version 7.0\n"
        ".target smpx\n"
        ".address_size 64\n"
        "\n"
        ".shared .f32 smem[%d];\n"
        "\n"
        ".entry softmax(\n"
        "    .param .u64 ptr_x,\n"
        "    .param .u64 ptr_y,\n"
        "    .param .u32 n\n"
        ")\n"
        "{\n"
        "    .u32 lid; .u32 bx; .u32 idx; .u32 n_reg;\n"
        "    .f32 xv; .f32 mx; .f32 e; .f32 s; .f32 t; .f32 a; .f32 b; .f32 o;\n"
        "    .u64 px; .u64 py; .u64 rd1;\n"
        "    .pred p;\n"
        "\n"
        "    mov.u32 lid, %%tid.x;\n"
        "    mov.u32 bx, %%ctaid.x;\n"
        "    ld.param.u32 n_reg, [n];\n"
        "    mul.lo.s32 idx, bx, n_reg;\n"
        "    add.s32 idx, idx, lid;\n"
        "    mul.wide.s32 rd1, idx, 4;\n"
        "    cvta.to.global.u64 px, ptr_x;\n"
        "    cvta.to.global.u64 py, ptr_y;\n"
        "    add.s64 px, px, rd1;\n"
        "    add.s64 py, py, rd1;\n"
        "    ld.global.f32 xv, [px];\n"
        "    st.shared.f32 [smem + lid*4], xv;\n"
        "    bar.sync;\n", n);

    off = append_reduction(buf, cap, off, n, "max.f32");

    off += (size_t)snprintf(buf + off, cap - off,
        "    ld.shared.f32 mx, [smem];\n"
        "    bar.sync;\n"
        "    sub.f32 t, xv, mx;\n"
        "    mul.f32 t, t, 0f3FB8AA3B;\n"
        "    ex2.approx.f32 e, t;\n"
        "    st.shared.f32 [smem + lid*4], e;\n"
        "    bar.sync;\n");

    off = append_reduction(buf, cap, off, n, "add.f32");

    off += (size_t)snprintf(buf + off, cap - off,
        "    ld.shared.f32 s, [smem];\n"
        "    bar.sync;\n"
        "    div.f32 o, e, s;\n"
        "    st.global.f32 [py], o;\n"
        "    ret;\n"
        "}\n");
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

    const int total = ROWS * N;
    float *x = malloc(sizeof(float) * total);
    float *y = malloc(sizeof(float) * total);
    float *ref = malloc(sizeof(float) * total);
    for (int i = 0; i < total; i++)
        x[i] = (float)((i % 23) - 11) * 0.37f + (float)(i % 7) * 0.05f;

    for (int r = 0; r < ROWS; r++) {
        float *row = x + r * N;
        float mx = row[0];
        for (int i = 1; i < N; i++) if (row[i] > mx) mx = row[i];
        double sum = 0.0;
        for (int i = 0; i < N; i++) { ref[r * N + i] = expf(row[i] - mx); sum += ref[r * N + i]; }
        for (int i = 0; i < N; i++) ref[r * N + i] = (float)(ref[r * N + i] / sum);
    }

    char ptx[16384];
    build_ptx(ptx, sizeof(ptx), N);

    suda_module_t mod = NULL;
    suda_function_t fn = NULL;
    if (sudaModuleLoadData(&mod, ptx, strlen(ptx)) != SUDA_SUCCESS ||
        sudaModuleGetFunction(&fn, mod, "softmax") != SUDA_SUCCESS) {
        fprintf(stderr, "FAIL: softmax module\n");
        failures++;
    } else {
        int n_arg = N;
        void *dx = NULL, *dy = NULL;
        sudaMemAlloc(&dx, sizeof(float) * total);
        sudaMemAlloc(&dy, sizeof(float) * total);
        sudaMemcpyHtoD(dx, x, sizeof(float) * total);
        void *args[] = { &dx, &dy, (void *)&n_arg };
        suda_result_t r = sudaLaunchKernel(fn, ROWS, 1, 1, N, 1, 1, 0, NULL, args, NULL);
        if (r != SUDA_SUCCESS) { fprintf(stderr, "FAIL: softmax launch %d\n", (int)r); failures++; }
        sudaCtxSynchronize();
        sudaMemcpyDtoH(y, dy, sizeof(float) * total);

        int bad = 0, badsum = 0;
        for (int r = 0; r < ROWS; r++) {
            double sum = 0.0;
            for (int i = 0; i < N; i++) {
                float d = fabsf(y[r * N + i] - ref[r * N + i]);
                if (d > 1e-4f) {
                    if (bad < 5)
                        fprintf(stderr, "  softmax[%d][%d] got %g want %g\n",
                                r, i, y[r * N + i], ref[r * N + i]);
                    bad++;
                }
                sum += y[r * N + i];
            }
            if (fabs(sum - 1.0) > 1e-4) badsum++;
        }
        printf("softmax: %d/%d elements correct, %d/%d rows sum to 1.0\n",
               total - bad, total, ROWS - badsum, ROWS);
        if (bad || badsum) failures++;
        sudaMemFree(dx); sudaMemFree(dy);
    }
    sudaModuleUnload(mod);
    free(x); free(y); free(ref);

    sudaCtxDestroy(ctx);
    suda_shutdown();
    if (failures) {
        fprintf(stderr, "\n%d softmax test(s) FAILED\n", failures);
        return 1;
    }
    printf("Softmax test PASSED\n");
    return 0;
}
