/*
 * test_rmsnorm.c — multi-row RMSNorm over shared memory.
 *
 * One workgroup per row.  Per row: sum(x^2) reduction -> rsqrt(mean + eps)
 * -> y[i] = x[i] * rms * gamma[i].  Uses .shared + bar.sync and the
 * rsqrt.approx.f32 intrinsic.  Every output is checked against the CPU
 * reference (|err| < 1e-4).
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

#define ROWS 16
#define N    256
#define EPS  1e-6f

static int failures;

static size_t append_sum(char *buf, size_t cap, size_t off, int n)
{
    for (int step = n / 2; step >= 1; step >>= 1)
        off += (size_t)snprintf(buf + off, cap - off,
            "    setp.lt.u32 p, lid, %d;\n"
            "    @p ld.shared.f32 a, [smem + lid*4];\n"
            "    @p ld.shared.f32 b, [smem + (lid+%d)*4];\n"
            "    @p add.f32 o, a, b;\n"
            "    @p st.shared.f32 [smem + lid*4], o;\n"
            "    bar.sync;\n", step, step);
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
        ".entry rmsnorm(\n"
        "    .param .u64 ptr_x,\n"
        "    .param .u64 ptr_g,\n"
        "    .param .u64 ptr_y,\n"
        "    .param .u32 n\n"
        ")\n"
        "{\n"
        "    .u32 lid; .u32 bx; .u32 idx; .u32 n_reg;\n"
        "    .f32 xv; .f32 gv; .f32 sq; .f32 ss; .f32 mean; .f32 rms;\n"
        "    .f32 nf; .f32 a; .f32 b; .f32 o;\n"
        "    .u64 px; .u64 pg; .u64 py; .u64 rd1;\n"
        "    .pred p;\n"
        "\n"
        "    mov.u32 lid, %%tid.x;\n"
        "    mov.u32 bx, %%ctaid.x;\n"
        "    ld.param.u32 n_reg, [n];\n"
        "    cvt.rn.f32.s32 nf, n_reg;\n"
        "    mul.lo.s32 idx, bx, n_reg;\n"
        "    add.s32 idx, idx, lid;\n"
        "    mul.wide.s32 rd1, idx, 4;\n"
        "    cvta.to.global.u64 px, ptr_x;\n"
        "    cvta.to.global.u64 pg, ptr_g;\n"
        "    cvta.to.global.u64 py, ptr_y;\n"
        "    add.s64 px, px, rd1;\n"
        "    add.s64 py, py, rd1;\n"
        "    ld.global.f32 xv, [px];\n"
        "    ld.global.f32 gv, [pg + lid*4];\n"
        "    mul.f32 sq, xv, xv;\n"
        "    st.shared.f32 [smem + lid*4], sq;\n"
        "    bar.sync;\n", n);

    off = append_sum(buf, cap, off, n);

    off += (size_t)snprintf(buf + off, cap - off,
        "    ld.shared.f32 ss, [smem];\n"
        "    bar.sync;\n"
        "    div.f32 mean, ss, nf;\n"
        "    add.f32 mean, mean, 0f358637BD;\n"
        "    rsqrt.approx.f32 rms, mean;\n"
        "    mul.f32 o, xv, rms;\n"
        "    mul.f32 o, o, gv;\n"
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
    float *g = malloc(sizeof(float) * N);
    float *y = malloc(sizeof(float) * total);
    float *ref = malloc(sizeof(float) * total);
    for (int i = 0; i < total; i++)
        x[i] = (float)((i % 31) - 15) * 0.21f + (float)(i % 5) * 0.03f;
    for (int i = 0; i < N; i++)
        g[i] = 0.5f + (float)(i % 13) * 0.1f;

    for (int r = 0; r < ROWS; r++) {
        double ss = 0.0;
        for (int i = 0; i < N; i++) ss += (double)x[r * N + i] * x[r * N + i];
        float rms = 1.0f / sqrtf((float)(ss / N) + EPS);
        for (int i = 0; i < N; i++)
            ref[r * N + i] = x[r * N + i] * rms * g[i];
    }

    char ptx[16384];
    build_ptx(ptx, sizeof(ptx), N);

    suda_module_t mod = NULL;
    suda_function_t fn = NULL;
    if (sudaModuleLoadData(&mod, ptx, strlen(ptx)) != SUDA_SUCCESS ||
        sudaModuleGetFunction(&fn, mod, "rmsnorm") != SUDA_SUCCESS) {
        fprintf(stderr, "FAIL: rmsnorm module\n");
        failures++;
    } else {
        int n_arg = N;
        void *dx = NULL, *dg = NULL, *dy = NULL;
        sudaMemAlloc(&dx, sizeof(float) * total);
        sudaMemAlloc(&dg, sizeof(float) * N);
        sudaMemAlloc(&dy, sizeof(float) * total);
        sudaMemcpyHtoD(dx, x, sizeof(float) * total);
        sudaMemcpyHtoD(dg, g, sizeof(float) * N);
        void *args[] = { &dx, &dg, &dy, (void *)&n_arg };
        suda_result_t r = sudaLaunchKernel(fn, ROWS, 1, 1, N, 1, 1, 0, NULL, args, NULL);
        if (r != SUDA_SUCCESS) { fprintf(stderr, "FAIL: rmsnorm launch %d\n", (int)r); failures++; }
        sudaCtxSynchronize();
        sudaMemcpyDtoH(y, dy, sizeof(float) * total);

        int bad = 0;
        for (int i = 0; i < total; i++) {
            if (fabsf(y[i] - ref[i]) > 1e-4f) {
                if (bad < 5)
                    fprintf(stderr, "  rmsnorm[%d] got %g want %g\n", i, y[i], ref[i]);
                bad++;
            }
        }
        printf("rmsnorm: %d/%d elements correct\n", total - bad, total);
        if (bad) failures++;
        sudaMemFree(dx); sudaMemFree(dg); sudaMemFree(dy);
    }
    sudaModuleUnload(mod);
    free(x); free(g); free(y); free(ref);

    sudaCtxDestroy(ctx);
    suda_shutdown();
    if (failures) {
        fprintf(stderr, "\n%d rmsnorm test(s) FAILED\n", failures);
        return 1;
    }
    printf("RMSNorm test PASSED\n");
    return 0;
}
