/*
 * test_nvcc_style.c — Regression test for nvcc-style PTX syntax.
 *
 * Mirrors the shape of real `nvcc --ptx` output: `.visible .entry`, register
 * array declarations (`.reg .b32 %r<6>;`), `ld.param.u64 %rd, [param]` before
 * `cvta.to.global`, an early-exit `@%p bra $L`, and `fma.rn.f32`.  Verifies the
 * parser lowers it to correct SPIR-V and the kernel computes a*x+y.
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

static int failures = 0;

static const char *k_saxpy_nv =
    ".version 9.0\n"
    ".target sm_75\n"
    ".address_size 64\n"
    "\n"
    ".visible .entry saxpy_nv(\n"
    "    .param .f32 saxpy_param_0,\n"
    "    .param .u64 saxpy_param_1,\n"
    "    .param .u64 saxpy_param_2,\n"
    "    .param .u32 saxpy_param_3\n"
    ")\n"
    "{\n"
    "    .reg .pred %p<2>;\n"
    "    .reg .f32 %f<5>;\n"
    "    .reg .b32 %r<6>;\n"
    "    .reg .b64 %rd<8>;\n"
    "\n"
    "    ld.param.f32 %f1, [saxpy_param_0];\n"
    "    ld.param.u64 %rd1, [saxpy_param_1];\n"
    "    ld.param.u64 %rd2, [saxpy_param_2];\n"
    "    ld.param.u32 %r2, [saxpy_param_3];\n"
    "    mov.u32 %r3, %ctaid.x;\n"
    "    mov.u32 %r4, %ntid.x;\n"
    "    mov.u32 %r5, %tid.x;\n"
    "    mad.lo.s32 %r1, %r3, %r4, %r5;\n"
    "    setp.ge.s32 %p1, %r1, %r2;\n"
    "    @%p1 bra $L__END;\n"
    "    cvta.to.global.u64 %rd3, %rd2;\n"
    "    cvta.to.global.u64 %rd4, %rd1;\n"
    "    mul.wide.s32 %rd5, %r1, 4;\n"
    "    add.s64 %rd6, %rd4, %rd5;\n"
    "    ld.global.f32 %f2, [%rd6];\n"
    "    add.s64 %rd7, %rd3, %rd5;\n"
    "    ld.global.f32 %f3, [%rd7];\n"
    "    fma.rn.f32 %f4, %f2, %f1, %f3;\n"
    "    st.global.f32 [%rd7], %f4;\n"
    "$L__END:\n"
    "    ret;\n"
    "}\n";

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
    if (sudaCtxCreate(&ctx, 0, NULL) != SUDA_SUCCESS) {
        fprintf(stderr, "FAIL: sudaCtxCreate\n");
        suda_shutdown();
        return 1;
    }

    suda_module_t mod = NULL;
    if (sudaModuleLoadData(&mod, k_saxpy_nv, strlen(k_saxpy_nv)) != SUDA_SUCCESS) {
        fprintf(stderr, "FAIL: sudaModuleLoadData (nvcc-style PTX)\n");
        failures++;
    }
    suda_function_t fn = NULL;
    if (sudaModuleGetFunction(&fn, mod, "saxpy_nv") != SUDA_SUCCESS) {
        fprintf(stderr, "FAIL: sudaModuleGetFunction\n");
        failures++;
    }

    const int N = 1000;
    const float a = 2.0f;
    float *x = malloc(sizeof(float) * N);
    float *y = malloc(sizeof(float) * N);
    float *ref = malloc(sizeof(float) * N);
    if (!x || !y || !ref) { failures++; goto done; }
    for (int i = 0; i < N; i++) {
        x[i] = (float)(i % 29) - 14.0f;
        y[i] = (float)(i % 7);
        ref[i] = a * x[i] + y[i];
    }

    void *dx = NULL, *dy = NULL;
    if (sudaMemAlloc(&dx, sizeof(float) * N) != SUDA_SUCCESS ||
        sudaMemAlloc(&dy, sizeof(float) * N) != SUDA_SUCCESS) {
        fprintf(stderr, "FAIL: sudaMemAlloc\n");
        failures++;
        goto done;
    }
    sudaMemcpyHtoD(dx, x, sizeof(float) * N);
    sudaMemcpyHtoD(dy, y, sizeof(float) * N);

    int block = 256, grid = (N + block - 1) / block;
    void *args[] = { (void *)&a, &dx, &dy, (void *)&N };
    suda_result_t r = sudaLaunchKernel(fn, grid, 1, 1, block, 1, 1,
                                       0, NULL, args, NULL);
    if (r != SUDA_SUCCESS) {
        fprintf(stderr, "FAIL: launch -> %d\n", (int)r);
        failures++;
        goto done;
    }
    sudaCtxSynchronize();
    sudaMemcpyDtoH(y, dy, sizeof(float) * N);

    int bad = 0;
    for (int i = 0; i < N; i++)
        if (fabsf(y[i] - ref[i]) > 1e-4f) {
            if (bad < 5)
                fprintf(stderr, "  y[%d] got %f want %f\n", i, y[i], ref[i]);
            bad++;
        }
    printf("nvcc-style SAXPY: %d/%d correct (a=%g, N=%d)\n", N - bad, N, a, N);
    if (bad) failures++;

done:
    if (dx) sudaMemFree(dx);
    if (dy) sudaMemFree(dy);
    free(x); free(y); free(ref);
    sudaModuleUnload(mod);
    sudaCtxDestroy(ctx);
    suda_shutdown();
    if (failures) {
        fprintf(stderr, "\n%d nvcc-style test(s) FAILED\n", failures);
        return 1;
    }
    printf("nvcc-style PTX test PASSED\n");
    return 0;
}
