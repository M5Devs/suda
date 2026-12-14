/*
 * test_preload.c — End-to-end libcudart drop-in registration + launch.
 *
 * Builds a fatbin embedding a real PTX kernel, wraps it the way nvcc does,
 * and drives the exact LD_PRELOAD entry points (__cudaRegisterFatBinary,
 * __cudaRegisterFunction, __cudaGetKernel, __cudaPush/PopCallConfiguration,
 * __cudaLaunchKernel, cudaMalloc/Memcpy) to run the kernel over Vulkan.
 *
 * LGPL-3.0-or-later.
 */

#include "suda/cudart_shim.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* y[i] = x[i] * 2  (entry name must match what we register) */
static const char *k_ptx =
    ".version 9.0\n"
    ".target sm_75\n"
    ".address_size 64\n"
    ".visible .entry test_kernel(\n"
    "    .param .u64 test_kernel_param_0,\n"
    "    .param .u64 test_kernel_param_1,\n"
    "    .param .u32 test_kernel_param_2\n"
    ")\n"
    "{\n"
    "    .reg .pred %p<4>;\n"
    "    .reg .f32 %f<8>;\n"
    "    .reg .b32 %r<12>;\n"
    "    .reg .b64 %rd<8>;\n"
    "    ld.param.u64 %rd1, [test_kernel_param_0];\n"
    "    ld.param.u64 %rd2, [test_kernel_param_1];\n"
    "    ld.param.u32 %r1, [test_kernel_param_2];\n"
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
    "    ld.global.f32 %f1, [%rd3];\n"
    "    add.f32 %f2, %f1, %f1;\n"
    "    st.global.f32 [%rd4], %f2;\n"
    "$L_end:\n"
    "    ret;\n"
    "}\n";

static void w16(unsigned char *p, uint16_t v) { p[0] = v & 0xff; p[1] = (v >> 8) & 0xff; }
static void w32(unsigned char *p, uint32_t v) { for (int i = 0; i < 4; i++) p[i] = (v >> (8 * i)) & 0xff; }
static void w64(unsigned char *p, uint64_t v) { for (int i = 0; i < 8; i++) p[i] = (v >> (8 * i)) & 0xff; }

static size_t build_fatbin(unsigned char *out, const char *ptx, int with_outer)
{
    size_t plen = strlen(ptx);
    size_t padded = (plen + 7) & ~(size_t)7;
    size_t ehs = 24;
    size_t entries = ehs + padded;
    size_t o = 0;
    if (with_outer) {
        w32(out + o, 0xBA55ED50u); w16(out + o + 4, 1); w16(out + o + 6, 16);
        w64(out + o + 8, 0);
        o += 16;
    }
    w32(out + o, 0xBA55ED50u); w16(out + o + 4, 1); w16(out + o + 6, 16);
    w64(out + o + 8, entries);
    o += 16;
    w16(out + o + 0, 1);
    w16(out + o + 2, 0x0101);
    w32(out + o + 4, (uint32_t)ehs);
    w32(out + o + 8, (uint32_t)padded);
    w32(out + o + 12, 0);
    w32(out + o + 16, 0);
    o += ehs;
    memcpy(out + o, ptx, plen);
    memset(out + o + plen, 0, padded - plen);
    return o + padded;
}

int main(void)
{
    int fails = 0;
    const int N = 1024, BLOCK = 256, GRID = (N + BLOCK - 1) / BLOCK;

    unsigned char *fb = malloc(16384);
    build_fatbin(fb, k_ptx, 1);
    unsigned char wrap[24];
    memset(wrap, 0, sizeof(wrap));
    w32(wrap + 0, 0x466243B1u);
    w32(wrap + 4, 1);
    w64(wrap + 8, (uint64_t)(uintptr_t)fb);

    void **handle = __cudaRegisterFatBinary(wrap);
    if (!handle) {
        fprintf(stderr, "FAIL: __cudaRegisterFatBinary returned NULL\n");
        return 1;
    }
    const void *stub = (const void *)(uintptr_t)0x1234;
    __cudaRegisterFunction(handle, stub, (char *)"test_kernel",
                           "test_kernel", 0, NULL, NULL, NULL, NULL, NULL);
    __cudaRegisterFatBinaryEnd();

    float *x = malloc(sizeof(float) * N), *y = malloc(sizeof(float) * N);
    for (int i = 0; i < N; i++) { x[i] = (float)(i % 97) * 0.5f; y[i] = -1.0f; }

    void *dx = NULL, *dy = NULL;
    if (cudaMalloc(&dx, sizeof(float) * N) != 0 ||
        cudaMalloc(&dy, sizeof(float) * N) != 0) {
        fprintf(stderr, "FAIL: cudaMalloc\n");
        return 1;
    }
    cudaMemcpy(dx, x, sizeof(float) * N, 1); /* H2D */
    cudaMemcpy(dy, x, sizeof(float) * N, 1);

    void *kernel = NULL;
    int rc = __cudaGetKernel(&kernel, stub);
    if (rc != 0 || !kernel) {
        fprintf(stderr, "FAIL: __cudaGetKernel rc=%d\n", rc);
        return 1;
    }

    void *args[] = { &dx, &dy, (void *)&N };
    /* Exercise the push/pop configuration path, then the internal launch. */
    suda_dim3 grid = { (unsigned)GRID, 1, 1 }, block = { BLOCK, 1, 1 };
    size_t shared = 0; void *stream = NULL;
    __cudaPushCallConfiguration(grid, block, 0, NULL);
    __cudaPopCallConfiguration(&grid, &block, &shared, &stream);
    rc = __cudaLaunchKernel(kernel, grid, block, args, shared, stream);
    if (rc != 0) { fprintf(stderr, "FAIL: __cudaLaunchKernel rc=%d\n", rc); fails++; }
    cudaDeviceSynchronize();
    cudaMemcpy(y, dy, sizeof(float) * N, 2); /* D2H */

    int bad = 0;
    for (int i = 0; i < N; i++)
        if (fabsf(y[i] - x[i] * 2.0f) > 1e-5f) bad++;
    printf("preload internal launch: %d/%d correct\n", N - bad, N);
    if (bad) fails++;

    /* Classic cudaLaunchKernel path. */
    for (int i = 0; i < N; i++) y[i] = -1.0f;
    cudaMemcpy(dy, x, sizeof(float) * N, 1);
    rc = cudaLaunchKernel(stub, grid, block, args, 0, NULL);
    if (rc != 0) { fprintf(stderr, "FAIL: cudaLaunchKernel rc=%d\n", rc); fails++; }
    cudaDeviceSynchronize();
    cudaMemcpy(y, dy, sizeof(float) * N, 2);
    bad = 0;
    for (int i = 0; i < N; i++)
        if (fabsf(y[i] - x[i] * 2.0f) > 1e-5f) bad++;
    printf("preload classic launch:  %d/%d correct\n", N - bad, N);
    if (bad) fails++;

    /* cudaMemset + D2H verify. */
    {
        const int MB = 1024;
        unsigned char *back = malloc(MB);
        void *dz = NULL;
        if (cudaMalloc(&dz, MB) != 0) {
            fprintf(stderr, "FAIL: cudaMalloc memset\n");
            fails++;
        } else {
            if (cudaMemset(dz, 0xAB, MB) != 0) {
                fprintf(stderr, "FAIL: cudaMemset\n");
                fails++;
            }
            cudaMemcpy(back, dz, MB, 2); /* D2H */
            int mb = 0;
            for (int i = 0; i < MB; i++) if (back[i] != 0xAB) mb++;
            printf("cudaMemset: %d/%d bytes 0xAB\n", MB - mb, MB);
            if (mb) fails++;
            cudaFree(dz);
        }
        free(back);
    }

    /* cudaMemcpy D2D. */
    {
        void *dw = NULL;
        if (cudaMalloc(&dw, sizeof(float) * N) != 0) {
            fprintf(stderr, "FAIL: cudaMalloc d2d\n");
            fails++;
        } else {
            if (cudaMemcpy(dw, dx, sizeof(float) * N, 3) != 0) {
                fprintf(stderr, "FAIL: cudaMemcpy D2D\n");
                fails++;
            }
            for (int i = 0; i < N; i++) y[i] = -1.0f;
            cudaMemcpy(y, dw, sizeof(float) * N, 2); /* D2H */
            int db = 0;
            for (int i = 0; i < N; i++) if (fabsf(y[i] - x[i]) > 1e-6f) db++;
            printf("cudaMemcpy D2D: %d/%d correct\n", N - db, N);
            if (db) fails++;
            cudaFree(dw);
        }
    }

    /* Sequential launches with a different buffer size. */
    {
        const int N2 = 4096, G2 = (N2 + BLOCK - 1) / BLOCK;
        float *x2 = malloc(sizeof(float) * N2), *y2 = malloc(sizeof(float) * N2);
        for (int i = 0; i < N2; i++) { x2[i] = (float)(i % 53) * 0.25f; y2[i] = -1.0f; }
        void *dx2 = NULL, *dy2 = NULL;
        if (cudaMalloc(&dx2, sizeof(float) * N2) != 0 ||
            cudaMalloc(&dy2, sizeof(float) * N2) != 0) {
            fprintf(stderr, "FAIL: cudaMalloc N2\n");
            fails++;
        } else {
            cudaMemcpy(dx2, x2, sizeof(float) * N2, 1);
            int n2 = N2;
            void *args2[] = { &dx2, &dy2, (void *)&n2 };
            suda_dim3 g2 = { (unsigned)G2, 1, 1 }, b2 = { BLOCK, 1, 1 };
            int rc2 = __cudaLaunchKernel(kernel, g2, b2, args2, 0, NULL);
            if (rc2 != 0) { fprintf(stderr, "FAIL: launch N2 rc=%d\n", rc2); fails++; }
            if (cudaDeviceSynchronize() != 0) { fprintf(stderr, "FAIL: sync N2\n"); fails++; }
            cudaMemcpy(y2, dy2, sizeof(float) * N2, 2);
            int sb = 0;
            for (int i = 0; i < N2; i++) if (fabsf(y2[i] - x2[i] * 2.0f) > 1e-5f) sb++;
            printf("sequential launch N=%d: %d/%d correct\n", N2, N2 - sb, N2);
            if (sb) fails++;
            cudaFree(dx2); cudaFree(dy2);
        }
        free(x2); free(y2);
    }

    cudaFree(dx); cudaFree(dy);
    free(x); free(y); free(fb);

    if (fails) {
        fprintf(stderr, "\n%d preload check(s) FAILED\n", fails);
        return 1;
    }
    printf("LD_PRELOAD registration/launch test PASSED\n");
    return 0;
}
