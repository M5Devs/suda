/*
 * test_histogram.c — 256-bin histogram via atom.global.add.u32.
 *
 * 16,384 elements across 16 blocks x 1024 threads, one atomic increment per
 * element into the matching bin.  Every one of the 256 bins is checked against
 * an exact CPU reference count.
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

static const char *k_histogram =
    ".version 9.0\n"
    ".target sm_75\n"
    ".address_size 64\n"
    ".visible .entry histogram(\n"
    "    .param .u64 hist_param_0,\n"
    "    .param .u64 hist_param_1,\n"
    "    .param .u32 hist_param_2\n"
    ")\n"
    "{\n"
    "    .reg .pred %p<4>;\n"
    "    .reg .b32 %r<16>;\n"
    "    .reg .b64 %rd<8>;\n"
    "    ld.param.u64 %rd1, [hist_param_0];\n"
    "    ld.param.u64 %rd2, [hist_param_1];\n"
    "    ld.param.u32 %r1, [hist_param_2];\n"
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
    "    ld.global.u32 %r6, [%rd3];\n"
    "    and.b32 %r7, %r6, 255;\n"
    "    mul.wide.s32 %rd6, %r7, 4;\n"
    "    add.s64 %rd4, %rd4, %rd6;\n"
    "    atom.global.add.u32 %r8, [%rd4], 1;\n"
    "$L_END:\n"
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

    const int N = 16384, BINS = 256, BLOCK = 1024, GRID = N / BLOCK;
    uint32_t *data = malloc(sizeof(uint32_t) * N);
    uint32_t *hist = malloc(sizeof(uint32_t) * BINS);
    uint32_t *ref = calloc(BINS, sizeof(uint32_t));
    for (int i = 0; i < N; i++) {
        data[i] = (uint32_t)(i * 2654435761u) ^ (uint32_t)(i << 3);
        ref[data[i] & 255u]++;
    }
    memset(hist, 0, sizeof(uint32_t) * BINS);

    suda_module_t mod = NULL;
    suda_function_t fn = NULL;
    int failures = 0;
    if (sudaModuleLoadData(&mod, k_histogram, strlen(k_histogram)) != SUDA_SUCCESS ||
        sudaModuleGetFunction(&fn, mod, "histogram") != SUDA_SUCCESS) {
        fprintf(stderr, "FAIL: histogram module\n");
        failures++;
    } else {
        void *dd = NULL, *dh = NULL;
        sudaMemAlloc(&dd, sizeof(uint32_t) * N);
        sudaMemAlloc(&dh, sizeof(uint32_t) * BINS);
        sudaMemcpyHtoD(dd, data, sizeof(uint32_t) * N);
        sudaMemcpyHtoD(dh, hist, sizeof(uint32_t) * BINS);
        void *args[] = { &dd, &dh, (void *)&N };
        suda_result_t r = sudaLaunchKernel(fn, GRID, 1, 1, BLOCK, 1, 1,
                                           0, NULL, args, NULL);
        if (r != SUDA_SUCCESS) { fprintf(stderr, "FAIL: launch %d\n", (int)r); failures++; }
        sudaCtxSynchronize();
        sudaMemcpyDtoH(hist, dh, sizeof(uint32_t) * BINS);

        int bad = 0;
        uint64_t total = 0;
        for (int b = 0; b < BINS; b++) {
            total += hist[b];
            if (hist[b] != ref[b]) {
                if (bad < 8) fprintf(stderr, "  bin %d: got %u want %u\n", b, hist[b], ref[b]);
                bad++;
            }
        }
        printf("histogram: %d/%d bins exact, total=%llu (want %d)\n",
               BINS - bad, BINS, (unsigned long long)total, N);
        if (bad || total != (uint64_t)N) failures++;
        sudaMemFree(dd); sudaMemFree(dh);
    }
    sudaModuleUnload(mod);

    free(data); free(hist); free(ref);
    sudaCtxDestroy(ctx);
    suda_shutdown();
    if (failures) {
        fprintf(stderr, "\n%d histogram check(s) FAILED\n", failures);
        return 1;
    }
    printf("Histogram test PASSED\n");
    return 0;
}
