/*
 * test_loop.c — Real loop lowering test for SUDA.
 *
 * Compiles an nvcc-style counted loop (mov init; label; setp; @p bra exit;
 * body; bra label) to a structured SPIR-V loop (OpLoopMerge + OpPhi) and runs
 * it on the device.  Computes sum(0..n-1) for several n and checks every
 * result numerically.
 *
 * LGPL-3.0-or-later.
 */

#include "suda/driver.h"
#include "suda/runtime.h"
#include "suda/suda.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int failures = 0;

#define CHECK(cond, msg)                                              \
    do {                                                              \
        if (!(cond)) {                                                \
            fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__);   \
            failures++;                                               \
        }                                                             \
    } while (0)

static const char *k_loop =
    ".version 7.0\n"
    ".target smpx\n"
    ".address_size 64\n"
    "\n"
    ".entry loop_sum(.param .u32 n, .param .u64 out)\n"
    "{\n"
    "    .u32 i;\n"
    "    .u32 sum;\n"
    "    .u32 n_reg;\n"
    "    ld.param.u32 n_reg, [n];\n"
    "    mov.u32 i, 0;\n"
    "    mov.u32 sum, 0;\n"
    "$L:\n"
    "    setp.ge.u32 p, i, n_reg;\n"
    "    @p bra $END;\n"
    "    add.u32 sum, sum, i;\n"
    "    add.u32 i, i, 1;\n"
    "    bra $L;\n"
    "$END:\n"
    "    st.global.u32 [out], sum;\n"
    "    ret;\n"
    "}\n";

static int run_case(suda_function_t fn, int n, uint32_t want)
{
    void *d_out = NULL;
    if (sudaMemAlloc(&d_out, sizeof(uint32_t)) != SUDA_SUCCESS) {
        fprintf(stderr, "FAIL: sudaMemAlloc\n");
        return 1;
    }
    uint32_t got = 0xFFFFFFFFu;
    void *args[] = { &n, &d_out };
    suda_result_t r = sudaLaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, NULL, args, NULL);
    if (r != SUDA_SUCCESS) {
        fprintf(stderr, "FAIL: launch n=%d -> %d\n", n, (int)r);
        sudaMemFree(d_out);
        return 1;
    }
    sudaCtxSynchronize();
    sudaMemcpyDtoH(&got, d_out, sizeof(got));
    sudaMemFree(d_out);
    if (got != want) {
        fprintf(stderr, "FAIL: n=%d got %u want %u\n", n, got, want);
        return 1;
    }
    printf("  loop n=%-3d -> %u (correct)\n", n, got);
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
    CHECK(sudaModuleLoadData(&mod, k_loop, strlen(k_loop)) == SUDA_SUCCESS,
          "sudaModuleLoadData");
    suda_function_t fn = NULL;
    CHECK(sudaModuleGetFunction(&fn, mod, "loop_sum") == SUDA_SUCCESS,
          "sudaModuleGetFunction");

    if (fn) {
        failures += run_case(fn, 10, 45);
        failures += run_case(fn, 0, 0);
        failures += run_case(fn, 100, 4950);
    }

    sudaModuleUnload(mod);
    sudaCtxDestroy(ctx);
    suda_shutdown();

    if (failures) {
        fprintf(stderr, "\n%d loop test(s) FAILED\n", failures);
        return 1;
    }
    printf("Loop test PASSED\n");
    return 0;
}
