/*
 * test_spirv_validation.c — SPIR-V validation test.
 *
 * Compiles several representative PTX kernels (vector-add, SAXPY with fma,
 * vector-multiply, and a shared-memory + barrier reduction) to SPIR-V via
 * suda_ptx2spv_compile, checks the binary structure of each, and runs
 * `spirv-val` on every emitted binary (AGENTS.md rule #4).
 *
 * Fails loudly on any error.
 *
 * LGPL-3.0-or-later.
 */

#include "suda/ptx2spv.h"

#include "transformer_ptx.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>

static int failures = 0;

#define CHECK(cond, msg)                                              \
    do {                                                              \
        if (!(cond)) {                                                \
            fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__);   \
            failures++;                                               \
        }                                                             \
    } while (0)

static const char *k_vector_add =
    ".version 7.0\n.target smpx\n.address_size 64\n"
    ".entry vector_add(.param .u64 a, .param .u64 b, .param .u64 c, .param .u32 n)\n"
    "{\n .u32 tid; .u32 nr;\n mov.u32 tid, %tid.x;\n ld.param.u32 nr, [n];\n"
    " setp.ge.u32 p, tid, nr;\n @p ret;\n"
    " ld.global.f32 %f1, [a + tid*4];\n ld.global.f32 %f2, [b + tid*4];\n"
    " add.f32 %f3, %f1, %f2;\n st.global.f32 [c + tid*4], %f3;\n ret;\n}\n";

static const char *k_saxpy =
    ".version 7.0\n.target smpx\n.address_size 64\n"
    ".entry saxpy(.param .f32 s, .param .u64 x, .param .u64 y, .param .u32 n)\n"
    "{\n .u32 tid; .u32 nr;\n mov.u32 tid, %tid.x;\n ld.param.u32 nr, [n];\n"
    " setp.ge.u32 p, tid, nr;\n @p ret;\n"
    " ld.global.f32 %f1, [x + tid*4];\n ld.global.f32 %f2, [y + tid*4];\n"
    " fma.f32 %f3, %f1, s, %f2;\n st.global.f32 [y + tid*4], %f3;\n ret;\n}\n";

static const char *k_mul =
    ".version 7.0\n.target smpx\n.address_size 64\n"
    ".entry vm(.param .u64 a, .param .u64 b, .param .u64 c, .param .u32 n)\n"
    "{\n .u32 tid; .u32 nr;\n mov.u32 tid, %tid.x;\n ld.param.u32 nr, [n];\n"
    " setp.ge.u32 p, tid, nr;\n @p ret;\n"
    " ld.global.f32 %f1, [a + tid*4];\n ld.global.f32 %f2, [b + tid*4];\n"
    " mul.f32 %f3, %f1, %f2;\n st.global.f32 [c + tid*4], %f3;\n ret;\n}\n";

static const char *k_multi =
    ".version 7.0\n.target smpx\n.address_size 64\n"
    ".entry multi_block(.param .u64 a, .param .u64 b, .param .u64 c, .param .u32 n)\n"
    "{\n .u32 tid; .u32 cx; .u32 cy; .u32 nx; .u32 ntid; .u32 nr; .u32 lin; .u32 gid;\n"
    " mov.u32 tid, %tid.x;\n mov.u32 cx, %ctaid.x;\n mov.u32 cy, %ctaid.y;\n"
    " mov.u32 nx, %nctaid.x;\n mov.u32 ntid, %ntid.x;\n ld.param.u32 nr, [n];\n"
    " mad.lo.s32 lin, cy, nx, cx;\n mad.lo.s32 gid, lin, ntid, tid;\n"
    " setp.ge.u32 p, gid, nr;\n @p ret;\n"
    " ld.global.f32 %f1, [a + gid*4];\n ld.global.f32 %f2, [b + gid*4];\n"
    " add.f32 %f3, %f1, %f2;\n st.global.f32 [c + gid*4], %f3;\n ret;\n}\n";

static const char *k_loop =
    ".version 7.0\n.target smpx\n.address_size 64\n"
    ".entry loop_sum(.param .u32 n, .param .u64 out)\n"
    "{\n .u32 i; .u32 sum; .u32 n_reg;\n"
    " ld.param.u32 n_reg, [n];\n mov.u32 i, 0;\n mov.u32 sum, 0;\n"
    "$L:\n setp.ge.u32 p, i, n_reg;\n @p bra $END;\n"
    " add.u32 sum, sum, i;\n add.u32 i, i, 1;\n bra $L;\n"
    "$END:\n st.global.u32 [out], sum;\n ret;\n}\n";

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

static const char *k_nvcc_saxpy =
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

static const char *k_reduce =
    ".version 7.0\n.target smpx\n.address_size 64\n"
    ".shared .f32 smem[256];\n"
    ".entry red(.param .u64 in, .param .u64 out)\n"
    "{\n .u32 lid;\n mov.u32 lid, %tid.x;\n"
    " ld.global.f32 %f0, [in + lid*4];\n st.shared.f32 [smem + lid*4], %f0;\n"
    " bar.sync;\n"
    " setp.lt.u32 p, lid, 128;\n"
    " @p ld.shared.f32 %f1, [smem + lid*4];\n"
    " @p ld.shared.f32 %f2, [smem + (lid+128)*4];\n"
    " @p add.f32 %f3, %f1, %f2;\n"
    " @p st.shared.f32 [smem + lid*4], %f3;\n"
    " bar.sync;\n"
    " setp.eq.u32 p, lid, 0;\n"
    " @p ld.shared.f32 %f9, [smem];\n"
    " @p st.global.f32 [out], %f9;\n ret;\n}\n";


static const char *k_control_flow =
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

static const char *k_scale =
    ".version 9.0\n"
    ".target sm_75\n"
    ".address_size 64\n"
    ".visible .entry scale(\n"
    "    .param .u64 scale_param_0,\n"
    "    .param .u64 scale_param_1,\n"
    "    .param .u32 scale_param_2\n"
    ")\n"
    "{\n"
    "    .reg .pred %p<4>;\n"
    "    .reg .f32 %f<8>;\n"
    "    .reg .b32 %r<12>;\n"
    "    .reg .b64 %rd<8>;\n"
    "    ld.param.u64 %rd1, [scale_param_0];\n"
    "    ld.param.u64 %rd2, [scale_param_1];\n"
    "    ld.param.u32 %r1, [scale_param_2];\n"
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
    "    ld.global.f32 %f1, [%rd3];\n"
    "    add.f32 %f2, %f1, %f1;\n"
    "    st.global.f32 [%rd4], %f2;\n"
    "$L_END:\n"
    "    ret;\n"
    "}\n";
static const char *k_math =
    ".version 9.0\n"
    ".target sm_75\n"
    ".address_size 64\n"
    ".visible .entry test_math(\n"
    "    .param .u64 test_math_param_0,\n"
    "    .param .u64 test_math_param_1,\n"
    "    .param .u32 test_math_param_2\n"
    ")\n"
    "{\n"
    "    .reg .pred %p<2>;\n"
    "    .reg .f32 %f<16>;\n"
    "    .reg .b32 %r<12>;\n"
    "    .reg .b64 %rd<8>;\n"
    "    ld.param.u64 %rd1, [test_math_param_0];\n"
    "    ld.param.u64 %rd2, [test_math_param_1];\n"
    "    ld.param.u32 %r1, [test_math_param_2];\n"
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
    "    mul.wide.s32 %rd6, %r5, 32;\n"
    "    add.s64 %rd4, %rd4, %rd6;\n"
    "    ld.global.f32 %f1, [%rd3];\n"
    "    ex2.approx.f32 %f2, %f1;\n"
    "    lg2.approx.f32 %f3, %f1;\n"
    "    sqrt.rn.f32 %f4, %f1;\n"
    "    rsqrt.approx.f32 %f5, %f1;\n"
    "    abs.f32 %f6, %f1;\n"
    "    max.f32 %f7, %f1, 0f3F000000;\n"
    "    min.f32 %f8, %f1, 0f3F000000;\n"
    "    div.rn.f32 %f9, 0f3F800000, %f1;\n"
    "    st.global.f32 [%rd4], %f2;\n"
    "    st.global.f32 [%rd4+4], %f3;\n"
    "    st.global.f32 [%rd4+8], %f4;\n"
    "    st.global.f32 [%rd4+12], %f5;\n"
    "    st.global.f32 [%rd4+16], %f6;\n"
    "    st.global.f32 [%rd4+20], %f7;\n"
    "    st.global.f32 [%rd4+24], %f8;\n"
    "    st.global.f32 [%rd4+28], %f9;\n"
    "$L_end:\n"
    "    ret;\n"
    "}\n";

static const char *k_subword =
    ".version 9.0\n"
    ".target sm_75\n"
    ".address_size 64\n"
    ".visible .entry test_subword(\n"
    "    .param .u64 test_subword_param_0,\n"
    "    .param .u64 test_subword_param_1,\n"
    "    .param .u32 test_subword_param_2\n"
    ")\n"
    "{\n"
    "    .reg .pred %p<2>;\n"
    "    .reg .b32 %r<16>;\n"
    "    .reg .b64 %rd<8>;\n"
    "    ld.param.u64 %rd1, [test_subword_param_0];\n"
    "    ld.param.u64 %rd2, [test_subword_param_1];\n"
    "    ld.param.u32 %r1, [test_subword_param_2];\n"
    "    mov.u32 %r2, %ctaid.x;\n"
    "    mov.u32 %r3, %ntid.x;\n"
    "    mov.u32 %r4, %tid.x;\n"
    "    mad.lo.s32 %r5, %r2, %r3, %r4;\n"
    "    setp.ge.s32 %p1, %r5, %r1;\n"
    "    @%p1 bra $L_end;\n"
    "    cvta.to.global.u64 %rd3, %rd1;\n"
    "    cvta.to.global.u64 %rd4, %rd2;\n"
    "    mul.wide.s32 %rd5, %r5, 8;\n"
    "    add.s64 %rd3, %rd3, %rd5;\n"
    "    mul.wide.s32 %rd6, %r5, 16;\n"
    "    add.s64 %rd4, %rd4, %rd6;\n"
    "    ld.global.u8 %r10, [%rd3];\n"
    "    ld.global.s8 %r11, [%rd3+1];\n"
    "    ld.global.u16 %r12, [%rd3+2];\n"
    "    ld.global.s16 %r13, [%rd3+4];\n"
    "    st.global.u32 [%rd4], %r10;\n"
    "    st.global.u32 [%rd4+4], %r11;\n"
    "    st.global.u32 [%rd4+8], %r12;\n"
    "    st.global.u32 [%rd4+12], %r13;\n"
    "$L_end:\n"
    "    ret;\n"
    "}\n";

static const char *k_softmax_val =
    ".version 7.0\n"
    ".target smpx\n"
    ".address_size 64\n"
    ".shared .f32 smem[4];\n"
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
    "    mov.u32 lid, %tid.x;\n"
    "    mov.u32 bx, %ctaid.x;\n"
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
    "    bar.sync;\n"
    "    setp.lt.u32 p, lid, 2;\n"
    "    @p ld.shared.f32 a, [smem + lid*4];\n"
    "    @p ld.shared.f32 b, [smem + (lid+2)*4];\n"
    "    @p max.f32 o, a, b;\n"
    "    @p st.shared.f32 [smem + lid*4], o;\n"
    "    bar.sync;\n"
    "    setp.lt.u32 p, lid, 1;\n"
    "    @p ld.shared.f32 a, [smem + lid*4];\n"
    "    @p ld.shared.f32 b, [smem + (lid+1)*4];\n"
    "    @p max.f32 o, a, b;\n"
    "    @p st.shared.f32 [smem + lid*4], o;\n"
    "    bar.sync;\n"
    "    ld.shared.f32 mx, [smem];\n"
    "    bar.sync;\n"
    "    sub.f32 t, xv, mx;\n"
    "    mul.f32 t, t, 0f3FB8AA3B;\n"
    "    ex2.approx.f32 e, t;\n"
    "    st.shared.f32 [smem + lid*4], e;\n"
    "    bar.sync;\n"
    "    setp.lt.u32 p, lid, 2;\n"
    "    @p ld.shared.f32 a, [smem + lid*4];\n"
    "    @p ld.shared.f32 b, [smem + (lid+2)*4];\n"
    "    @p add.f32 o, a, b;\n"
    "    @p st.shared.f32 [smem + lid*4], o;\n"
    "    bar.sync;\n"
    "    setp.lt.u32 p, lid, 1;\n"
    "    @p ld.shared.f32 a, [smem + lid*4];\n"
    "    @p ld.shared.f32 b, [smem + (lid+1)*4];\n"
    "    @p add.f32 o, a, b;\n"
    "    @p st.shared.f32 [smem + lid*4], o;\n"
    "    bar.sync;\n"
    "    ld.shared.f32 s, [smem];\n"
    "    bar.sync;\n"
    "    div.f32 o, e, s;\n"
    "    st.global.f32 [py], o;\n"
    "    ret;\n"
    "}\n";

static const char *k_dequant_val =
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

static const char *k_rmsnorm_val =
    ".version 7.0\n"
    ".target smpx\n"
    ".address_size 64\n"
    ".shared .f32 smem[4];\n"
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
    "    mov.u32 lid, %tid.x;\n"
    "    mov.u32 bx, %ctaid.x;\n"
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
    "    bar.sync;\n"
    "    setp.lt.u32 p, lid, 2;\n"
    "    @p ld.shared.f32 a, [smem + lid*4];\n"
    "    @p ld.shared.f32 b, [smem + (lid+2)*4];\n"
    "    @p add.f32 o, a, b;\n"
    "    @p st.shared.f32 [smem + lid*4], o;\n"
    "    bar.sync;\n"
    "    setp.lt.u32 p, lid, 1;\n"
    "    @p ld.shared.f32 a, [smem + lid*4];\n"
    "    @p ld.shared.f32 b, [smem + (lid+1)*4];\n"
    "    @p add.f32 o, a, b;\n"
    "    @p st.shared.f32 [smem + lid*4], o;\n"
    "    bar.sync;\n"
    "    ld.shared.f32 ss, [smem];\n"
    "    bar.sync;\n"
    "    div.f32 mean, ss, nf;\n"
    "    add.f32 mean, mean, 0f358637BD;\n"
    "    rsqrt.approx.f32 rms, mean;\n"
    "    mul.f32 o, xv, rms;\n"
    "    mul.f32 o, o, gv;\n"
    "    st.global.f32 [py], o;\n"
    "    ret;\n"
    "}\n";

static const char *k_pred_val =
    ".version 9.0\n"
    ".target sm_75\n"
    ".address_size 64\n"
    ".visible .entry predtest(\n"
    "    .param .u64 p0,\n"
    "    .param .u64 p1,\n"
    "    .param .u32 p2\n"
    ")\n"
    "{\n"
    "    .reg .pred %p<4>;\n"
    "    .reg .b32 %r<12>;\n"
    "    .reg .b64 %rd<6>;\n"
    "    ld.param.u64 %rd1, [p0];\n"
    "    ld.param.u64 %rd2, [p1];\n"
    "    ld.param.u32 %r1, [p2];\n"
    "    mov.u32 %r2, %tid.x;\n"
    "    setp.ge.s32 %p1, %r2, %r1;\n"
    "    @%p1 bra $L_end;\n"
    "    cvta.to.global.u64 %rd3, %rd1;\n"
    "    cvta.to.global.u64 %rd4, %rd2;\n"
    "    mul.wide.s32 %rd5, %r2, 4;\n"
    "    add.s64 %rd3, %rd3, %rd5;\n"
    "    ld.global.u32 %r3, [%rd3];\n"
    "    mov.u32 %r4, 111;\n"
    "    and.b32 %r5, %r3, 1;\n"
    "    setp.ne.s32 %p2, %r5, 0;\n"
    "    @%p2 mov.b32 %r4, 222;\n"
    "    mov.u32 %r6, %r3;\n"
    "    @%p2 add.s32 %r6, %r6, 1000;\n"
    "    add.s64 %rd4, %rd4, %rd5;\n"
    "    st.global.u32 [%rd4], %r4;\n"
    "    @%p2 st.global.u32 [%rd4+4], %r6;\n"
    "$L_end:\n"
    "    ret;\n"
    "}\n";

static const char *k_trig_val =
    ".version 9.0\n"
    ".target sm_75\n"
    ".address_size 64\n"
    ".visible .entry trig(\n"
    "    .param .u64 p0,\n"
    "    .param .u64 p1,\n"
    "    .param .u32 p2\n"
    ")\n"
    "{\n"
    "    .reg .pred %p<4>;\n"
    "    .reg .f32 %f<24>;\n"
    "    .reg .b32 %r<16>;\n"
    "    .reg .b64 %rd<8>;\n"
    "    ld.param.u64 %rd1, [p0];\n"
    "    ld.param.u64 %rd2, [p1];\n"
    "    ld.param.u32 %r1, [p2];\n"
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
    "    ld.global.f32 %f1, [%rd3];\n"
    "    sin.approx.f32 %f2, %f1;\n"
    "    cos.approx.f32 %f3, %f1;\n"
    "    neg.f32 %f4, %f1;\n"
    "    mul.f32 %f5, %f4, 0f3FB8AA3B;\n"
    "    ex2.approx.f32 %f6, %f5;\n"
    "    add.f32 %f7, %f6, 0f3F800000;\n"
    "    div.rn.f32 %f8, %f1, %f7;\n"
    "    mul.wide.s32 %rd6, %r5, 16;\n"
    "    add.s64 %rd7, %rd4, %rd6;\n"
    "    st.global.f32 [%rd7], %f2;\n"
    "    st.global.f32 [%rd7+4], %f3;\n"
    "    st.global.f32 [%rd7+8], %f8;\n"
    "    st.global.f32 [%rd7+12], %f4;\n"
    "$L_end:\n"
    "    ret;\n"
    "}\n";

static const char *k_ineg_val =
    ".version 9.0\n"
    ".target sm_75\n"
    ".address_size 64\n"
    ".visible .entry ineg(\n"
    "    .param .u64 q0,\n"
    "    .param .u64 q1,\n"
    "    .param .u32 q2\n"
    ")\n"
    "{\n"
    "    .reg .pred %p<4>;\n"
    "    .reg .b32 %r<12>;\n"
    "    .reg .b64 %rd<8>;\n"
    "    ld.param.u64 %rd1, [q0];\n"
    "    ld.param.u64 %rd2, [q1];\n"
    "    ld.param.u32 %r1, [q2];\n"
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
    "    ld.global.u32 %r6, [%rd3];\n"
    "    neg.s32 %r7, %r6;\n"
    "    st.global.u32 [%rd4], %r7;\n"
    "$L_end:\n"
    "    ret;\n"
    "}\n";

static const char *k_multifunc =
    ".version 7.0\n.target smpx\n.address_size 64\n"
    ".shared .f32 smem[64];\n"
    ".entry vec_add(.param .u64 pa, .param .u64 pb, .param .u64 pc)\n"
    "{\n .u32 i; .f32 fa, fb, fc;\n mov.u32 i, %tid.x;\n"
    " ld.global.f32 fa, [pa + i*4];\n ld.global.f32 fb, [pb + i*4];\n"
    " add.f32 fc, fa, fb;\n st.global.f32 [pc + i*4], fc;\n ret;\n}\n"
    ".entry saxpy(.param .u64 px, .param .u64 py)\n"
    "{\n .u32 i; .f32 fx, fy, fr;\n mov.u32 i, %tid.x;\n"
    " ld.global.f32 fx, [px + i*4];\n ld.global.f32 fy, [py + i*4];\n"
    " fma.rn.f32 fr, fx, 0f40000000, fy;\n st.global.f32 [py + i*4], fr;\n ret;\n}\n"
    ".entry shared_reduce(.param .u64 pin, .param .u64 pout)\n"
    "{\n .u32 lid;\n mov.u32 lid, %tid.x;\n"
    " ld.global.f32 %f0, [pin + lid*4];\n"
    " st.shared.f32 [smem + lid*4], %f0;\n bar.sync;\n"
    " setp.lt.u32 p, lid, 32;\n"
    " @p ld.shared.f32 %f1, [smem + lid*4];\n"
    " @p ld.shared.f32 %f2, [smem + (lid+32)*4];\n"
    " @p add.f32 %f3, %f1, %f2;\n"
    " @p st.shared.f32 [smem + lid*4], %f3;\n bar.sync;\n"
    " setp.eq.u32 p, lid, 0;\n"
    " @p ld.shared.f32 %f9, [smem];\n"
    " @p st.global.f32 [pout], %f9;\n ret;\n}\n";

/* Milestone 0.8: per-thread `.local` depot (nvcc `__local_depot` + %SPL
 * base + add.s64 offsets) with u32/f32/u8/u64 st.local/ld.local. */
static const char *k_local =
    ".version 7.0\n.target smpx\n.address_size 64\n"
    ".local .align 4 .b8 __local_depot0[32];\n"
    ".entry local_depot(.param .u64 out, .param .u32 n)\n"
    "{\n .u32 tid; .u32 nr; .u64 spl; .u64 p0; .u64 p1; .u64 v; .u32 r9;\n"
    " mov.u32 tid, %tid.x;\n ld.param.u32 nr, [n];\n"
    " setp.ge.u32 p, tid, nr;\n @p ret;\n"
    " mov.u64 spl, __local_depot0;\n"
    " add.s64 p0, spl, 4;\n"
    " st.local.u32 [p0], tid;\n"
    " ld.local.u32 nr, [p0];\n"
    " st.local.f32 [p0], %f1;\n"
    " ld.local.f32 %f2, [p0];\n"
    " st.local.u8 [p0], tid;\n"
    " ld.local.u8 r9, [p0];\n"
    " add.s64 p1, spl, 8;\n"
    " st.local.u64 [p1], v;\n"
    " ld.local.u64 %rd9, [p1];\n"
    " st.global.u32 [out], nr;\n"
    " ret;\n}\n";

/* Milestone 0.8: vectorised ld/st (global + shared, v2/v4, f32/u32). */
static const char *k_vec =
    ".version 7.0\n.target smpx\n.address_size 64\n"
    ".shared .align 4 .f32 smem[64];\n"
    ".entry vec_ls(.param .u64 a, .param .u64 b, .param .u64 c, .param .u32 n)\n"
    "{\n .u32 tid; .u32 nr;\n"
    " mov.u32 tid, %tid.x;\n ld.param.u32 nr, [n];\n"
    " setp.ge.u32 p, tid, nr;\n @p ret;\n"
    " ld.global.v4.f32 {%f1,%f2,%f3,%f4}, [a + tid*16];\n"
    " add.f32 %f5, %f1, %f2;\n"
    " add.f32 %f6, %f3, %f4;\n"
    " st.global.v2.f32 [c + tid*8], {%f5,%f6};\n"
    " ld.global.v2.u32 {%r1,%r2}, [b + tid*8];\n"
    " st.global.v2.u32 [c + tid*8], {%r1,%r2};\n"
    " st.shared.v2.f32 [smem + tid*8], {%f5,%f6};\n"
    " bar.sync;\n"
    " ld.shared.v2.f32 {%f7,%f8}, [smem + tid*8];\n"
    " st.global.f32 [c + tid*4], %f7;\n"
    " ret;\n}\n";

struct kernel { const char *name; const char *ptx; const char *entry; };

static int validate_kernel(const struct kernel *k)
{
    suda_spirv_binary_t bin;
    suda_spirv_binary_init(&bin);

    suda_result_t cr;
    if (k->entry) {
        suda_ptx_signature_t sig;
        if (suda_ptx2spv_parse_signature(k->ptx, k->entry, &sig) != SUDA_SUCCESS) {
            fprintf(stderr, "FAIL: %s: signature parse failed\n", k->name);
            return 1;
        }
        cr = suda_ptx2spv_compile_ex(k->ptx, &sig, 1, 1, 1, &bin);
    } else {
        cr = suda_ptx2spv_compile(k->ptx, &bin);
    }
    if (cr != SUDA_SUCCESS) {
        fprintf(stderr, "FAIL: %s: compile failed\n", k->name);
        return 1;
    }
    if (!bin.words || bin.count < 5 || bin.words[0] != 0x07230203u) {
        fprintf(stderr, "FAIL: %s: bad binary header\n", k->name);
        suda_spirv_binary_destroy(&bin);
        return 1;
    }
    uint32_t major = (bin.words[1] >> 16) & 0xFFFFu;
    if (major < 1) {
        fprintf(stderr, "FAIL: %s: bad SPIR-V version\n", k->name);
        suda_spirv_binary_destroy(&bin);
        return 1;
    }
    /* Walk the instruction stream: every word_count must be consistent. */
    size_t i = 5;
    while (i < bin.count) {
        uint16_t wc = (uint16_t)(bin.words[i] >> 16);
        if (wc < 1 || i + wc > bin.count) {
            fprintf(stderr, "FAIL: %s: corrupt instruction stream\n", k->name);
            suda_spirv_binary_destroy(&bin);
            return 1;
        }
        i += wc;
    }
    if (i != bin.count) {
        fprintf(stderr, "FAIL: %s: instruction stream does not end cleanly\n",
                k->name);
        suda_spirv_binary_destroy(&bin);
        return 1;
    }

    /* Run spirv-val on the emitted binary. */
    char path[256];
    snprintf(path, sizeof(path), "/tmp/suda_test_%s.spv", k->name);
    FILE *f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "WARNING: %s: could not write temp file\n", k->name);
        suda_spirv_binary_destroy(&bin);
        return 0;
    }
    fwrite(bin.words, sizeof(uint32_t), bin.count, f);
    fclose(f);

    char cmd[512];
    snprintf(cmd, sizeof(cmd), "spirv-val --target-env spv1.5 %s 2>&1", path);
    int ret = system(cmd);
    size_t words = bin.count;
    suda_spirv_binary_destroy(&bin);

    if (ret == 0) {
        printf("  %-12s spirv-val: PASS (%zu words)\n", k->name, words);
        return 0;
    }
    if (ret == -1 || WEXITSTATUS(ret) == 127) {
        printf("  %-12s spirv-val not installed; structural checks only\n",
               k->name);
        return 0;
    }
    fprintf(stderr, "FAIL: %s: spirv-val rejected the binary\n", k->name);
    return 1;
}

/* fma.f32 must lower to a single fused OpExtInst Fma (GLSL.std.450 #50),
 * not a split OpFMul+OpFAdd.  Split mul+add lets some drivers reassociate the
 * float32-rounding expf bit-trick and lose precision (nvcc -O0/-O2/-O3). */
static int check_fused_fma(void)
{
    suda_spirv_binary_t bin;
    suda_spirv_binary_init(&bin);
    if (suda_ptx2spv_compile(k_saxpy, &bin) != SUDA_SUCCESS) {
        fprintf(stderr, "FAIL: fused-fma: compile failed\n");
        return 1;
    }
    int found = 0;
    size_t i = 5;
    while (i < bin.count) {
        uint16_t wc = (uint16_t)(bin.words[i] >> 16);
        uint16_t op = (uint16_t)(bin.words[i] & 0xFFFFu);
        if (wc < 1 || i + wc > bin.count) break;
        if (op == 12 /*OpExtInst*/ && wc >= 5 && bin.words[i + 4] == 50 /*Fma*/)
            found = 1;
        i += wc;
    }
    suda_spirv_binary_destroy(&bin);
    CHECK(found, "fma.f32 must lower to a fused OpExtInst Fma (not split mul+add)");
    return found ? 0 : 1;
}

int main(void)
{
    const struct kernel kernels[] = {
        { "vector_add", k_vector_add, NULL },
        { "saxpy",      k_saxpy, NULL },
        { "vector_mul", k_mul, NULL },
        { "reduction",  k_reduce, NULL },
        { "multi_block", k_multi, NULL },
        { "loop",       k_loop, NULL },
        { "sgemm",      k_sgemm, NULL },
        { "nvcc_saxpy", k_nvcc_saxpy, NULL },
        { "control",    k_control_flow, NULL },
        { "psum",       k_psum, NULL },
        { "histogram",  k_histogram, NULL },
        { "scale",      k_scale, NULL },
        { "math",       k_math, NULL },
        { "subword",    k_subword, NULL },
        { "softmax",    k_softmax_val, NULL },
        { "dequant",    k_dequant_val, NULL },
        { "rmsnorm",    k_rmsnorm_val, NULL },
        { "predtest",   k_pred_val, NULL },
        { "trig",       k_trig_val, NULL },
        { "ineg",       k_ineg_val, NULL },
        { "xf_matmul",  k_matmul, NULL },
        { "xf_rmsnorm", k_rmsnorm, NULL },
        { "xf_rope",    k_rope, NULL },
        { "xf_scores",  k_scores, NULL },
        { "xf_softmax", k_softmax, NULL },
        { "xf_attn_v",  k_attn_v, NULL },
        { "xf_silu",    k_silu, NULL },
        { "xf_addv",    k_add, NULL },
        { "local",      k_local, NULL },
        { "vec",        k_vec, NULL },
        { "mf_vec_add", k_multifunc, "vec_add" },
        { "mf_saxpy",   k_multifunc, "saxpy" },
        { "mf_reduce",  k_multifunc, "shared_reduce" },
    };
    const size_t nk = sizeof(kernels) / sizeof(kernels[0]);

    printf("Validating %zu emitted SPIR-V binaries:\n", nk);
    for (size_t i = 0; i < nk; i++)
        failures += validate_kernel(&kernels[i]);

    failures += check_fused_fma();

    /* Invalid PTX must be rejected and must not emit a binary. */
    suda_spirv_binary_t bad;
    suda_spirv_binary_init(&bad);
    CHECK(suda_ptx2spv_compile("not valid ptx at all", &bad) != SUDA_SUCCESS,
          "invalid PTX must be rejected");
    CHECK(bad.words == NULL || bad.count == 0,
          "invalid PTX must produce no binary");
    suda_spirv_binary_destroy(&bad);

    if (failures) {
        fprintf(stderr, "\n%d SPIR-V validation test(s) FAILED\n", failures);
        return 1;
    }
    printf("SPIR-V validation test PASSED\n");
    return 0;
}
