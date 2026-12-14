/*
 * test_transformer_step.c — clean-room Llama-style Transformer forward step.
 *
 * dim=64, n_heads=4, head_dim=16, seq_len=8, hidden_dim=128.
 * Pipeline: RMSNorm -> Q/K/V matmul -> RoPE -> causal MHA (scores / sqrt(d),
 * causal mask, softmax, V) -> O matmul + residual -> RMSNorm -> SwiGLU FFN
 * (silu(gate)*up -> down) + residual.  Every output activation is compared to
 * a CPU float32 reference (|err| < 1e-3).
 *
 * Each stage is a separate SPIR-V kernel launched over Vulkan.  LGPL-3.0+.
 */

#include "suda/driver.h"
#include "suda/runtime.h"
#include "suda/suda.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SEQ     8
#define DIM     64
#define NH      4
#define HD      (DIM / NH)     /* 16 */
#define HALF    (HD / 2)       /* 8  */
#define HIDDEN  128
#define EPS     1e-6f
#define SCALE   0.25f          /* 1/sqrt(HD=16) */

/* ---------------- PTX kernels ---------------- */

#include "transformer_ptx.h"

/* ---------------- CPU reference ---------------- */

static void rmsnorm_cpu(const float *x, const float *g, float *y, int rows, int dim)
{
    for (int r = 0; r < rows; r++) {
        double ss = 0.0;
        for (int i = 0; i < dim; i++) ss += (double)x[r * dim + i] * x[r * dim + i];
        float rms = 1.0f / sqrtf((float)(ss / dim) + EPS);
        for (int i = 0; i < dim; i++) y[r * dim + i] = x[r * dim + i] * rms * g[i];
    }
}

static void matmul_cpu(const float *A, const float *B, float *C, int M, int K, int N)
{
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            float s = 0.0f;
            for (int k = 0; k < K; k++) s = fmaf(A[m * K + k], B[k * N + n], s);
            C[m * N + n] = s;
        }
}

static void rope_cpu(float *q, float *k, const float *freq)
{
    for (int t = 0; t < SEQ; t++)
        for (int h = 0; h < NH; h++)
            for (int p = 0; p < HALF; p++) {
                float ang = (float)t * freq[p];
                float c = cosf(ang), s = sinf(ang);
                int i0 = t * DIM + h * HD + 2 * p, i1 = i0 + 1;
                float q0 = q[i0], q1 = q[i1];
                q[i0] = q0 * c - q1 * s; q[i1] = q0 * s + q1 * c;
                float k0 = k[i0], k1 = k[i1];
                k[i0] = k0 * c - k1 * s; k[i1] = k0 * s + k1 * c;
            }
}

static void scores_cpu(const float *q, const float *k, float *sc)
{
    for (int h = 0; h < NH; h++)
        for (int i = 0; i < SEQ; i++)
            for (int j = 0; j < SEQ; j++) {
                float s = 0.0f;
                for (int d = 0; d < HD; d++)
                    s = fmaf(q[i * DIM + h * HD + d], k[j * DIM + h * HD + d], s);
                s *= SCALE;
                if (j > i) s = -1e30f;
                sc[(h * SEQ + i) * SEQ + j] = s;
            }
}

static void softmax_cpu(float *sc)
{
    for (int h = 0; h < NH; h++)
        for (int i = 0; i < SEQ; i++) {
            float *row = &sc[(h * SEQ + i) * SEQ];
            float mx = -3.4e38f;
            for (int j = 0; j < SEQ; j++) mx = fmaxf(mx, row[j]);
            float sum = 0.0f;
            for (int j = 0; j < SEQ; j++) { row[j] = expf(row[j] - mx); sum += row[j]; }
            for (int j = 0; j < SEQ; j++) row[j] /= sum;
        }
}

static void attn_v_cpu(const float *p, const float *v, float *o)
{
    for (int h = 0; h < NH; h++)
        for (int i = 0; i < SEQ; i++)
            for (int d = 0; d < HD; d++) {
                float s = 0.0f;
                for (int j = 0; j < SEQ; j++)
                    s = fmaf(p[(h * SEQ + i) * SEQ + j], v[j * DIM + h * HD + d], s);
                o[i * DIM + h * HD + d] = s;
            }
}

static void silu_mul_cpu(const float *g, const float *u, float *o, int n)
{
    for (int i = 0; i < n; i++)
        o[i] = (g[i] / (1.0f + expf(-g[i]))) * u[i];
}

static void add_cpu(const float *a, const float *b, float *o, int n)
{
    for (int i = 0; i < n; i++) o[i] = a[i] + b[i];
}

/* ---------------- host orchestration ---------------- */

static suda_function_t load_fn(suda_module_t *mod, const char *ptx, const char *name)
{
    suda_function_t fn = NULL;
    if (sudaModuleLoadData(mod, ptx, strlen(ptx)) != SUDA_SUCCESS) return NULL;
    if (sudaModuleGetFunction(&fn, *mod, name) != SUDA_SUCCESS) return NULL;
    return fn;
}

static int launch(suda_function_t fn, int gx, int gy, int gz, int bx, int by, int bz,
                  void **args)
{
    return sudaLaunchKernel(fn, gx, gy, gz, bx, by, bz, 0, NULL, args, NULL) == SUDA_SUCCESS
               ? 0 : 1;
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

    /* ---- host buffers ---- */
    int X = SEQ * DIM, G = SEQ * HIDDEN, S = NH * SEQ * SEQ;
    float *x0 = malloc(sizeof(float) * X);
    float *Wq = malloc(sizeof(float) * DIM * DIM), *Wk = malloc(sizeof(float) * DIM * DIM);
    float *Wv = malloc(sizeof(float) * DIM * DIM), *Wo = malloc(sizeof(float) * DIM * DIM);
    float *Wg = malloc(sizeof(float) * DIM * HIDDEN), *Wu = malloc(sizeof(float) * DIM * HIDDEN);
    float *Wd = malloc(sizeof(float) * HIDDEN * DIM);
    float *g1 = malloc(sizeof(float) * DIM), *g2 = malloc(sizeof(float) * DIM);
    float *freq = malloc(sizeof(float) * HALF);
    float *ref = malloc(sizeof(float) * X);
    float *got = malloc(sizeof(float) * X);

    int seed = 1;
    for (int i = 0; i < X; i++) x0[i] = 0.3f * sinf((float)i * 0.7f + 0.1f);
    for (int i = 0; i < DIM * DIM; i++) { Wq[i] = 0.1f * sinf((float)(seed + i) * 0.37f); }
    for (int i = 0; i < DIM * DIM; i++) { Wk[i] = 0.1f * sinf((float)(seed + 1000 + i) * 0.41f); }
    for (int i = 0; i < DIM * DIM; i++) { Wv[i] = 0.1f * sinf((float)(seed + 2000 + i) * 0.29f); }
    for (int i = 0; i < DIM * DIM; i++) { Wo[i] = 0.1f * sinf((float)(seed + 3000 + i) * 0.53f); }
    for (int i = 0; i < DIM * HIDDEN; i++) { Wg[i] = 0.1f * sinf((float)(seed + 4000 + i) * 0.19f); }
    for (int i = 0; i < DIM * HIDDEN; i++) { Wu[i] = 0.1f * sinf((float)(seed + 5000 + i) * 0.23f); }
    for (int i = 0; i < HIDDEN * DIM; i++) { Wd[i] = 0.1f * sinf((float)(seed + 6000 + i) * 0.31f); }
    for (int i = 0; i < DIM; i++) { g1[i] = 0.9f + 0.1f * sinf((float)i * 0.5f); }
    for (int i = 0; i < DIM; i++) { g2[i] = 0.9f + 0.1f * cosf((float)i * 0.5f); }
    for (int i = 0; i < HALF; i++) freq[i] = powf(10000.0f, -2.0f * (float)i / (float)HD);

    /* ---- CPU reference ---- */
    {
        float *x = malloc(sizeof(float) * X), *h = malloc(sizeof(float) * X);
        float *q = malloc(sizeof(float) * X), *k = malloc(sizeof(float) * X);
        float *v = malloc(sizeof(float) * X), *attn = malloc(sizeof(float) * X);
        float *o = malloc(sizeof(float) * X), *sc = malloc(sizeof(float) * S);
        float *gate = malloc(sizeof(float) * G), *up = malloc(sizeof(float) * G);
        float *act = malloc(sizeof(float) * G), *down = malloc(sizeof(float) * X);
        memcpy(x, x0, sizeof(float) * X);
        rmsnorm_cpu(x, g1, h, SEQ, DIM);
        matmul_cpu(h, Wq, q, SEQ, DIM, DIM);
        matmul_cpu(h, Wk, k, SEQ, DIM, DIM);
        matmul_cpu(h, Wv, v, SEQ, DIM, DIM);
        rope_cpu(q, k, freq);
        scores_cpu(q, k, sc);
        softmax_cpu(sc);
        attn_v_cpu(sc, v, attn);
        matmul_cpu(attn, Wo, o, SEQ, DIM, DIM);
        add_cpu(x, o, x, X);
        rmsnorm_cpu(x, g2, h, SEQ, DIM);
        matmul_cpu(h, Wg, gate, SEQ, DIM, HIDDEN);
        matmul_cpu(h, Wu, up, SEQ, DIM, HIDDEN);
        silu_mul_cpu(gate, up, act, G);
        matmul_cpu(act, Wd, down, SEQ, HIDDEN, DIM);
        add_cpu(x, down, ref, X);
        free(x); free(h); free(q); free(k); free(v); free(attn); free(o);
        free(sc); free(gate); free(up); free(act); free(down);
    }

    /* ---- GPU ---- */
    suda_module_t m_mm = NULL, m_rn = NULL, m_rope = NULL, m_sc = NULL;
    suda_module_t m_sm = NULL, m_av = NULL, m_si = NULL, m_ad = NULL;
    suda_function_t f_mm = load_fn(&m_mm, k_matmul, "matmul");
    suda_function_t f_rn = load_fn(&m_rn, k_rmsnorm, "rmsnorm");
    suda_function_t f_rope = load_fn(&m_rope, k_rope, "rope");
    suda_function_t f_sc = load_fn(&m_sc, k_scores, "scores");
    suda_function_t f_sm = load_fn(&m_sm, k_softmax, "softmax_rows");
    suda_function_t f_av = load_fn(&m_av, k_attn_v, "attn_v");
    suda_function_t f_si = load_fn(&m_si, k_silu, "silu_mul");
    suda_function_t f_ad = load_fn(&m_ad, k_add, "addv");

    int failures = 0;
    if (!f_mm || !f_rn || !f_rope || !f_sc || !f_sm || !f_av || !f_si || !f_ad) {
        fprintf(stderr, "FAIL: kernel load\n");
        failures++;
    } else {
        void *dx = NULL, *dh = NULL, *dq = NULL, *dk = NULL, *dv = NULL;
        void *dattn = NULL, *do_ = NULL, *dsc = NULL, *dgate = NULL, *dup = NULL;
        void *dact = NULL, *ddown = NULL;
        void *dWq = NULL, *dWk = NULL, *dWv = NULL, *dWo = NULL;
        void *dWg = NULL, *dWu = NULL, *dWd = NULL, *dg1 = NULL, *dg2 = NULL, *dfreq = NULL;
        size_t XB = sizeof(float) * X, GB = sizeof(float) * G, SB = sizeof(float) * S;
        sudaMemAlloc(&dx, XB); sudaMemAlloc(&dh, XB);
        sudaMemAlloc(&dq, XB); sudaMemAlloc(&dk, XB); sudaMemAlloc(&dv, XB);
        sudaMemAlloc(&dattn, XB); sudaMemAlloc(&do_, XB);
        sudaMemAlloc(&dsc, SB); sudaMemAlloc(&dgate, GB); sudaMemAlloc(&dup, GB);
        sudaMemAlloc(&dact, GB); sudaMemAlloc(&ddown, XB);
        sudaMemAlloc(&dWq, sizeof(float) * DIM * DIM); sudaMemAlloc(&dWk, sizeof(float) * DIM * DIM);
        sudaMemAlloc(&dWv, sizeof(float) * DIM * DIM); sudaMemAlloc(&dWo, sizeof(float) * DIM * DIM);
        sudaMemAlloc(&dWg, sizeof(float) * DIM * HIDDEN); sudaMemAlloc(&dWu, sizeof(float) * DIM * HIDDEN);
        sudaMemAlloc(&dWd, sizeof(float) * HIDDEN * DIM);
        sudaMemAlloc(&dg1, sizeof(float) * DIM); sudaMemAlloc(&dg2, sizeof(float) * DIM);
        sudaMemAlloc(&dfreq, sizeof(float) * HALF);

        sudaMemcpyHtoD(dx, x0, XB);
        sudaMemcpyHtoD(dWq, Wq, sizeof(float) * DIM * DIM);
        sudaMemcpyHtoD(dWk, Wk, sizeof(float) * DIM * DIM);
        sudaMemcpyHtoD(dWv, Wv, sizeof(float) * DIM * DIM);
        sudaMemcpyHtoD(dWo, Wo, sizeof(float) * DIM * DIM);
        sudaMemcpyHtoD(dWg, Wg, sizeof(float) * DIM * HIDDEN);
        sudaMemcpyHtoD(dWu, Wu, sizeof(float) * DIM * HIDDEN);
        sudaMemcpyHtoD(dWd, Wd, sizeof(float) * HIDDEN * DIM);
        sudaMemcpyHtoD(dg1, g1, sizeof(float) * DIM);
        sudaMemcpyHtoD(dg2, g2, sizeof(float) * DIM);
        sudaMemcpyHtoD(dfreq, freq, sizeof(float) * HALF);

        int dim = DIM, nseq = SEQ, nh = NH, hd = HD, nhid = HIDDEN;
        int nx = X, ng = G;
        int gx_el = (G + 255) / 256, gx_add = (X + 255) / 256;

        /* h = rmsnorm(x, g1) */
        void *a_rn[] = { &dx, &dg1, &dh };
        failures += launch(f_rn, SEQ, 1, 1, DIM, 1, 1, a_rn);
        /* q,k,v = matmul(h, W) */
        void *a_q[] = { &dh, &dWq, &dq, &nseq, &dim, &dim };
        void *a_k[] = { &dh, &dWk, &dk, &nseq, &dim, &dim };
        void *a_v[] = { &dh, &dWv, &dv, &nseq, &dim, &dim };
        failures += launch(f_mm, SEQ, 1, 1, DIM, 1, 1, a_q);
        failures += launch(f_mm, SEQ, 1, 1, DIM, 1, 1, a_k);
        failures += launch(f_mm, SEQ, 1, 1, DIM, 1, 1, a_v);
        /* rope(q,k) */
        void *a_rope[] = { &dq, &dk, &dfreq, &nh, &hd };
        failures += launch(f_rope, SEQ, NH, 1, HALF, 1, 1, a_rope);
        /* scores */
        void *a_sc[] = { &dq, &dk, &dsc, &nseq, &nh, &hd };
        failures += launch(f_sc, NH, SEQ, 1, SEQ, 1, 1, a_sc);
        /* softmax */
        void *a_sm[] = { &dsc, &nseq };
        failures += launch(f_sm, NH, SEQ, 1, 1, 1, 1, a_sm);
        /* attn_v */
        void *a_av[] = { &dsc, &dv, &dattn, &nseq, &nh, &hd };
        failures += launch(f_av, NH, SEQ, 1, HD, 1, 1, a_av);
        /* o = matmul(attn, Wo) */
        void *a_o[] = { &dattn, &dWo, &do_, &nseq, &dim, &dim };
        failures += launch(f_mm, SEQ, 1, 1, DIM, 1, 1, a_o);
        /* x = x + o */
        void *a_add1[] = { &dx, &do_, &dx, &nx };
        failures += launch(f_ad, gx_add, 1, 1, 256, 1, 1, a_add1);
        /* h2 = rmsnorm(x, g2) */
        void *a_rn2[] = { &dx, &dg2, &dh };
        failures += launch(f_rn, SEQ, 1, 1, DIM, 1, 1, a_rn2);
        /* gate, up = matmul(h, W) */
        void *a_g[] = { &dh, &dWg, &dgate, &nseq, &nhid, &dim };
        void *a_u[] = { &dh, &dWu, &dup, &nseq, &nhid, &dim };
        failures += launch(f_mm, SEQ, 1, 1, HIDDEN, 1, 1, a_g);
        failures += launch(f_mm, SEQ, 1, 1, HIDDEN, 1, 1, a_u);
        /* act = silu(gate)*up */
        void *a_si[] = { &dgate, &dup, &dact, &ng };
        failures += launch(f_si, gx_el, 1, 1, 256, 1, 1, a_si);
        /* down = matmul(act, Wd) */
        void *a_d[] = { &dact, &dWd, &ddown, &nseq, &dim, &nhid };
        failures += launch(f_mm, SEQ, 1, 1, DIM, 1, 1, a_d);
        /* x = x + down */
        void *a_add2[] = { &dx, &ddown, &dx, &nx };
        failures += launch(f_ad, gx_add, 1, 1, 256, 1, 1, a_add2);

        sudaCtxSynchronize();
        sudaMemcpyDtoH(got, dx, XB);

        sudaMemFree(dx); sudaMemFree(dh); sudaMemFree(dq); sudaMemFree(dk);
        sudaMemFree(dv); sudaMemFree(dattn); sudaMemFree(do_); sudaMemFree(dsc);
        sudaMemFree(dgate); sudaMemFree(dup); sudaMemFree(dact); sudaMemFree(ddown);
        sudaMemFree(dWq); sudaMemFree(dWk); sudaMemFree(dWv); sudaMemFree(dWo);
        sudaMemFree(dWg); sudaMemFree(dWu); sudaMemFree(dWd);
        sudaMemFree(dg1); sudaMemFree(dg2); sudaMemFree(dfreq);
    }
    sudaModuleUnload(m_mm); sudaModuleUnload(m_rn); sudaModuleUnload(m_rope);
    sudaModuleUnload(m_sc); sudaModuleUnload(m_sm); sudaModuleUnload(m_av);
    sudaModuleUnload(m_si); sudaModuleUnload(m_ad);

    int bad = 0;
    float maxerr = 0.0f;
    for (int i = 0; i < X; i++) {
        float e = fabsf(got[i] - ref[i]);
        if (e > maxerr) maxerr = e;
        if (e >= 1e-3f) {
            if (bad < 8) fprintf(stderr, "  logit[%d] got %g want %g\n", i, got[i], ref[i]);
            bad++;
        }
    }
    printf("transformer step: %d/%d activations match (max|err|=%.3g)\n",
           X - bad, X, (double)maxerr);
    if (bad) failures++;

    free(x0); free(Wq); free(Wk); free(Wv); free(Wo); free(Wg); free(Wu); free(Wd);
    free(g1); free(g2); free(freq); free(ref); free(got);
    sudaCtxDestroy(ctx);
    suda_shutdown();
    if (failures) {
        fprintf(stderr, "\n%d transformer check(s) FAILED\n", failures);
        return 1;
    }
    printf("Transformer step test PASSED\n");
    return 0;
}
