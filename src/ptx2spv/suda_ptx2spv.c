/*
 * suda_ptx2spv.c — Pure C11 PTX parser and direct SPIR-V uint32 binary emitter.
 *
 * Clean-room implementation: tokenizes PTX text, parses the entry-point
 * signature and the body instruction stream, then emits a valid SPIR-V binary
 * (SPIR-V 1.0, Logical/GLSL450) consumable by a Vulkan compute pipeline. No
 * LLVM, no NVIDIA headers.
 *
 * Global memory is exposed to the shader as storage buffers (Uniform storage
 * class + BufferBlock, SPIR-V 1.0) decorated with DescriptorSet 0, Binding N,
 * ArrayStride 4 and Offset 0. Scalar parameters are packed into one extra
 * storage buffer bound at Binding = buffer_count.
 *
 * LGPL-3.0-or-later.
 */

#define _POSIX_C_SOURCE 200809L
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "suda/ptx2spv.h"
#include "suda/internal.h"

/* =========================================================================
 * SPIR-V opcodes / enums (from the public SPIR-V specification)
 * ========================================================================= */

enum {
    OP_CAPABILITY = 17, OP_MEMORY_MODEL = 14, OP_ENTRY_POINT = 15,
    OP_EXECUTION_MODE = 16,
    OP_DECORATE = 71, OP_MEMBER_DECORATE = 72,
    OP_TYPE_VOID = 19, OP_TYPE_BOOL = 20, OP_TYPE_INT = 21, OP_TYPE_FLOAT = 22,
    OP_TYPE_VECTOR = 23, OP_TYPE_ARRAY = 28, OP_TYPE_RUNTIME_ARRAY = 29,
    OP_TYPE_STRUCT = 30, OP_TYPE_POINTER = 32, OP_TYPE_FUNCTION = 33,
    OP_CONSTANT = 43,
    OP_VARIABLE = 59,
    OP_FUNCTION = 54, OP_FUNCTION_END = 56,
    OP_LABEL = 248, OP_RETURN = 253,
    OP_LOAD = 61, OP_STORE = 62, OP_ACCESS_CHAIN = 65,
    OP_COMPOSITE_EXTRACT = 81, OP_BITCAST = 124,
    OP_IADD = 128, OP_FADD = 129, OP_FSUB = 131, OP_FMUL = 133,
    OP_IEQUAL = 170, OP_INOT_EQUAL = 171,
    OP_UGREATER_THAN = 172, OP_SGREATER_THAN = 173,
    OP_UGREATER_THAN_EQUAL = 174, OP_SGREATER_THAN_EQUAL = 175,
    OP_ULESS_THAN = 176, OP_SLESS_THAN = 177,
    OP_ULESS_THAN_EQUAL = 178, OP_SLESS_THAN_EQUAL = 179,
    OP_SELECTION_MERGE = 247, OP_BRANCH = 249, OP_BRANCH_CONDITIONAL = 250,
    OP_CONTROL_BARRIER = 224
};

enum {
    DEC_BLOCK = 2, DEC_BUFFER_BLOCK = 3, DEC_ARRAY_STRIDE = 6,
    DEC_BUILTIN = 11, DEC_BINDING = 33, DEC_DESCRIPTOR_SET = 34, DEC_OFFSET = 35
};

enum { SC_UNIFORM = 2, SC_INPUT = 1, SC_WORKGROUP = 4, SC_STORAGE_BUFFER = 12 };

enum { BUILTIN_WORKGROUP_ID = 26, BUILTIN_LOCAL_INVOCATION_ID = 27 };

#define EXEC_MODEL_GLCOMPUTE 5
#define EXEC_MODE_LOCAL_SIZE 17
#define BARRIER_SEMANTICS    264u  /* AcquireRelease | WorkgroupMemory */

/* =========================================================================
 * Tokenizer
 * ========================================================================= */

typedef struct ptx_token {
    char *text;
    int   line;
} ptx_token_t;

typedef struct ptx_lexer {
    const char  *src;
    size_t       len;
    int          line;
    ptx_token_t *tokens;
    size_t       count;
    size_t       cap;
} ptx_lexer_t;

static void ptx_lexer_init(ptx_lexer_t *lx, const char *src)
{
    memset(lx, 0, sizeof(*lx));
    lx->src = src;
    lx->len = strlen(src);
    lx->line = 1;
}

static void ptx_lexer_free(ptx_lexer_t *lx)
{
    for (size_t i = 0; i < lx->count; i++)
        free(lx->tokens[i].text);
    free(lx->tokens);
    lx->tokens = NULL;
    lx->count = lx->cap = 0;
}

static void ptx_lexer_add(ptx_lexer_t *lx, const char *start, size_t n)
{
    if (lx->count >= lx->cap) {
        size_t nc = lx->cap ? lx->cap * 2 : 128;
        ptx_token_t *nt = realloc(lx->tokens, nc * sizeof(ptx_token_t));
        if (!nt)
            return;
        lx->tokens = nt;
        lx->cap = nc;
    }
    lx->tokens[lx->count].text = malloc(n + 1);
    if (!lx->tokens[lx->count].text)
        return;
    memcpy(lx->tokens[lx->count].text, start, n);
    lx->tokens[lx->count].text[n] = '\0';
    lx->tokens[lx->count].line = lx->line;
    lx->count++;
}

static int ptx_is_sep(char c)
{
    return c == '(' || c == ')' || c == ',' || c == ';' ||
           c == '[' || c == ']' || c == '{' || c == '}' ||
           c == '+' || c == '*';
}

static void ptx_lexer_tokenize(ptx_lexer_t *lx)
{
    const char *p = lx->src;
    const char *end = lx->src + lx->len;

    while (p < end) {
        char c = *p;
        if (c == '\n') { lx->line++; p++; continue; }
        if (c == '\r') { p++; continue; }
        if (isspace((unsigned char)c)) { p++; continue; }
        if (c == '/' && p + 1 < end && p[1] == '/') {
            while (p < end && *p != '\n') p++;
            continue;
        }
        if (ptx_is_sep(c)) { ptx_lexer_add(lx, p, 1); p++; continue; }

        const char *start = p;
        while (p < end && !isspace((unsigned char)*p) && !ptx_is_sep(*p))
            p++;
        if (p > start)
            ptx_lexer_add(lx, start, (size_t)(p - start));
        else
            p++;
    }
}

/* =========================================================================
 * Signature parsing
 * ========================================================================= */

static int ptx_is_number(const char *s)
{
    if (!s || !*s)
        return 0;
    if (*s == '-' || *s == '+')
        s++;
    if (!isdigit((unsigned char)*s))
        return 0;
    for (; *s; s++)
        if (!isdigit((unsigned char)*s) && !isxdigit((unsigned char)*s) &&
            *s != 'x' && *s != 'X')
            return 0;
    return 1;
}

static suda_ptx_param_kind_t ptx_param_kind_from_type(const char *type)
{
    if (strcmp(type, ".u64") == 0 || strcmp(type, ".s64") == 0 ||
        strcmp(type, ".b64") == 0)
        return SUDA_PTX_PARAM_BUFFER;
    if (strcmp(type, ".f32") == 0 || strcmp(type, ".f64") == 0)
        return SUDA_PTX_PARAM_F32;
    return SUDA_PTX_PARAM_U32;
}

static suda_result_t parse_signature_from_lexer(ptx_lexer_t *lx,
                                                const char *entry,
                                                suda_ptx_signature_t *sig)
{
    memset(sig, 0, sizeof(*sig));

    size_t i = 0;
    int found = 0;
    while (i < lx->count) {
        if (strcmp(lx->tokens[i].text, ".entry") == 0 && i + 1 < lx->count) {
            const char *name = lx->tokens[i + 1].text;
            if (!entry || strcmp(entry, name) == 0) {
                snprintf(sig->entry, sizeof(sig->entry), "%s", name);
                found = 1;
                i += 2;
                break;
            }
        }
        i++;
    }
    if (!found)
        return SUDA_ERROR_INVALID_PTX;

    while (i < lx->count && strcmp(lx->tokens[i].text, "(") != 0)
        i++;
    if (i >= lx->count)
        return SUDA_ERROR_INVALID_PTX;
    i++;

    while (i < lx->count && strcmp(lx->tokens[i].text, ")") != 0) {
        if (strcmp(lx->tokens[i].text, ".param") == 0 && i + 2 < lx->count) {
            const char *type = lx->tokens[i + 1].text;
            const char *pname = lx->tokens[i + 2].text;
            if (sig->param_count < SUDA_PTX_MAX_PARAMS) {
                suda_ptx_param_t *p = &sig->params[sig->param_count];
                snprintf(p->name, sizeof(p->name), "%s", pname);
                p->kind = ptx_param_kind_from_type(type);
                if (p->kind == SUDA_PTX_PARAM_BUFFER)
                    sig->buffer_count++;
                else
                    sig->scalar_count++;
                sig->param_count++;
            }
            i += 3;
        } else {
            i++;
        }
    }
    return SUDA_SUCCESS;
}

suda_result_t suda_ptx2spv_parse_signature(const char *ptx_source,
                                           const char *entry,
                                           suda_ptx_signature_t *sig_out)
{
    if (!ptx_source || !sig_out)
        return SUDA_ERROR_INVALID_VALUE;
    ptx_lexer_t lx;
    ptx_lexer_init(&lx, ptx_source);
    ptx_lexer_tokenize(&lx);
    suda_result_t r = parse_signature_from_lexer(&lx, entry, sig_out);
    ptx_lexer_free(&lx);
    return r;
}

/* =========================================================================
 * Instruction IR
 * ========================================================================= */

typedef enum {
    OPK_NONE = 0,
    OPK_LD_GLOBAL, OPK_ST_GLOBAL, OPK_LD_SHARED, OPK_ST_SHARED,
    OPK_LD_PARAM, OPK_MOV, OPK_SETP, OPK_ADD, OPK_SUB, OPK_MUL, OPK_FMA,
    OPK_BAR, OPK_RET
} ptx_opkind_t;

typedef enum { SK_REG, SK_IMM, SK_SCALAR, SK_TID, SK_CTAID, SK_NTID, SK_NCTAID }
    src_kind_t;

typedef struct ptx_src {
    src_kind_t kind;
    char       name[32];
    int        imm;
} ptx_src_t;

typedef struct ptx_addr {
    char base[32];
    int  idx_reg;
    int  add_imm;
} ptx_addr_t;

typedef struct ptx_instr {
    ptx_opkind_t kind;
    int          elem_is_float;
    int          pred_reg;
    int          pred_invert;
    int          dst_reg;
    ptx_src_t    src[4];
    int          src_count;
    ptx_addr_t   addr;
    int          cmp;
} ptx_instr_t;

#define MAX_REGS   256
#define MAX_INSTRS 2048
#define MAX_VARS   32

typedef struct ptx_reg {
    char     name[32];
    int      type;   /* 0 int, 1 float, 2 pred */
    uint32_t id;
} ptx_reg_t;

typedef struct ptx_shared {
    char     name[32];
    int      is_float;
    unsigned count;
} ptx_shared_t;

typedef struct ptx_program {
    suda_ptx_signature_t sig;
    ptx_reg_t    regs[MAX_REGS];
    int          reg_count;
    ptx_shared_t shared[MAX_VARS];
    int          shared_count;
    ptx_instr_t  insts[MAX_INSTRS];
    int          inst_count;
} ptx_program_t;

/* ---- helpers ---- */

static int ptx_reg_find(ptx_program_t *pg, const char *name)
{
    for (int i = 0; i < pg->reg_count; i++)
        if (strcmp(pg->regs[i].name, name) == 0)
            return i;
    return -1;
}

static int ptx_reg_type_guess(const char *name)
{
    if (name[0] == '%') {
        if (name[1] == 'f') return 1;
        if (name[1] == 'p') return 2;
    }
    return 0;
}

static int ptx_reg_get(ptx_program_t *pg, const char *name, int type_hint)
{
    int idx = ptx_reg_find(pg, name);
    if (idx >= 0)
        return idx;
    if (pg->reg_count >= MAX_REGS)
        return -1;
    idx = pg->reg_count++;
    snprintf(pg->regs[idx].name, sizeof(pg->regs[idx].name), "%s", name);
    pg->regs[idx].type = (type_hint >= 0) ? type_hint : ptx_reg_type_guess(name);
    pg->regs[idx].id = 0;
    return idx;
}

static int ptx_shared_find(ptx_program_t *pg, const char *name)
{
    for (int i = 0; i < pg->shared_count; i++)
        if (strcmp(pg->shared[i].name, name) == 0)
            return i;
    return -1;
}

static int ptx_param_find(const suda_ptx_signature_t *sig, const char *name)
{
    for (int i = 0; i < sig->param_count; i++)
        if (strcmp(sig->params[i].name, name) == 0)
            return i;
    return -1;
}

static int ptx_buffer_binding(const suda_ptx_signature_t *sig, const char *name)
{
    int b = 0;
    for (int i = 0; i < sig->param_count; i++) {
        if (strcmp(sig->params[i].name, name) == 0)
            return sig->params[i].kind == SUDA_PTX_PARAM_BUFFER ? b : -1;
        if (sig->params[i].kind == SUDA_PTX_PARAM_BUFFER)
            b++;
    }
    return -1;
}

static int ptx_scalar_slot(const suda_ptx_signature_t *sig, const char *name)
{
    int s = 0;
    for (int i = 0; i < sig->param_count; i++) {
        if (strcmp(sig->params[i].name, name) == 0)
            return sig->params[i].kind == SUDA_PTX_PARAM_BUFFER ? -1 : s;
        if (sig->params[i].kind != SUDA_PTX_PARAM_BUFFER)
            s++;
    }
    return -1;
}

static ptx_src_t ptx_resolve_src(ptx_program_t *pg, const char *tok)
{
    ptx_src_t s;
    memset(&s, 0, sizeof(s));

    if (strncmp(tok, "%tid", 4) == 0) { s.kind = SK_TID; return s; }
    if (strncmp(tok, "%ctaid", 6) == 0) { s.kind = SK_CTAID; return s; }
    if (strncmp(tok, "%ntid", 5) == 0) { s.kind = SK_NTID; return s; }
    if (strncmp(tok, "%nctaid", 7) == 0) { s.kind = SK_NCTAID; return s; }

    if (ptx_is_number(tok)) {
        s.kind = SK_IMM;
        s.imm = (int)strtol(tok, NULL, 0);
        return s;
    }

    int pidx = ptx_param_find(&pg->sig, tok);
    if (pidx >= 0 && pg->sig.params[pidx].kind != SUDA_PTX_PARAM_BUFFER) {
        s.kind = SK_SCALAR;
        snprintf(s.name, sizeof(s.name), "%s", tok);
        return s;
    }

    s.kind = SK_REG;
    snprintf(s.name, sizeof(s.name), "%s", tok);
    return s;
}

/* =========================================================================
 * Body parser
 * ========================================================================= */

static void ptx_parse_addr(ptx_program_t *pg, ptx_addr_t *addr,
                           char **toks, int n)
{
    memset(addr, 0, sizeof(*addr));
    addr->idx_reg = -1;
    if (n <= 0)
        return;
    snprintf(addr->base, sizeof(addr->base), "%s", toks[0]);

    int has_scale = 0, prev_star = 0;
    for (int k = 1; k < n; k++) {
        const char *t = toks[k];
        if (strcmp(t, "*") == 0) { prev_star = 1; continue; }
        if (strcmp(t, "+") == 0 || strcmp(t, "(") == 0 ||
            strcmp(t, ")") == 0 || strcmp(t, ",") == 0) {
            prev_star = 0;
            continue;
        }
        if (ptx_is_number(t)) {
            if (prev_star) { has_scale = 1; prev_star = 0; }
            else addr->add_imm += (int)strtol(t, NULL, 0);
            continue;
        }
        addr->idx_reg = ptx_reg_get(pg, t, -1);
        prev_star = 0;
    }
    if (!has_scale)
        addr->add_imm /= 4;
}

static int ptx_cmp_opcode(const char *mn)
{
    int is_signed = strstr(mn, ".s32") != NULL;
    if (strstr(mn, ".eq")) return OP_IEQUAL;
    if (strstr(mn, ".ne")) return OP_INOT_EQUAL;
    if (strstr(mn, ".ge")) return is_signed ? OP_SGREATER_THAN_EQUAL
                                            : OP_UGREATER_THAN_EQUAL;
    if (strstr(mn, ".le")) return is_signed ? OP_SLESS_THAN_EQUAL
                                            : OP_ULESS_THAN_EQUAL;
    if (strstr(mn, ".gt")) return is_signed ? OP_SGREATER_THAN
                                            : OP_UGREATER_THAN;
    if (strstr(mn, ".lt")) return is_signed ? OP_SLESS_THAN : OP_ULESS_THAN;
    return -1;
}

static int ptx_parse_stmt(ptx_program_t *pg, char **tok, int n,
                          int pred_reg, int pred_invert)
{
    if (n <= 0 || pg->inst_count >= MAX_INSTRS)
        return 0;

    const char *mn = tok[0];
    ptx_instr_t *in = &pg->insts[pg->inst_count];
    memset(in, 0, sizeof(*in));
    in->pred_reg = pred_reg;
    in->pred_invert = pred_invert;
    in->dst_reg = -1;
    in->elem_is_float = (strstr(mn, ".f32") != NULL);
    int produced = 0;

    if (strcmp(mn, "ret") == 0) {
        in->kind = OPK_RET;
        produced = 1;
    } else if (strcmp(mn, "bar.sync") == 0 || strcmp(mn, "barrier.sync") == 0) {
        in->kind = OPK_BAR;
        produced = 1;
    } else if (strncmp(mn, "ld.global.", 10) == 0) {
        in->kind = OPK_LD_GLOBAL;
        if (n >= 2) in->dst_reg = ptx_reg_get(pg, tok[1], in->elem_is_float ? 1 : 0);
        int lb = -1, rb = -1;
        for (int k = 2; k < n; k++) {
            if (strcmp(tok[k], "[") == 0) lb = k;
            else if (strcmp(tok[k], "]") == 0) { rb = k; break; }
        }
        if (lb >= 0 && rb > lb)
            ptx_parse_addr(pg, &in->addr, tok + lb + 1, rb - lb - 1);
        produced = 1;
    } else if (strncmp(mn, "st.global.", 10) == 0) {
        in->kind = OPK_ST_GLOBAL;
        int lb = -1, rb = -1;
        for (int k = 1; k < n; k++) {
            if (strcmp(tok[k], "[") == 0) lb = k;
            else if (strcmp(tok[k], "]") == 0) { rb = k; break; }
        }
        if (lb >= 0 && rb > lb)
            ptx_parse_addr(pg, &in->addr, tok + lb + 1, rb - lb - 1);
        if (rb >= 0 && rb + 1 < n) {
            in->src[0] = ptx_resolve_src(pg, tok[rb + 1]);
            in->src_count = 1;
        }
        produced = 1;
    } else if (strncmp(mn, "ld.shared.", 10) == 0) {
        in->kind = OPK_LD_SHARED;
        if (n >= 2) in->dst_reg = ptx_reg_get(pg, tok[1], in->elem_is_float ? 1 : 0);
        int lb = -1, rb = -1;
        for (int k = 2; k < n; k++) {
            if (strcmp(tok[k], "[") == 0) lb = k;
            else if (strcmp(tok[k], "]") == 0) { rb = k; break; }
        }
        if (lb >= 0 && rb > lb)
            ptx_parse_addr(pg, &in->addr, tok + lb + 1, rb - lb - 1);
        produced = 1;
    } else if (strncmp(mn, "st.shared.", 10) == 0) {
        in->kind = OPK_ST_SHARED;
        int lb = -1, rb = -1;
        for (int k = 1; k < n; k++) {
            if (strcmp(tok[k], "[") == 0) lb = k;
            else if (strcmp(tok[k], "]") == 0) { rb = k; break; }
        }
        if (lb >= 0 && rb > lb)
            ptx_parse_addr(pg, &in->addr, tok + lb + 1, rb - lb - 1);
        if (rb >= 0 && rb + 1 < n) {
            in->src[0] = ptx_resolve_src(pg, tok[rb + 1]);
            in->src_count = 1;
        }
        produced = 1;
    } else if (strncmp(mn, "ld.param.", 9) == 0) {
        in->kind = OPK_LD_PARAM;
        if (n >= 2) in->dst_reg = ptx_reg_get(pg, tok[1], in->elem_is_float ? 1 : 0);
        int lb = -1, rb = -1;
        for (int k = 2; k < n; k++) {
            if (strcmp(tok[k], "[") == 0) lb = k;
            else if (strcmp(tok[k], "]") == 0) { rb = k; break; }
        }
        if (lb >= 0 && rb > lb) {
            in->src[0] = ptx_resolve_src(pg, tok[lb + 1]);
            in->src_count = 1;
        }
        produced = 1;
    } else if (strncmp(mn, "mov.", 4) == 0 || strncmp(mn, "cvt.", 4) == 0) {
        in->kind = OPK_MOV;
        if (n >= 2) in->dst_reg = ptx_reg_get(pg, tok[1], in->elem_is_float ? 1 : 0);
        if (n >= 3) { in->src[0] = ptx_resolve_src(pg, tok[2]); in->src_count = 1; }
        produced = 1;
    } else if (strncmp(mn, "setp.", 5) == 0) {
        in->kind = OPK_SETP;
        in->cmp = ptx_cmp_opcode(mn);
        if (n >= 2) in->dst_reg = ptx_reg_get(pg, tok[1], 2);
        if (n >= 4) {
            in->src[0] = ptx_resolve_src(pg, tok[2]);
            in->src[1] = ptx_resolve_src(pg, tok[3]);
            in->src_count = 2;
        }
        produced = 1;
    } else if (strcmp(mn, "add.f32") == 0 || strcmp(mn, "sub.f32") == 0 ||
               strcmp(mn, "mul.f32") == 0) {
        in->kind = (mn[0] == 'a') ? OPK_ADD : (mn[0] == 's') ? OPK_SUB : OPK_MUL;
        if (n >= 2) in->dst_reg = ptx_reg_get(pg, tok[1], 1);
        if (n >= 4) {
            in->src[0] = ptx_resolve_src(pg, tok[2]);
            in->src[1] = ptx_resolve_src(pg, tok[3]);
            in->src_count = 2;
        }
        produced = 1;
    } else if (strcmp(mn, "fma.f32") == 0 || strcmp(mn, "mad.f32") == 0) {
        in->kind = OPK_FMA;
        if (n >= 2) in->dst_reg = ptx_reg_get(pg, tok[1], 1);
        if (n >= 5) {
            in->src[0] = ptx_resolve_src(pg, tok[2]);
            in->src[1] = ptx_resolve_src(pg, tok[3]);
            in->src[2] = ptx_resolve_src(pg, tok[4]);
            in->src_count = 3;
        }
        produced = 1;
    }

    if (produced)
        pg->inst_count++;
    return produced;
}

static int ptx_is_type_token(const char *t)
{
    return t[0] == '.' &&
           (strncmp(t, ".u", 2) == 0 || strncmp(t, ".s", 2) == 0 ||
            strncmp(t, ".f", 2) == 0 || strncmp(t, ".b", 2) == 0 ||
            strcmp(t, ".pred") == 0);
}

static suda_result_t ptx_parse_program(const char *ptx, const char *entry,
                                       ptx_program_t *pg)
{
    memset(pg, 0, sizeof(*pg));

    ptx_lexer_t lx;
    ptx_lexer_init(&lx, ptx);
    ptx_lexer_tokenize(&lx);

    suda_result_t r = parse_signature_from_lexer(&lx, entry, &pg->sig);
    if (r != SUDA_SUCCESS) {
        ptx_lexer_free(&lx);
        return r;
    }

    size_t i = 0;

    /* Top-level .shared declarations. */
    while (i < lx.count) {
        if (strcmp(lx.tokens[i].text, ".shared") == 0 && i + 2 < lx.count) {
            const char *type = lx.tokens[i + 1].text;
            const char *name = lx.tokens[i + 2].text;
            unsigned count = 1;
            if (i + 4 < lx.count && strcmp(lx.tokens[i + 3].text, "[") == 0) {
                count = (unsigned)strtoul(lx.tokens[i + 4].text, NULL, 0);
                i += 6;
            } else {
                i += 3;
            }
            if (pg->shared_count < MAX_VARS) {
                ptx_shared_t *s = &pg->shared[pg->shared_count++];
                snprintf(s->name, sizeof(s->name), "%s", name);
                s->is_float = (strstr(type, "f32") != NULL);
                s->count = count ? count : 1;
            }
            continue;
        }
        i++;
    }

    /* Locate the entry body. */
    i = 0;
    while (i < lx.count && strcmp(lx.tokens[i].text, ".entry") != 0)
        i++;
    while (i < lx.count && strcmp(lx.tokens[i].text, "{") != 0)
        i++;
    if (i >= lx.count) {
        ptx_lexer_free(&lx);
        return SUDA_ERROR_INVALID_PTX;
    }
    i++;

    char *stmt[64];
    int stmt_n = 0;
    int guard_pred = -1, guard_invert = 0;

    while (i < lx.count) {
        const char *t = lx.tokens[i].text;
        if (strcmp(t, "}") == 0)
            break;

        if (strcmp(t, ";") == 0 || strcmp(t, "{") == 0) {
            if (stmt_n > 0) {
                if (ptx_is_type_token(stmt[0])) {
                    if (stmt_n >= 2) {
                        int type = (strstr(stmt[0], "f32") || strstr(stmt[0], "f64"))
                                       ? 1
                                       : (strstr(stmt[0], "pred") ? 2 : 0);
                        ptx_reg_get(pg, stmt[1], type);
                    }
                } else if (strcmp(stmt[0], ".reg") == 0) {
                    if (stmt_n >= 3) {
                        int type = strstr(stmt[1], "f32") ? 1
                                 : strstr(stmt[1], "pred") ? 2 : 0;
                        ptx_reg_get(pg, stmt[2], type);
                    }
                } else {
                    ptx_parse_stmt(pg, stmt, stmt_n, guard_pred, guard_invert);
                }
                stmt_n = 0;
                guard_pred = -1;
                guard_invert = 0;
            }
            i++;
            continue;
        }

        if (t[0] == '@' && stmt_n == 0) {
            const char *g = t + 1;
            int invert = 0;
            if (*g == '!') { invert = 1; g++; }
            guard_pred = ptx_reg_get(pg, g, 2);
            guard_invert = invert;
            i++;
            continue;
        }

        if (strcmp(t, ",") == 0) { i++; continue; }

        if (stmt_n < 64)
            stmt[stmt_n++] = lx.tokens[i].text;
        i++;
    }

    ptx_lexer_free(&lx);
    return SUDA_SUCCESS;
}

/* =========================================================================
 * SPIR-V writer
 * ========================================================================= */

typedef struct sw {
    suda_spirv_binary_t bin;
    uint32_t bound;

    uint32_t id_void, id_bool, id_uint, id_float, id_uvec3, id_void_fn;
    uint32_t id_ptr_uniform_float, id_ptr_uniform_uint, id_ptr_wg_float;
    uint32_t id_ptr_input_uvec3;
    uint32_t id_var_tid, id_var_ctaid;

    uint32_t id_buf_rarr[SUDA_PTX_MAX_PARAMS];
    uint32_t id_buf_struct[SUDA_PTX_MAX_PARAMS];
    uint32_t id_buf_ptr[SUDA_PTX_MAX_PARAMS];
    uint32_t id_buf_var[SUDA_PTX_MAX_PARAMS];

    uint32_t id_args_rarr, id_args_struct, id_args_ptr, id_args_var;

    uint32_t id_sh_arr[MAX_VARS];
    uint32_t id_sh_ptr[MAX_VARS];
    uint32_t id_sh_var[MAX_VARS];

    uint32_t id_entry;

    struct { uint32_t value; uint32_t id; } uconst[192];
    int uconst_n;
    struct { uint32_t raw; uint32_t id; } fconst[128];
    int fconst_n;

    uint32_t cur_block;
    int      terminated;
    ptx_program_t *pg;
} sw_t;

static void sw_push(sw_t *w, uint32_t word) { suda_spirv_binary_push(&w->bin, word); }

static uint32_t sw_id(sw_t *w) { return ++w->bound; }

static void sw_emit(sw_t *w, uint16_t opcode, uint16_t nops, const uint32_t *ops)
{
    sw_push(w, ((uint32_t)(nops + 1) << 16) | opcode);
    for (uint16_t i = 0; i < nops; i++)
        sw_push(w, ops[i]);
}

static void sw_emit2(sw_t *w, uint16_t op, uint32_t a, uint32_t b)
{ uint32_t o[2] = { a, b }; sw_emit(w, op, 2, o); }

static void sw_emit3(sw_t *w, uint16_t op, uint32_t a, uint32_t b, uint32_t c)
{ uint32_t o[3] = { a, b, c }; sw_emit(w, op, 3, o); }

static void sw_emit4(sw_t *w, uint16_t op, uint32_t a, uint32_t b, uint32_t c, uint32_t d)
{ uint32_t o[4] = { a, b, c, d }; sw_emit(w, op, 4, o); }

static uint32_t sw_const_uint(sw_t *w, uint32_t value)
{
    for (int i = 0; i < w->uconst_n; i++)
        if (w->uconst[i].value == value)
            return w->uconst[i].id;
    return 0;
}

static uint32_t sw_const_float(sw_t *w, float value)
{
    uint32_t raw;
    memcpy(&raw, &value, 4);
    for (int i = 0; i < w->fconst_n; i++)
        if (w->fconst[i].raw == raw)
            return w->fconst[i].id;
    return 0;
}

/* Collect every constant the body will need, then emit them. */
static void sw_emit_constants(sw_t *w)
{
    ptx_program_t *pg = w->pg;

    /* uint constants */
    uint32_t uvals[192];
    int un = 0;
    #define UADD(v) do { \
        uint32_t _v = (uint32_t)(v); int _seen = 0; \
        for (int _i = 0; _i < un; _i++) if (uvals[_i] == _v) { _seen = 1; break; } \
        if (!_seen && un < 192) uvals[un++] = _v; \
    } while (0)

    UADD(0);
    int need_barrier = 0;
    for (int i = 0; i < pg->inst_count; i++) {
        ptx_instr_t *in = &pg->insts[i];
        if (in->kind == OPK_BAR) need_barrier = 1;
        if (in->kind == OPK_LD_GLOBAL || in->kind == OPK_ST_GLOBAL ||
            in->kind == OPK_LD_SHARED || in->kind == OPK_ST_SHARED)
            UADD(in->addr.add_imm);
        for (int s = 0; s < in->src_count; s++) {
            if (in->src[s].kind == SK_IMM) UADD(in->src[s].imm);
            if (in->src[s].kind == SK_SCALAR) {
                int slot = ptx_scalar_slot(&pg->sig, in->src[s].name);
                if (slot >= 0) UADD(slot);
            }
        }
    }
    if (need_barrier) { UADD(2); UADD(BARRIER_SEMANTICS); }
    for (int s = 0; s < pg->shared_count; s++)
        UADD(pg->shared[s].count);

    for (int i = 0; i < un; i++) {
        uint32_t id = sw_id(w);
        sw_emit3(w, OP_CONSTANT, w->id_uint, id, uvals[i]);
        if (w->uconst_n < 192) {
            w->uconst[w->uconst_n].value = uvals[i];
            w->uconst[w->uconst_n].id = id;
            w->uconst_n++;
        }
    }
    #undef UADD

    /* float constants */
    float fvals[128];
    int fn = 0;
    #define FADD(v) do { \
        float _v = (float)(v); uint32_t _raw; memcpy(&_raw, &_v, 4); int _seen = 0; \
        for (int _i = 0; _i < fn; _i++) { uint32_t _r2; memcpy(&_r2, &fvals[_i], 4); \
            if (_r2 == _raw) { _seen = 1; break; } } \
        if (!_seen && fn < 128) fvals[fn++] = _v; \
    } while (0)

    FADD(0.0f);
    for (int i = 0; i < pg->inst_count; i++) {
        ptx_instr_t *in = &pg->insts[i];
        for (int s = 0; s < in->src_count; s++)
            if (in->src[s].kind == SK_IMM) FADD((float)in->src[s].imm);
    }
    for (int i = 0; i < fn; i++) {
        uint32_t raw; memcpy(&raw, &fvals[i], 4);
        uint32_t id = sw_id(w);
        sw_emit3(w, OP_CONSTANT, w->id_float, id, raw);
        if (w->fconst_n < 128) {
            w->fconst[w->fconst_n].raw = raw;
            w->fconst[w->fconst_n].id = id;
            w->fconst_n++;
        }
    }
    #undef FADD
}

/* ---- Body emission ---- */

static uint32_t sw_addr_index(sw_t *w, const ptx_addr_t *addr)
{
    uint32_t base = 0;
    if (addr->idx_reg >= 0)
        base = w->pg->regs[addr->idx_reg].id;
    if (addr->add_imm != 0) {
        uint32_t add = sw_const_uint(w, (uint32_t)addr->add_imm);
        if (base == 0)
            return add;
        uint32_t id = sw_id(w);
        sw_emit4(w, OP_IADD, w->id_uint, id, base, add);
        return id;
    }
    return base ? base : sw_const_uint(w, 0);
}

static uint32_t sw_src_uint(sw_t *w, const ptx_src_t *s)
{
    switch (s->kind) {
    case SK_IMM:
        return sw_const_uint(w, (uint32_t)s->imm);
    case SK_REG: {
        int idx = ptx_reg_find(w->pg, s->name);
        if (idx >= 0 && w->pg->regs[idx].id)
            return w->pg->regs[idx].id;
        return sw_const_uint(w, 0);
    }
    case SK_SCALAR: {
        int slot = ptx_scalar_slot(&w->pg->sig, s->name);
        if (slot < 0)
            return sw_const_uint(w, 0);
        uint32_t c0 = sw_const_uint(w, 0);
        uint32_t cs = sw_const_uint(w, (uint32_t)slot);
        uint32_t ptr = sw_id(w);
        uint32_t o[5] = { w->id_ptr_uniform_uint, ptr, w->id_args_var, c0, cs };
        sw_emit(w, OP_ACCESS_CHAIN, 5, o);
        uint32_t raw = sw_id(w);
        sw_emit3(w, OP_LOAD, w->id_uint, raw, ptr);
        return raw;
    }
    case SK_TID:
    case SK_CTAID: {
        uint32_t var = (s->kind == SK_TID) ? w->id_var_tid : w->id_var_ctaid;
        uint32_t v = sw_id(w);
        sw_emit3(w, OP_LOAD, w->id_uvec3, v, var);
        uint32_t comp = sw_id(w);
        sw_emit4(w, OP_COMPOSITE_EXTRACT, w->id_uint, comp, v, 0);
        return comp;
    }
    default:
        return sw_const_uint(w, 0);
    }
}

static uint32_t sw_src_float(sw_t *w, const ptx_src_t *s)
{
    if (s->kind == SK_IMM)
        return sw_const_float(w, (float)s->imm);
    if (s->kind == SK_REG) {
        int idx = ptx_reg_find(w->pg, s->name);
        if (idx >= 0 && w->pg->regs[idx].id)
            return w->pg->regs[idx].id;
        return sw_const_float(w, 0.0f);
    }
    if (s->kind == SK_SCALAR) {
        int slot = ptx_scalar_slot(&w->pg->sig, s->name);
        if (slot < 0)
            return sw_const_float(w, 0.0f);
        uint32_t c0 = sw_const_uint(w, 0);
        uint32_t cs = sw_const_uint(w, (uint32_t)slot);
        uint32_t ptr = sw_id(w);
        uint32_t o[5] = { w->id_ptr_uniform_uint, ptr, w->id_args_var, c0, cs };
        sw_emit(w, OP_ACCESS_CHAIN, 5, o);
        uint32_t raw = sw_id(w);
        sw_emit3(w, OP_LOAD, w->id_uint, raw, ptr);
        uint32_t f = sw_id(w);
        sw_emit3(w, OP_BITCAST, w->id_float, f, raw);
        return f;
    }
    return sw_const_float(w, 0.0f);
}

static void sw_set_dst(sw_t *w, int dst, uint32_t id)
{
    if (dst >= 0)
        w->pg->regs[dst].id = id;
}

static void sw_emit_instr(sw_t *w, ptx_instr_t *in)
{
    switch (in->kind) {
    case OPK_LD_GLOBAL: {
        int b = ptx_buffer_binding(&w->pg->sig, in->addr.base);
        if (b < 0) b = 0;
        uint32_t idx = sw_addr_index(w, &in->addr);
        uint32_t c0 = sw_const_uint(w, 0);
        uint32_t ptr = sw_id(w);
        uint32_t o[5] = { w->id_ptr_uniform_float, ptr, w->id_buf_var[b], c0, idx };
        sw_emit(w, OP_ACCESS_CHAIN, 5, o);
        uint32_t val = sw_id(w);
        sw_emit3(w, OP_LOAD, w->id_float, val, ptr);
        sw_set_dst(w, in->dst_reg, val);
        break;
    }
    case OPK_ST_GLOBAL: {
        int b = ptx_buffer_binding(&w->pg->sig, in->addr.base);
        if (b < 0) b = 0;
        uint32_t idx = sw_addr_index(w, &in->addr);
        uint32_t c0 = sw_const_uint(w, 0);
        uint32_t ptr = sw_id(w);
        uint32_t o[5] = { w->id_ptr_uniform_float, ptr, w->id_buf_var[b], c0, idx };
        sw_emit(w, OP_ACCESS_CHAIN, 5, o);
        uint32_t val = sw_src_float(w, &in->src[0]);
        sw_emit2(w, OP_STORE, ptr, val);
        break;
    }
    case OPK_LD_SHARED: {
        int s = ptx_shared_find(w->pg, in->addr.base);
        if (s < 0) { sw_set_dst(w, in->dst_reg, sw_const_float(w, 0.0f)); break; }
        uint32_t idx = sw_addr_index(w, &in->addr);
        uint32_t ptr = sw_id(w);
        uint32_t o[4] = { w->id_ptr_wg_float, ptr, w->id_sh_var[s], idx };
        sw_emit(w, OP_ACCESS_CHAIN, 4, o);
        uint32_t val = sw_id(w);
        sw_emit3(w, OP_LOAD, w->id_float, val, ptr);
        sw_set_dst(w, in->dst_reg, val);
        break;
    }
    case OPK_ST_SHARED: {
        int s = ptx_shared_find(w->pg, in->addr.base);
        if (s < 0) break;
        uint32_t idx = sw_addr_index(w, &in->addr);
        uint32_t ptr = sw_id(w);
        uint32_t o[4] = { w->id_ptr_wg_float, ptr, w->id_sh_var[s], idx };
        sw_emit(w, OP_ACCESS_CHAIN, 4, o);
        uint32_t val = sw_src_float(w, &in->src[0]);
        sw_emit2(w, OP_STORE, ptr, val);
        break;
    }
    case OPK_LD_PARAM: {
        int slot = -1;
        if (in->src_count > 0 && in->src[0].kind == SK_SCALAR)
            slot = ptx_scalar_slot(&w->pg->sig, in->src[0].name);
        if (slot < 0) { sw_set_dst(w, in->dst_reg, sw_const_uint(w, 0)); break; }
        uint32_t c0 = sw_const_uint(w, 0);
        uint32_t cs = sw_const_uint(w, (uint32_t)slot);
        uint32_t ptr = sw_id(w);
        uint32_t o[5] = { w->id_ptr_uniform_uint, ptr, w->id_args_var, c0, cs };
        sw_emit(w, OP_ACCESS_CHAIN, 5, o);
        uint32_t raw = sw_id(w);
        sw_emit3(w, OP_LOAD, w->id_uint, raw, ptr);
        if (in->elem_is_float) {
            uint32_t f = sw_id(w);
            sw_emit3(w, OP_BITCAST, w->id_float, f, raw);
            sw_set_dst(w, in->dst_reg, f);
        } else {
            sw_set_dst(w, in->dst_reg, raw);
        }
        break;
    }
    case OPK_MOV: {
        int is_float = (in->dst_reg >= 0 && w->pg->regs[in->dst_reg].type == 1);
        uint32_t v = is_float ? sw_src_float(w, &in->src[0])
                              : sw_src_uint(w, &in->src[0]);
        sw_set_dst(w, in->dst_reg, v);
        break;
    }
    case OPK_SETP: {
        uint32_t a = sw_src_uint(w, &in->src[0]);
        uint32_t b = sw_src_uint(w, &in->src[1]);
        uint32_t res = sw_id(w);
        uint16_t op = (in->cmp < 0) ? OP_IEQUAL : (uint16_t)in->cmp;
        sw_emit4(w, op, w->id_bool, res, a, b);
        sw_set_dst(w, in->dst_reg, res);
        break;
    }
    case OPK_ADD:
    case OPK_SUB:
    case OPK_MUL: {
        uint32_t a = sw_src_float(w, &in->src[0]);
        uint32_t b = sw_src_float(w, &in->src[1]);
        uint32_t res = sw_id(w);
        uint16_t op = (in->kind == OPK_ADD) ? OP_FADD
                     : (in->kind == OPK_SUB) ? OP_FSUB : OP_FMUL;
        sw_emit4(w, op, w->id_float, res, a, b);
        sw_set_dst(w, in->dst_reg, res);
        break;
    }
    case OPK_FMA: {
        uint32_t a = sw_src_float(w, &in->src[0]);
        uint32_t b = sw_src_float(w, &in->src[1]);
        uint32_t c = sw_src_float(w, &in->src[2]);
        uint32_t t = sw_id(w);
        sw_emit4(w, OP_FMUL, w->id_float, t, a, b);
        uint32_t res = sw_id(w);
        sw_emit4(w, OP_FADD, w->id_float, res, t, c);
        sw_set_dst(w, in->dst_reg, res);
        break;
    }
    case OPK_BAR: {
        uint32_t s = sw_const_uint(w, 2);
        uint32_t sem = sw_const_uint(w, BARRIER_SEMANTICS);
        sw_emit3(w, OP_CONTROL_BARRIER, s, s, sem);
        break;
    }
    default:
        break;
    }
}

/* Emit a selection block containing one-or-more instructions with the same
 * predicate guard, then continue in a fresh merge block. */
static void sw_emit_guarded(sw_t *w, int pred, int invert,
                            int start, int end)
{
    uint32_t merge = sw_id(w);
    uint32_t exec = sw_id(w);
    uint32_t cond = w->pg->regs[pred].id;

    sw_emit2(w, OP_SELECTION_MERGE, merge, 0);
    if (invert)
        sw_emit3(w, OP_BRANCH_CONDITIONAL, cond, merge, exec);
    else
        sw_emit3(w, OP_BRANCH_CONDITIONAL, cond, exec, merge);

    sw_emit(w, OP_LABEL, 1, &exec);
    int only_ret = (end - start == 1 && w->pg->insts[start].kind == OPK_RET);
    if (only_ret) {
        sw_emit(w, OP_RETURN, 0, NULL);
    } else {
        for (int i = start; i < end; i++)
            sw_emit_instr(w, &w->pg->insts[i]);
        sw_emit(w, OP_BRANCH, 1, &merge);
    }
    sw_emit(w, OP_LABEL, 1, &merge);
    w->cur_block = merge;
}

static void sw_emit_body(sw_t *w)
{
    ptx_program_t *pg = w->pg;
    int i = 0;
    while (i < pg->inst_count) {
        ptx_instr_t *in = &pg->insts[i];

        if (in->pred_reg >= 0) {
            int j = i + 1;
            while (j < pg->inst_count &&
                   pg->insts[j].pred_reg == in->pred_reg &&
                   pg->insts[j].pred_invert == in->pred_invert)
                j++;
            /* A lone predicated `ret` collapses to a guarded return; a run of
             * other instructions is emitted as one selection block. */
            sw_emit_guarded(w, in->pred_reg, in->pred_invert, i, j);
            i = j;
            continue;
        }

        if (in->kind == OPK_RET) {
            sw_emit(w, OP_RETURN, 0, NULL);
            w->terminated = 1;
            i++;
            continue;
        }

        sw_emit_instr(w, in);
        i++;
    }
}

/* =========================================================================
 * Compile
 * ========================================================================= */

static suda_result_t sw_compile(ptx_program_t *pg, unsigned bx, unsigned by,
                                unsigned bz, suda_spirv_binary_t *out)
{
    sw_t w;
    memset(&w, 0, sizeof(w));
    w.pg = pg;
    suda_spirv_binary_init(&w.bin);

    /* ---- Plan module ids ---- */
    w.id_void = sw_id(&w);
    w.id_bool = sw_id(&w);
    w.id_uint = sw_id(&w);
    w.id_float = sw_id(&w);
    w.id_uvec3 = sw_id(&w);
    w.id_void_fn = sw_id(&w);
    w.id_ptr_uniform_float = sw_id(&w);
    w.id_ptr_uniform_uint = sw_id(&w);
    w.id_ptr_wg_float = sw_id(&w);
    w.id_ptr_input_uvec3 = sw_id(&w);
    w.id_var_tid = sw_id(&w);
    w.id_var_ctaid = sw_id(&w);

    for (int b = 0; b < pg->sig.buffer_count; b++) {
        w.id_buf_rarr[b] = sw_id(&w);
        w.id_buf_struct[b] = sw_id(&w);
        w.id_buf_ptr[b] = sw_id(&w);
        w.id_buf_var[b] = sw_id(&w);
    }
    if (pg->sig.scalar_count > 0) {
        w.id_args_rarr = sw_id(&w);
        w.id_args_struct = sw_id(&w);
        w.id_args_ptr = sw_id(&w);
        w.id_args_var = sw_id(&w);
    }
    for (int s = 0; s < pg->shared_count; s++) {
        w.id_sh_arr[s] = sw_id(&w);
        w.id_sh_ptr[s] = sw_id(&w);
        w.id_sh_var[s] = sw_id(&w);
    }
    w.id_entry = sw_id(&w);

    /* ---- Header ---- */
    uint32_t header[5] = { 0x07230203u, 0x00010300u, 0x00000000u, 0, 0 };
    for (int i = 0; i < 5; i++)
        sw_push(&w, header[i]);

    /* ---- Capability / memory model ---- */
    uint32_t cap = 1; /* Shader */
    sw_emit(&w, OP_CAPABILITY, 1, &cap);
    uint32_t mm[2] = { 0, 1 }; /* Logical, GLSL450 */
    sw_emit(&w, OP_MEMORY_MODEL, 2, mm);

    /* ---- Entry point ---- */
    {
        uint32_t ops[64];
        int k = 0;
        ops[k++] = EXEC_MODEL_GLCOMPUTE;
        ops[k++] = w.id_entry;
        const char *name = pg->sig.entry[0] ? pg->sig.entry : "main";
        size_t nl = strlen(name) + 1;
        size_t nw = (nl + 3) / 4;
        for (size_t wi = 0; wi < nw; wi++) {
            uint32_t word = 0;
            for (int b = 0; b < 4; b++) {
                size_t idx = wi * 4 + b;
                char c = idx < nl ? name[idx] : '\0';
                word |= (uint32_t)(unsigned char)c << (8 * b);
            }
            ops[k++] = word;
        }
        /* Vulkan OpEntryPoint interface lists only Input/Output variables. */
        ops[k++] = w.id_var_tid;
        ops[k++] = w.id_var_ctaid;
        sw_emit(&w, OP_ENTRY_POINT, (uint16_t)k, ops);
    }

    /* ---- Execution mode ---- */
    {
        uint32_t ops[5] = { w.id_entry, EXEC_MODE_LOCAL_SIZE,
                            bx ? bx : 1, by ? by : 1, bz ? bz : 1 };
        sw_emit(&w, OP_EXECUTION_MODE, 5, ops);
    }

    /* ---- Decorations ---- */
    for (int b = 0; b < pg->sig.buffer_count; b++) {
        sw_emit3(&w, OP_DECORATE, w.id_buf_rarr[b], DEC_ARRAY_STRIDE, 4);
        sw_emit2(&w, OP_DECORATE, w.id_buf_struct[b], DEC_BLOCK);
        sw_emit(&w, OP_MEMBER_DECORATE, 4,
                (uint32_t[]){ w.id_buf_struct[b], 0, DEC_OFFSET, 0 });
        sw_emit3(&w, OP_DECORATE, w.id_buf_var[b], DEC_DESCRIPTOR_SET, 0);
        sw_emit3(&w, OP_DECORATE, w.id_buf_var[b], DEC_BINDING, (uint32_t)b);
    }
    if (pg->sig.scalar_count > 0) {
        sw_emit3(&w, OP_DECORATE, w.id_args_rarr, DEC_ARRAY_STRIDE, 4);
        sw_emit2(&w, OP_DECORATE, w.id_args_struct, DEC_BLOCK);
        sw_emit(&w, OP_MEMBER_DECORATE, 4,
                (uint32_t[]){ w.id_args_struct, 0, DEC_OFFSET, 0 });
        sw_emit3(&w, OP_DECORATE, w.id_args_var, DEC_DESCRIPTOR_SET, 0);
        sw_emit3(&w, OP_DECORATE, w.id_args_var, DEC_BINDING,
                 (uint32_t)pg->sig.buffer_count);
    }
    sw_emit3(&w, OP_DECORATE, w.id_var_tid, DEC_BUILTIN, BUILTIN_LOCAL_INVOCATION_ID);
    sw_emit3(&w, OP_DECORATE, w.id_var_ctaid, DEC_BUILTIN, BUILTIN_WORKGROUP_ID);

    /* ---- Types ---- */
    sw_emit(&w, OP_TYPE_VOID, 1, &w.id_void);
    sw_emit(&w, OP_TYPE_BOOL, 1, &w.id_bool);
    sw_emit(&w, OP_TYPE_INT, 3, (uint32_t[]){ w.id_uint, 32, 0 });
    sw_emit(&w, OP_TYPE_FLOAT, 2, (uint32_t[]){ w.id_float, 32 });
    sw_emit(&w, OP_TYPE_VECTOR, 3, (uint32_t[]){ w.id_uvec3, w.id_uint, 3 });
    sw_emit(&w, OP_TYPE_FUNCTION, 2, (uint32_t[]){ w.id_void_fn, w.id_void });
    sw_emit(&w, OP_TYPE_POINTER, 3,
            (uint32_t[]){ w.id_ptr_uniform_float, SC_STORAGE_BUFFER, w.id_float });
    sw_emit(&w, OP_TYPE_POINTER, 3,
            (uint32_t[]){ w.id_ptr_uniform_uint, SC_STORAGE_BUFFER, w.id_uint });
    sw_emit(&w, OP_TYPE_POINTER, 3,
            (uint32_t[]){ w.id_ptr_wg_float, SC_WORKGROUP, w.id_float });
    sw_emit(&w, OP_TYPE_POINTER, 3,
            (uint32_t[]){ w.id_ptr_input_uvec3, SC_INPUT, w.id_uvec3 });

    /* ---- Constants (all needed, emitted before use) ---- */
    sw_emit_constants(&w);

    /* ---- Remaining types ---- */
    for (int b = 0; b < pg->sig.buffer_count; b++) {
        sw_emit2(&w, OP_TYPE_RUNTIME_ARRAY, w.id_buf_rarr[b], w.id_float);
        sw_emit2(&w, OP_TYPE_STRUCT, w.id_buf_struct[b], w.id_buf_rarr[b]);
        sw_emit3(&w, OP_TYPE_POINTER, w.id_buf_ptr[b], SC_STORAGE_BUFFER, w.id_buf_struct[b]);
    }
    if (pg->sig.scalar_count > 0) {
        sw_emit2(&w, OP_TYPE_RUNTIME_ARRAY, w.id_args_rarr, w.id_uint);
        sw_emit2(&w, OP_TYPE_STRUCT, w.id_args_struct, w.id_args_rarr);
        sw_emit3(&w, OP_TYPE_POINTER, w.id_args_ptr, SC_STORAGE_BUFFER, w.id_args_struct);
    }
    for (int s = 0; s < pg->shared_count; s++) {
        uint32_t cnt = sw_const_uint(&w, pg->shared[s].count);
        sw_emit3(&w, OP_TYPE_ARRAY, w.id_sh_arr[s], w.id_float, cnt);
        sw_emit3(&w, OP_TYPE_POINTER, w.id_sh_ptr[s], SC_WORKGROUP, w.id_sh_arr[s]);
    }

    /* ---- Global variables ---- */
    for (int b = 0; b < pg->sig.buffer_count; b++)
        sw_emit3(&w, OP_VARIABLE, w.id_buf_ptr[b], w.id_buf_var[b], SC_STORAGE_BUFFER);
    if (pg->sig.scalar_count > 0)
        sw_emit3(&w, OP_VARIABLE, w.id_args_ptr, w.id_args_var, SC_STORAGE_BUFFER);
    for (int s = 0; s < pg->shared_count; s++)
        sw_emit3(&w, OP_VARIABLE, w.id_sh_ptr[s], w.id_sh_var[s], SC_WORKGROUP);
    sw_emit3(&w, OP_VARIABLE, w.id_ptr_input_uvec3, w.id_var_tid, SC_INPUT);
    sw_emit3(&w, OP_VARIABLE, w.id_ptr_input_uvec3, w.id_var_ctaid, SC_INPUT);

    /* ---- Function ---- */
    sw_emit4(&w, OP_FUNCTION, w.id_void, w.id_entry, 0, w.id_void_fn);
    w.cur_block = sw_id(&w);
    sw_emit(&w, OP_LABEL, 1, &w.cur_block);

    sw_emit_body(&w);

    if (!w.terminated)
        sw_emit(&w, OP_RETURN, 0, NULL);
    sw_emit(&w, OP_FUNCTION_END, 0, NULL);

    w.bin.words[3] = w.bound + 1;

    *out = w.bin;
    return SUDA_SUCCESS;
}

suda_result_t suda_ptx2spv_compile_ex(const char *ptx_source,
                                      const suda_ptx_signature_t *sig,
                                      unsigned block_x, unsigned block_y,
                                      unsigned block_z,
                                      suda_spirv_binary_t *binary_out)
{
    if (!ptx_source || !sig || !binary_out)
        return SUDA_ERROR_INVALID_VALUE;

    ptx_program_t *pg = calloc(1, sizeof(*pg));
    if (!pg)
        return SUDA_ERROR_OUT_OF_MEMORY;

    suda_result_t r = ptx_parse_program(ptx_source, sig->entry[0] ? sig->entry : NULL, pg);
    if (r != SUDA_SUCCESS) {
        free(pg);
        return r;
    }

    r = sw_compile(pg, block_x, block_y, block_z, binary_out);
    free(pg);
    return r;
}

suda_result_t suda_ptx2spv_compile(const char *ptx_source,
                                   suda_spirv_binary_t *binary_out)
{
    if (!ptx_source || !binary_out)
        return SUDA_ERROR_INVALID_VALUE;

    suda_ptx_signature_t sig;
    suda_result_t r = suda_ptx2spv_parse_signature(ptx_source, NULL, &sig);
    if (r != SUDA_SUCCESS)
        return r;
    return suda_ptx2spv_compile_ex(ptx_source, &sig, 1, 1, 1, binary_out);
}

suda_result_t suda_ptx2spv_compile_file(const char *path,
                                        suda_spirv_binary_t *binary_out)
{
    if (!path || !binary_out)
        return SUDA_ERROR_INVALID_VALUE;

    FILE *f = fopen(path, "rb");
    if (!f)
        return SUDA_ERROR_FILE_NOT_FOUND;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return SUDA_ERROR_INVALID_PTX; }
    char *buf = malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return SUDA_ERROR_OUT_OF_MEMORY; }
    size_t rd = fread(buf, 1, (size_t)sz, f);
    buf[rd] = '\0';
    fclose(f);
    suda_result_t r = suda_ptx2spv_compile(buf, binary_out);
    free(buf);
    return r;
}

/* =========================================================================
 * Binary buffer helpers
 * ========================================================================= */

void suda_spirv_binary_init(suda_spirv_binary_t *bin)
{
    bin->words = NULL;
    bin->count = 0;
    bin->cap = 0;
}

void suda_spirv_binary_push(suda_spirv_binary_t *bin, uint32_t word)
{
    if (bin->count >= bin->cap) {
        size_t nc = bin->cap ? bin->cap * 2 : 128;
        uint32_t *nw = realloc(bin->words, nc * sizeof(uint32_t));
        if (!nw)
            return;
        bin->words = nw;
        bin->cap = nc;
    }
    bin->words[bin->count++] = word;
}

void suda_spirv_binary_destroy(suda_spirv_binary_t *bin)
{
    if (!bin)
        return;
    free(bin->words);
    bin->words = NULL;
    bin->count = 0;
    bin->cap = 0;
}
