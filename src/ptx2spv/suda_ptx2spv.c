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
    OP_EXT_INST_IMPORT = 11, OP_EXT_INST = 12, OP_FDIV = 136,
    OP_CONVERT_FTO_U = 109, OP_CONVERT_FTO_S = 110,
    OP_CONVERT_STO_F = 111, OP_CONVERT_UTO_F = 112,
    OP_CAPABILITY = 17, OP_MEMORY_MODEL = 14, OP_ENTRY_POINT = 15,
    OP_EXECUTION_MODE = 16,
    OP_DECORATE = 71, OP_MEMBER_DECORATE = 72,
    OP_TYPE_VOID = 19, OP_TYPE_BOOL = 20, OP_TYPE_INT = 21, OP_TYPE_FLOAT = 22,
    OP_TYPE_VECTOR = 23, OP_TYPE_ARRAY = 28, OP_TYPE_RUNTIME_ARRAY = 29,
    OP_TYPE_STRUCT = 30, OP_TYPE_POINTER = 32, OP_TYPE_FUNCTION = 33,
    OP_CONSTANT_FALSE = 41,
    OP_CONSTANT = 43,
    OP_CONSTANT_COMPOSITE = 44,
    OP_VARIABLE = 59,
    OP_FUNCTION = 54, OP_FUNCTION_END = 56,
    OP_LABEL = 248, OP_RETURN = 253,
    OP_LOAD = 61, OP_STORE = 62, OP_ACCESS_CHAIN = 65,
    OP_COMPOSITE_EXTRACT = 81, OP_BITCAST = 124,
    OP_UCONVERT = 113, OP_SCONVERT = 114,
    OP_IADD = 128, OP_FADD = 129, OP_ISUB = 130, OP_FSUB = 131,
    OP_IMUL = 132, OP_FMUL = 133,
    OP_SNEGATE = 126, OP_FNEGATE = 127,
    OP_SHIFT_RIGHT_LOGICAL = 194, OP_SHIFT_LEFT_LOGICAL = 196,
    OP_SHIFT_RIGHT_ARITHMETIC = 195,
    OP_LOGICAL_NOT_EQUAL = 165, OP_LOGICAL_OR = 166, OP_LOGICAL_AND = 167,
    OP_LOGICAL_NOT = 168,
    OP_BITWISE_OR = 197, OP_BITWISE_XOR = 198, OP_BITWISE_AND = 199,
    OP_NOT = 200, OP_ATOMIC_IADD = 234,
    OP_IEQUAL = 170, OP_INOT_EQUAL = 171,
    OP_UGREATER_THAN = 172, OP_SGREATER_THAN = 173,
    OP_UGREATER_THAN_EQUAL = 174, OP_SGREATER_THAN_EQUAL = 175,
    OP_ULESS_THAN = 176, OP_SLESS_THAN = 177,
    OP_ULESS_THAN_EQUAL = 178, OP_SLESS_THAN_EQUAL = 179,
    OP_FORD_EQUAL = 180, OP_FORD_NOT_EQUAL = 182,
    OP_FORD_LESS_THAN = 184, OP_FORD_GREATER_THAN = 186,
    OP_FORD_LESS_THAN_EQUAL = 188, OP_FORD_GREATER_THAN_EQUAL = 190,
    OP_SELECTION_MERGE = 247, OP_LOOP_MERGE = 246,
    OP_BRANCH = 249, OP_BRANCH_CONDITIONAL = 250,
    OP_PHI = 245,
    OP_CONTROL_BARRIER = 224
};

enum {
    DEC_BLOCK = 2, DEC_BUFFER_BLOCK = 3, DEC_ARRAY_STRIDE = 6,
    DEC_BUILTIN = 11, DEC_BINDING = 33, DEC_DESCRIPTOR_SET = 34, DEC_OFFSET = 35
};

enum { SC_UNIFORM = 2, SC_INPUT = 1, SC_WORKGROUP = 4, SC_FUNCTION = 7,
       SC_STORAGE_BUFFER = 12 };

enum {
    BUILTIN_NUM_WORKGROUPS      = 24,  /* %nctaid */
    BUILTIN_WORKGROUP_SIZE      = 25,  /* %ntid (constant) */
    BUILTIN_WORKGROUP_ID        = 26,  /* %ctaid */
    BUILTIN_LOCAL_INVOCATION_ID = 27   /* %tid */
};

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
    OPK_LD_LOCAL, OPK_ST_LOCAL,
    OPK_LD_PARAM, OPK_MOV, OPK_SETP, OPK_ADD, OPK_SUB, OPK_MUL, OPK_FMA,
    OPK_IADD, OPK_ISUB, OPK_IMUL, OPK_IMAD, OPK_MUL_WIDE, OPK_CVTA,
    OPK_BAR, OPK_RET, OPK_BRA, OPK_LABEL,
    OPK_BITOP, OPK_PREDOP, OPK_ATOM_ADD, OPK_UNARY_F, OPK_BINARY_F, OPK_FDIV,
    OPK_RCP, OPK_SELP, OPK_I2F, OPK_F2I, OPK_FNEG, OPK_INEG
} ptx_opkind_t;

/* Sub-word load kind stored in ptx_instr.cmp (0 = full 32-bit word). */
enum { SW_NONE = 0, SW_U8 = 1, SW_S8 = 2, SW_U16 = 3, SW_S16 = 4 };

typedef enum { SK_REG, SK_IMM, SK_SCALAR, SK_TID, SK_CTAID, SK_NTID, SK_NCTAID }
    src_kind_t;

typedef struct ptx_src {
    src_kind_t kind;
    char       name[32];
    int        imm;
    int        comp;   /* .x/.y/.z component for special registers */
    int        is_float_imm;
    float      fimm;
} ptx_src_t;

/* Address expression in reverse-polish notation (evaluates to a byte offset). */
enum {
    EX_LEAF_REG = 0, EX_LEAF_IMM = 1, EX_LEAF_SCALAR = 2, EX_LEAF_SPECIAL = 3,
    EX_OP_ADD = 4, EX_OP_SUB = 5, EX_OP_MUL = 6
};

typedef struct ptx_expr_item {
    int     kind;
    int     reg;      /* register index for EX_LEAF_REG */
    int64_t imm;
    char    name[32];
    int     comp;
} ptx_expr_item_t;

#define PTX_EXPR_MAX 24

typedef struct ptx_expr {
    int             n;
    ptx_expr_item_t items[PTX_EXPR_MAX];
} ptx_expr_t;

enum { AB_PARAM = 0, AB_SHARED = 1, AB_REG = 2, AB_NONE = 3 };

typedef struct ptx_addr {
    int        base_kind;   /* AB_* */
    int        base_index;  /* binding / shared idx / register idx */
    ptx_expr_t expr;        /* byte-offset expression added to the base */
} ptx_addr_t;

typedef struct ptx_instr {
    ptx_opkind_t kind;
    int          elem_is_float;
    int          is64;
    int          signed_op;
    int          pred_reg;
    int          pred_invert;
    int          dst_reg;
    ptx_src_t    src[4];
    int          src_count;
    ptx_addr_t   addr;
    int          cmp;
    int          vec_count;  /* .v2/.v4 element count (0 = scalar) */
    int          vec_reg[4]; /* tuple register indices (dst for load, src for store) */
    int          label;      /* target label id for OPK_BRA */
    char         label_name[32];
} ptx_instr_t;

#define MAX_REGS   256
#define MAX_INSTRS 2048
#define MAX_VARS   32

enum { RT_I32 = 0, RT_F32 = 1, RT_PRED = 2, RT_I64 = 3 };

typedef struct ptx_reg {
    char     name[32];
    int      type;   /* RT_* */
    uint32_t id;
    /* Pointer provenance for 64-bit address registers (cvta/add.s64 chains). */
    int      prov_binding;  /* -2 = none, -1 = shared, >=0 = global buffer binding */
    int      prov_shared;   /* shared variable index when prov_binding == -1 */
    uint32_t prov_off;      /* byte-offset id relative to the base (0 if none) */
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
    unsigned     local_bytes;   /* total .local per-thread depot size (bytes) */
    struct { char name[32]; unsigned base; } local_sym[MAX_VARS];
    int          local_sym_count;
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
        if (name[1] == 'r' && name[2] == 'd') return RT_I64;
        if (name[1] == 'f') return RT_F32;
        if (name[1] == 'p') return RT_PRED;
    }
    return RT_I32;
}

static int ptx_type_from_str(const char *t)
{
    if (strstr(t, "u64") || strstr(t, "s64") || strstr(t, "b64")) return RT_I64;
    if (strstr(t, "f32") || strstr(t, "f64")) return RT_F32;
    if (strstr(t, "pred")) return RT_PRED;
    return RT_I32;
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
    pg->regs[idx].prov_binding = -2;
    pg->regs[idx].prov_shared = -1;
    pg->regs[idx].prov_off = 0;
    return idx;
}

static int ptx_shared_find(ptx_program_t *pg, const char *name)
{
    for (int i = 0; i < pg->shared_count; i++)
        if (strcmp(pg->shared[i].name, name) == 0)
            return i;
    return -1;
}

/* Byte base offset of a named `.local` depot symbol (0 if unknown). */
static unsigned ptx_local_base(ptx_program_t *pg, const char *name)
{
    for (int i = 0; i < pg->local_sym_count; i++)
        if (strcmp(pg->local_sym[i].name, name) == 0)
            return pg->local_sym[i].base;
    return 0;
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

    if (strncmp(tok, "%nctaid", 7) == 0) {
        s.kind = SK_NCTAID;
        s.comp = (tok[7] == '.' && tok[8] == 'y') ? 1
               : (tok[7] == '.' && tok[8] == 'z') ? 2 : 0;
        return s;
    }
    if (strncmp(tok, "%ntid", 5) == 0) {
        s.kind = SK_NTID;
        s.comp = (tok[5] == '.' && tok[6] == 'y') ? 1
               : (tok[5] == '.' && tok[6] == 'z') ? 2 : 0;
        return s;
    }
    if (strncmp(tok, "%ctaid", 6) == 0) {
        s.kind = SK_CTAID;
        s.comp = (tok[6] == '.' && tok[7] == 'y') ? 1
               : (tok[6] == '.' && tok[7] == 'z') ? 2 : 0;
        return s;
    }
    if (strncmp(tok, "%tid", 4) == 0) {
        s.kind = SK_TID;
        s.comp = (tok[4] == '.' && tok[5] == 'y') ? 1
               : (tok[4] == '.' && tok[5] == 'z') ? 2 : 0;
        return s;
    }

    if (tok[0] == '0' && (tok[1] == 'f' || tok[1] == 'F') &&
        strlen(tok) > 2) {
        uint32_t bits = (uint32_t)strtoul(tok + 2, NULL, 16);
        s.kind = SK_IMM;
        s.is_float_imm = 1;
        memcpy(&s.fimm, &bits, sizeof(float));
        return s;
    }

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

static void ex_emit(ptx_expr_t *ex, int kind, int reg, int64_t imm,
                    const char *name, int comp)
{
    if (ex->n >= PTX_EXPR_MAX)
        return;
    ptx_expr_item_t *it = &ex->items[ex->n++];
    it->kind = kind;
    it->reg = reg;
    it->imm = imm;
    it->comp = comp;
    it->name[0] = '\0';
    if (name)
        snprintf(it->name, sizeof(it->name), "%s", name);
}

static int ptx_expr_leaf(ptx_program_t *pg, ptx_expr_t *ex, const char *tok)
{
    if (ptx_is_number(tok)) {
        ex_emit(ex, EX_LEAF_IMM, -1, strtoll(tok, NULL, 0), NULL, 0);
        return 1;
    }
    if (strncmp(tok, "%tid", 4) == 0 || strncmp(tok, "%ctaid", 6) == 0 ||
        strncmp(tok, "%ntid", 5) == 0 || strncmp(tok, "%nctaid", 7) == 0) {
        ex_emit(ex, EX_LEAF_SPECIAL, -1, 0, tok, 0);
        return 1;
    }
    int pidx = ptx_param_find(&pg->sig, tok);
    if (pidx >= 0 && pg->sig.params[pidx].kind != SUDA_PTX_PARAM_BUFFER) {
        ex_emit(ex, EX_LEAF_SCALAR, -1, 0, tok, 0);
        return 1;
    }
    int r = ptx_reg_get(pg, tok, -1);
    ex_emit(ex, EX_LEAF_REG, r, 0, NULL, 0);
    return 1;
}

typedef struct expr_parser { char **t; int n; int pos; } expr_parser_t;

static int ep_parse_expr(ptx_program_t *pg, ptx_expr_t *ex, expr_parser_t *p);

static int ep_parse_factor(ptx_program_t *pg, ptx_expr_t *ex, expr_parser_t *p)
{
    if (p->pos >= p->n)
        return 0;
    const char *t = p->t[p->pos];
    if (strcmp(t, "(") == 0) {
        p->pos++;
        if (!ep_parse_expr(pg, ex, p))
            return 0;
        if (p->pos < p->n && strcmp(p->t[p->pos], ")") == 0)
            p->pos++;
        return 1;
    }
    p->pos++;
    return ptx_expr_leaf(pg, ex, t);
}

static int ep_parse_term(ptx_program_t *pg, ptx_expr_t *ex, expr_parser_t *p)
{
    if (!ep_parse_factor(pg, ex, p))
        return 0;
    while (p->pos < p->n && strcmp(p->t[p->pos], "*") == 0) {
        p->pos++;
        if (!ep_parse_factor(pg, ex, p))
            return 0;
        ex_emit(ex, EX_OP_MUL, -1, 0, NULL, 0);
    }
    return 1;
}

static int ep_parse_expr(ptx_program_t *pg, ptx_expr_t *ex, expr_parser_t *p)
{
    if (!ep_parse_term(pg, ex, p))
        return 0;
    while (p->pos < p->n) {
        const char *t = p->t[p->pos];
        int op;
        if (strcmp(t, "+") == 0) op = EX_OP_ADD;
        else if (strcmp(t, "-") == 0) op = EX_OP_SUB;
        else break;
        p->pos++;
        if (!ep_parse_term(pg, ex, p))
            return 0;
        ex_emit(ex, op, -1, 0, NULL, 0);
    }
    return 1;
}

static void ptx_parse_addr(ptx_program_t *pg, ptx_addr_t *addr,
                           char **toks, int n)
{
    memset(addr, 0, sizeof(*addr));
    addr->base_kind = AB_NONE;
    addr->base_index = -1;
    if (n <= 0)
        return;

    const char *base = toks[0];
    int pidx = ptx_param_find(&pg->sig, base);
    if (pidx >= 0 && pg->sig.params[pidx].kind == SUDA_PTX_PARAM_BUFFER) {
        addr->base_kind = AB_PARAM;
        addr->base_index = ptx_buffer_binding(&pg->sig, base);
    } else {
        int sidx = ptx_shared_find(pg, base);
        if (sidx >= 0) {
            addr->base_kind = AB_SHARED;
            addr->base_index = sidx;
        } else if (!ptx_is_number(base)) {
            addr->base_kind = AB_REG;
            addr->base_index = ptx_reg_get(pg, base, RT_I64);
        }
    }

    int start = 1;
    if (start < n && strcmp(toks[start], "+") == 0)
        start++;
    expr_parser_t p = { toks + start, n - start, 0 };
    if (p.n > 0)
        ep_parse_expr(pg, &addr->expr, &p);
}

static int ptx_cmp_opcode(const char *mn)
{
    if (strstr(mn, ".f32")) {
        if (strstr(mn, ".eq")) return OP_FORD_EQUAL;
        if (strstr(mn, ".ne")) return OP_FORD_NOT_EQUAL;
        if (strstr(mn, ".lt")) return OP_FORD_LESS_THAN;
        if (strstr(mn, ".gt")) return OP_FORD_GREATER_THAN;
        if (strstr(mn, ".le")) return OP_FORD_LESS_THAN_EQUAL;
        if (strstr(mn, ".ge")) return OP_FORD_GREATER_THAN_EQUAL;
        return -1;
    }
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

/* Fill in->vec_reg[]/vec_count from a `{ %r0, %r1, ... }` tuple operand.
 * A scalar instruction (no braces) yields vec_count == 0. */
static void ptx_parse_vec_tuple(ptx_program_t *pg, ptx_instr_t *in,
                                char **tok, int n, int reg_type)
{
    int b0 = -1, b1 = -1;
    for (int k = 0; k < n; k++)
        if (strcmp(tok[k], "{") == 0) { b0 = k; break; }
    if (b0 < 0) { in->vec_count = 0; return; }
    for (int k = b0 + 1; k < n; k++)
        if (strcmp(tok[k], "}") == 0) { b1 = k; break; }
    int vi = 0;
    if (b1 > b0) {
        for (int k = b0 + 1; k < b1 && vi < 4; k++)
            if (tok[k][0] == '%')
                in->vec_reg[vi++] = ptx_reg_get(pg, tok[k], reg_type);
    }
    in->vec_count = (vi >= 2) ? vi : 0;
}

/* Locate the `[ ... ]` address operand. */
static void ptx_find_brackets(char **tok, int n, int *lb, int *rb)
{
    *lb = -1; *rb = -1;
    for (int k = 0; k < n; k++) {
        if (strcmp(tok[k], "[") == 0) *lb = k;
        else if (strcmp(tok[k], "]") == 0) { *rb = k; break; }
    }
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

    int dst_type = ptx_type_from_str(mn);
    if (strstr(mn, "mul.wide"))
        dst_type = RT_I64;
    in->is64 = (dst_type == RT_I64);
    int produced = 0;

    /* Locate a bracketed address operand. */
    int lb = -1, rb = -1;

    if (strcmp(mn, "ret") == 0) {
        in->kind = OPK_RET;
        produced = 1;
    } else if (strcmp(mn, "bar.sync") == 0 || strcmp(mn, "barrier.sync") == 0) {
        in->kind = OPK_BAR;
        produced = 1;
    } else if (strncmp(mn, "ld.global.", 10) == 0) {
        in->kind = OPK_LD_GLOBAL;
        if (strstr(mn, ".u8"))       in->cmp = SW_U8;
        else if (strstr(mn, ".s8"))  in->cmp = SW_S8;
        else if (strstr(mn, ".u16")) in->cmp = SW_U16;
        else if (strstr(mn, ".s16")) in->cmp = SW_S16;
        ptx_parse_vec_tuple(pg, in, tok, n, dst_type);
        if (!in->vec_count && n >= 2)
            in->dst_reg = ptx_reg_get(pg, tok[1], dst_type);
        ptx_find_brackets(tok, n, &lb, &rb);
        if (lb >= 0 && rb > lb)
            ptx_parse_addr(pg, &in->addr, tok + lb + 1, rb - lb - 1);
        produced = 1;
    } else if (strncmp(mn, "st.global.", 10) == 0) {
        in->kind = OPK_ST_GLOBAL;
        ptx_parse_vec_tuple(pg, in, tok, n, dst_type);
        ptx_find_brackets(tok, n, &lb, &rb);
        if (lb >= 0 && rb > lb)
            ptx_parse_addr(pg, &in->addr, tok + lb + 1, rb - lb - 1);
        if (!in->vec_count && rb >= 0 && rb + 1 < n) {
            in->src[0] = ptx_resolve_src(pg, tok[rb + 1]);
            in->src_count = 1;
        }
        produced = 1;
    } else if (strncmp(mn, "ld.shared.", 10) == 0) {
        in->kind = OPK_LD_SHARED;
        if (strstr(mn, ".u8"))       in->cmp = SW_U8;
        else if (strstr(mn, ".s8"))  in->cmp = SW_S8;
        else if (strstr(mn, ".u16")) in->cmp = SW_U16;
        else if (strstr(mn, ".s16")) in->cmp = SW_S16;
        ptx_parse_vec_tuple(pg, in, tok, n, dst_type);
        if (!in->vec_count && n >= 2)
            in->dst_reg = ptx_reg_get(pg, tok[1], dst_type);
        ptx_find_brackets(tok, n, &lb, &rb);
        if (lb >= 0 && rb > lb)
            ptx_parse_addr(pg, &in->addr, tok + lb + 1, rb - lb - 1);
        produced = 1;
    } else if (strncmp(mn, "st.shared.", 10) == 0) {
        in->kind = OPK_ST_SHARED;
        ptx_parse_vec_tuple(pg, in, tok, n, dst_type);
        ptx_find_brackets(tok, n, &lb, &rb);
        if (lb >= 0 && rb > lb)
            ptx_parse_addr(pg, &in->addr, tok + lb + 1, rb - lb - 1);
        if (!in->vec_count && rb >= 0 && rb + 1 < n) {
            in->src[0] = ptx_resolve_src(pg, tok[rb + 1]);
            in->src_count = 1;
        }
        produced = 1;
    } else if (strncmp(mn, "ld.local.", 9) == 0) {
        in->kind = OPK_LD_LOCAL;
        if (strstr(mn, ".u8"))       in->cmp = SW_U8;
        else if (strstr(mn, ".s8"))  in->cmp = SW_S8;
        else if (strstr(mn, ".u16")) in->cmp = SW_U16;
        else if (strstr(mn, ".s16")) in->cmp = SW_S16;
        if (pg->local_bytes == 0) pg->local_bytes = 64;
        if (n >= 2) in->dst_reg = ptx_reg_get(pg, tok[1], dst_type);
        for (int k = 2; k < n; k++) {
            if (strcmp(tok[k], "[") == 0) lb = k;
            else if (strcmp(tok[k], "]") == 0) { rb = k; break; }
        }
        if (lb >= 0 && rb > lb)
            ptx_parse_addr(pg, &in->addr, tok + lb + 1, rb - lb - 1);
        produced = 1;
    } else if (strncmp(mn, "st.local.", 9) == 0) {
        in->kind = OPK_ST_LOCAL;
        if (pg->local_bytes == 0) pg->local_bytes = 64;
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
    } else if ((strncmp(mn, "atom.", 5) == 0 || strncmp(mn, "red.", 4) == 0) &&
               strstr(mn, "add") != NULL) {
        int is_red = (mn[0] == 'r');
        in->kind = OPK_ATOM_ADD;
        in->cmp = (strstr(mn, "shared") != NULL) ? 2 : 1; /* Workgroup | Device */
        if (!is_red && n >= 2) in->dst_reg = ptx_reg_get(pg, tok[1], RT_I32);
        for (int k = is_red ? 1 : 2; k < n; k++) {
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
        if (n >= 2) in->dst_reg = ptx_reg_get(pg, tok[1], dst_type);
        for (int k = 2; k < n; k++) {
            if (strcmp(tok[k], "[") == 0) lb = k;
            else if (strcmp(tok[k], "]") == 0) { rb = k; break; }
        }
        if (lb >= 0 && rb > lb) {
            in->src[0] = ptx_resolve_src(pg, tok[lb + 1]);
            in->src_count = 1;
        }
        produced = 1;
    } else if (strncmp(mn, "cvt.", 4) == 0 &&
               (strstr(mn, "f32.s32") || strstr(mn, "f32.u32") ||
                strstr(mn, "s32.f32") || strstr(mn, "u32.f32"))) {
        int to_float = (strstr(mn, "f32.s32") || strstr(mn, "f32.u32"));
        in->kind = to_float ? OPK_I2F : OPK_F2I;
        in->signed_op = (strstr(mn, "s32") != NULL);
        if (n >= 2) in->dst_reg = ptx_reg_get(pg, tok[1], to_float ? RT_F32 : RT_I32);
        if (n >= 3) { in->src[0] = ptx_resolve_src(pg, tok[2]); in->src_count = 1; }
        produced = 1;
    } else if (strncmp(mn, "mov.", 4) == 0 || strncmp(mn, "cvt.", 4) == 0) {
        in->kind = OPK_MOV;
        if (mn[0] == 'c') in->signed_op = (mn[4] == 's');
        if (n >= 2) {
            /* A `mov.b32`/`mov.b64` is a bit-move: the dest type follows the
             * register name (f→f32, rd→i64), not the .b32/.b64 suffix. */
            int dt = ptx_reg_type_guess(tok[1]);
            if (dt == RT_I32) dt = dst_type;
            in->dst_reg = ptx_reg_get(pg, tok[1], dt);
        }
        if (n >= 3) { in->src[0] = ptx_resolve_src(pg, tok[2]); in->src_count = 1; }
        produced = 1;
    } else if (strncmp(mn, "setp.", 5) == 0) {
        in->kind = OPK_SETP;
        in->cmp = ptx_cmp_opcode(mn);
        if (n >= 2) in->dst_reg = ptx_reg_get(pg, tok[1], RT_PRED);
        if (n >= 4) {
            in->src[0] = ptx_resolve_src(pg, tok[2]);
            in->src[1] = ptx_resolve_src(pg, tok[3]);
            in->src_count = 2;
        }
        produced = 1;
    } else if (strstr(mn, ".pred") != NULL &&
               (strncmp(mn, "or.", 3) == 0 || strncmp(mn, "and.", 4) == 0 ||
                strncmp(mn, "xor.", 4) == 0 || strncmp(mn, "not.", 4) == 0)) {
        in->kind = OPK_PREDOP;
        int isnot = (strncmp(mn, "not.", 4) == 0);
        if (strncmp(mn, "or.", 3) == 0) in->cmp = OP_LOGICAL_OR;
        else if (strncmp(mn, "and.", 4) == 0) in->cmp = OP_LOGICAL_AND;
        else if (strncmp(mn, "xor.", 4) == 0) in->cmp = OP_LOGICAL_NOT_EQUAL;
        else in->cmp = OP_LOGICAL_NOT;
        if (n >= 2) in->dst_reg = ptx_reg_get(pg, tok[1], RT_PRED);
        if (n >= 3) { in->src[0] = ptx_resolve_src(pg, tok[2]); in->src_count = 1; }
        if (!isnot && n >= 4) {
            in->src[1] = ptx_resolve_src(pg, tok[3]);
            in->src_count = 2;
        }
        produced = 1;
    } else if ((strncmp(mn, "and.", 4) == 0 || strncmp(mn, "or.", 3) == 0 ||
                strncmp(mn, "xor.", 4) == 0 || strncmp(mn, "not.", 4) == 0 ||
                strncmp(mn, "shl.", 4) == 0 || strncmp(mn, "shr.", 4) == 0) &&
               strstr(mn, ".pred") == NULL) {
        in->kind = OPK_BITOP;
        int isnot = (strncmp(mn, "not.", 4) == 0);
        in->is64 = (strstr(mn, "b64") != NULL || strstr(mn, "u64") != NULL ||
                    strstr(mn, "s64") != NULL);
        if (strncmp(mn, "and.", 4) == 0) in->cmp = OP_BITWISE_AND;
        else if (strncmp(mn, "or.", 3) == 0) in->cmp = OP_BITWISE_OR;
        else if (strncmp(mn, "xor.", 4) == 0) in->cmp = OP_BITWISE_XOR;
        else if (strncmp(mn, "not.", 4) == 0) in->cmp = OP_NOT;
        else if (strncmp(mn, "shl.", 4) == 0) in->cmp = OP_SHIFT_LEFT_LOGICAL;
        else in->cmp = (strstr(mn, "s32") != NULL)
                           ? OP_SHIFT_RIGHT_ARITHMETIC : OP_SHIFT_RIGHT_LOGICAL;
        if (n >= 2) in->dst_reg = ptx_reg_get(pg, tok[1], in->is64 ? RT_I64 : RT_I32);
        if (n >= 3) { in->src[0] = ptx_resolve_src(pg, tok[2]); in->src_count = 1; }
        if (!isnot && n >= 4) {
            in->src[1] = ptx_resolve_src(pg, tok[3]);
            in->src_count = 2;
        }
        produced = 1;
    } else if (strncmp(mn, "ex2.", 4) == 0 || strncmp(mn, "lg2.", 4) == 0 ||
               strncmp(mn, "rsqrt.", 6) == 0 || strncmp(mn, "sqrt.", 5) == 0 ||
               strncmp(mn, "sin.", 4) == 0 || strncmp(mn, "cos.", 4) == 0 ||
               strncmp(mn, "abs.f32", 7) == 0) {
        in->kind = OPK_UNARY_F;
        if (strncmp(mn, "ex2.", 4) == 0) in->cmp = 29;        /* Exp2 */
        else if (strncmp(mn, "lg2.", 4) == 0) in->cmp = 30;   /* Log2 */
        else if (strncmp(mn, "rsqrt.", 6) == 0) in->cmp = 32; /* InverseSqrt */
        else if (strncmp(mn, "sqrt.", 5) == 0) in->cmp = 31;  /* Sqrt */
        else if (strncmp(mn, "sin.", 4) == 0) in->cmp = 13;   /* Sin */
        else if (strncmp(mn, "cos.", 4) == 0) in->cmp = 14;   /* Cos */
        else in->cmp = 4;                                     /* FAbs */
        if (n >= 2) in->dst_reg = ptx_reg_get(pg, tok[1], RT_F32);
        if (n >= 3) { in->src[0] = ptx_resolve_src(pg, tok[2]); in->src_count = 1; }
        produced = 1;
    } else if (strncmp(mn, "neg.", 4) == 0) {
        in->kind = (strstr(mn, "f32") || strstr(mn, "f64")) ? OPK_FNEG : OPK_INEG;
        if (n >= 2) in->dst_reg = ptx_reg_get(pg, tok[1],
                                              in->kind == OPK_FNEG ? RT_F32 : RT_I32);
        if (n >= 3) { in->src[0] = ptx_resolve_src(pg, tok[2]); in->src_count = 1; }
        produced = 1;
    } else if (strncmp(mn, "max.f32", 7) == 0 || strncmp(mn, "min.f32", 7) == 0) {
        in->kind = OPK_BINARY_F;
        in->cmp = (mn[1] == 'a') ? 40 : 37;  /* FMax / FMin */
        if (n >= 2) in->dst_reg = ptx_reg_get(pg, tok[1], RT_F32);
        if (n >= 3) { in->src[0] = ptx_resolve_src(pg, tok[2]); in->src_count = 1; }
        if (n >= 4) { in->src[1] = ptx_resolve_src(pg, tok[3]); in->src_count = 2; }
        produced = 1;
    } else if (strncmp(mn, "div.", 4) == 0 && strstr(mn, ".f32") != NULL) {
        in->kind = OPK_FDIV;
        if (n >= 2) in->dst_reg = ptx_reg_get(pg, tok[1], RT_F32);
        if (n >= 3) { in->src[0] = ptx_resolve_src(pg, tok[2]); in->src_count = 1; }
        if (n >= 4) { in->src[1] = ptx_resolve_src(pg, tok[3]); in->src_count = 2; }
        produced = 1;
    } else if (strncmp(mn, "rcp.", 4) == 0) {
        in->kind = OPK_RCP;
        if (n >= 2) in->dst_reg = ptx_reg_get(pg, tok[1], RT_F32);
        if (n >= 3) { in->src[0] = ptx_resolve_src(pg, tok[2]); in->src_count = 1; }
        produced = 1;
    } else if (strncmp(mn, "selp.", 5) == 0) {
        in->kind = OPK_SELP;
        if (n >= 2) in->dst_reg = ptx_reg_get(pg, tok[1], dst_type);
        if (n >= 5) {
            in->src[0] = ptx_resolve_src(pg, tok[2]);
            in->src[1] = ptx_resolve_src(pg, tok[3]);
            in->src[2] = ptx_resolve_src(pg, tok[4]);
            in->src_count = 3;
        }
        produced = 1;
    } else if ((strncmp(mn, "add.", 4) == 0 || strncmp(mn, "sub.", 4) == 0 ||
                strncmp(mn, "mul.", 4) == 0) && strstr(mn, "f32") != NULL) {
        in->kind = (mn[0] == 'a') ? OPK_ADD : (mn[0] == 's') ? OPK_SUB : OPK_MUL;
        if (n >= 2) in->dst_reg = ptx_reg_get(pg, tok[1], RT_F32);
        if (n >= 4) {
            in->src[0] = ptx_resolve_src(pg, tok[2]);
            in->src[1] = ptx_resolve_src(pg, tok[3]);
            in->src_count = 2;
        }
        produced = 1;
    } else if ((strncmp(mn, "fma.", 4) == 0 || strncmp(mn, "mad.", 4) == 0) &&
               strstr(mn, "f32") != NULL) {
        in->kind = OPK_FMA;
        if (n >= 2) in->dst_reg = ptx_reg_get(pg, tok[1], RT_F32);
        if (n >= 5) {
            in->src[0] = ptx_resolve_src(pg, tok[2]);
            in->src[1] = ptx_resolve_src(pg, tok[3]);
            in->src[2] = ptx_resolve_src(pg, tok[4]);
            in->src_count = 3;
        }
        produced = 1;
    } else if (strcmp(mn, "add.s32") == 0 || strcmp(mn, "add.u32") == 0 ||
               strcmp(mn, "add.s64") == 0 || strcmp(mn, "add.u64") == 0) {
        in->kind = OPK_IADD;
        if (n >= 2) in->dst_reg = ptx_reg_get(pg, tok[1], dst_type);
        if (n >= 4) {
            in->src[0] = ptx_resolve_src(pg, tok[2]);
            in->src[1] = ptx_resolve_src(pg, tok[3]);
            in->src_count = 2;
        }
        produced = 1;
    } else if (strcmp(mn, "sub.s32") == 0 || strcmp(mn, "sub.u32") == 0 ||
               strcmp(mn, "sub.s64") == 0 || strcmp(mn, "sub.u64") == 0) {
        in->kind = OPK_ISUB;
        if (n >= 2) in->dst_reg = ptx_reg_get(pg, tok[1], dst_type);
        if (n >= 4) {
            in->src[0] = ptx_resolve_src(pg, tok[2]);
            in->src[1] = ptx_resolve_src(pg, tok[3]);
            in->src_count = 2;
        }
        produced = 1;
    } else if (strcmp(mn, "mul.lo.s32") == 0 || strcmp(mn, "mul.lo.u32") == 0) {
        in->kind = OPK_IMUL;
        if (n >= 2) in->dst_reg = ptx_reg_get(pg, tok[1], RT_I32);
        if (n >= 4) {
            in->src[0] = ptx_resolve_src(pg, tok[2]);
            in->src[1] = ptx_resolve_src(pg, tok[3]);
            in->src_count = 2;
        }
        produced = 1;
    } else if (strcmp(mn, "mad.lo.s32") == 0 || strcmp(mn, "mad.lo.u32") == 0) {
        in->kind = OPK_IMAD;
        if (n >= 2) in->dst_reg = ptx_reg_get(pg, tok[1], RT_I32);
        if (n >= 5) {
            in->src[0] = ptx_resolve_src(pg, tok[2]);
            in->src[1] = ptx_resolve_src(pg, tok[3]);
            in->src[2] = ptx_resolve_src(pg, tok[4]);
            in->src_count = 3;
        }
        produced = 1;
    } else if (strcmp(mn, "mul.wide.s32") == 0 || strcmp(mn, "mul.wide.u32") == 0) {
        in->kind = OPK_MUL_WIDE;
        in->elem_is_float = 0;
        in->signed_op = (strstr(mn, ".s32") != NULL);
        if (n >= 2) in->dst_reg = ptx_reg_get(pg, tok[1], RT_I64);
        if (n >= 4) {
            in->src[0] = ptx_resolve_src(pg, tok[2]);
            in->src[1] = ptx_resolve_src(pg, tok[3]);
            in->src_count = 2;
        }
        produced = 1;
    } else if (strncmp(mn, "cvta.to.global", 14) == 0 ||
               strncmp(mn, "cvta.to.shared", 14) == 0 ||
               strncmp(mn, "cvta.to.local", 13) == 0 ||
               strncmp(mn, "cvta.local", 10) == 0 ||
               strncmp(mn, "cvta.global", 11) == 0) {
        in->kind = OPK_CVTA;
        if (n >= 2) in->dst_reg = ptx_reg_get(pg, tok[1], RT_I64);
        if (n >= 3) { in->src[0] = ptx_resolve_src(pg, tok[2]); in->src_count = 1; }
        produced = 1;
    } else if (strcmp(mn, "bra") == 0 || strcmp(mn, "bra.uni") == 0) {
        in->kind = OPK_BRA;
        if (n >= 2)
            snprintf(in->label_name, sizeof(in->label_name), "%s", tok[1]);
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

/* Parse a `.shared` declaration from a token slice.  Handles nvcc's form
 * `.shared .align N .b8 name[bytes];` (byte arrays -> u32 element count) as
 * well as `.shared .f32 name[n];`. */
static void ptx_parse_shared_decl(ptx_program_t *pg, char **tok, int n)
{
    int k = 1;                       /* skip ".shared" */
    if (k < n && strcmp(tok[k], ".align") == 0)
        k += 2;                      /* skip ".align" <n> */
    if (k + 1 >= n)
        return;
    const char *type = tok[k++];
    const char *name = tok[k++];
    unsigned count = 1;
    if (k < n && strcmp(tok[k], "[") == 0 && k + 1 < n)
        count = (unsigned)strtoul(tok[k + 1], NULL, 0);
    if (count == 0)
        count = 1;
    unsigned elems = (strstr(type, "b8") != NULL) ? (count + 3) / 4 : count;
    if (pg->shared_count < MAX_VARS) {
        ptx_shared_t *s = &pg->shared[pg->shared_count++];
        snprintf(s->name, sizeof(s->name), "%s", name);
        s->is_float = (strstr(type, "f32") != NULL);
        s->count = elems ? elems : 1;
    }
}

/* Parse a `.local` declaration: `.local [.align N] .b8 name[K];`.
 * Each depot gets a 4-byte-aligned base offset within the single private
 * depot array; the total size accumulates in pg->local_bytes. */
static void ptx_parse_local_decl(ptx_program_t *pg, char **tok, int n)
{
    int k = 1;                       /* skip ".local" */
    if (k < n && strcmp(tok[k], ".align") == 0)
        k += 2;
    if (k + 1 >= n)
        return;
    const char *type = tok[k++];
    const char *name = tok[k++];
    unsigned count = 1;
    if (k < n && strcmp(tok[k], "[") == 0 && k + 1 < n)
        count = (unsigned)strtoul(tok[k + 1], NULL, 0);
    if (count == 0)
        count = 1;
    unsigned bytes = (strstr(type, "b8") != NULL) ? count : count * 4;
    unsigned base = (pg->local_bytes + 3u) & ~3u;
    pg->local_bytes = base + bytes;
    if (pg->local_sym_count < MAX_VARS) {
        snprintf(pg->local_sym[pg->local_sym_count].name, 32, "%s", name);
        pg->local_sym[pg->local_sym_count].base = base;
        pg->local_sym_count++;
    }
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

    /* Module-level .shared declarations. */
    while (i < lx.count) {
        if (strcmp(lx.tokens[i].text, ".shared") == 0) {
            char *stok[16];
            int sn = 0;
            size_t j = i;
            while (j < lx.count && strcmp(lx.tokens[j].text, ";") != 0 && sn < 16)
                stok[sn++] = lx.tokens[j++].text;
            ptx_parse_shared_decl(pg, stok, sn);
            i = (j < lx.count) ? j + 1 : j;
            continue;
        }
        i++;
    }

    /* Module-prologue .local declarations (per-thread private depot). */
    i = 0;
    while (i < lx.count && strcmp(lx.tokens[i].text, ".entry") != 0) {
        if (strcmp(lx.tokens[i].text, ".local") == 0) {
            char *stok[16];
            int sn = 0;
            size_t j = i;
            while (j < lx.count && strcmp(lx.tokens[j].text, ";") != 0 && sn < 16)
                stok[sn++] = lx.tokens[j++].text;
            ptx_parse_local_decl(pg, stok, sn);
            i = (j < lx.count) ? j + 1 : j;
            continue;
        }
        i++;
    }

    /* Locate the named entry's body (skip other .entry blocks in a
     * multi-kernel module). */
    i = 0;
    while (i < lx.count) {
        if (strcmp(lx.tokens[i].text, ".entry") == 0 && i + 1 < lx.count) {
            const char *nm = lx.tokens[i + 1].text;
            if (!entry || strcmp(entry, nm) == 0)
                break;
        }
        i++;
    }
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
        if (strcmp(t, "}") == 0 && stmt_n == 0)
            break;

        if (strcmp(t, ";") == 0 || (strcmp(t, "{") == 0 && stmt_n == 0)) {
            if (stmt_n > 0) {
                int tlen = (int)strlen(stmt[0]);
                if (stmt_n == 1 && tlen > 1 && stmt[0][tlen - 1] == ':') {
                    if (pg->inst_count < MAX_INSTRS) {
                        ptx_instr_t *li = &pg->insts[pg->inst_count];
                        memset(li, 0, sizeof(*li));
                        li->kind = OPK_LABEL;
                        li->dst_reg = -1;
                        li->label = -1;
                        snprintf(li->label_name, sizeof(li->label_name),
                                 "%.*s", tlen - 1, stmt[0]);
                        pg->inst_count++;
                    }
                } else if (ptx_is_type_token(stmt[0])) {
                    if (stmt_n >= 2)
                        ptx_reg_get(pg, stmt[1], ptx_type_from_str(stmt[0]));
                } else if (strcmp(stmt[0], ".reg") == 0) {
                    if (stmt_n >= 3)
                        ptx_reg_get(pg, stmt[2], ptx_type_from_str(stmt[1]));
                } else if (strcmp(stmt[0], ".shared") == 0) {
                    ptx_parse_shared_decl(pg, stmt, stmt_n);
                } else if (strcmp(stmt[0], ".local") == 0) {
                    ptx_parse_local_decl(pg, stmt, stmt_n);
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

        if (stmt_n == 0) {
            int tl = (int)strlen(t);
            if (tl > 1 && t[tl - 1] == ':') {
                if (pg->inst_count < MAX_INSTRS) {
                    ptx_instr_t *li = &pg->insts[pg->inst_count];
                    memset(li, 0, sizeof(*li));
                    li->kind = OPK_LABEL;
                    li->dst_reg = -1;
                    li->label = -1;
                    snprintf(li->label_name, sizeof(li->label_name),
                             "%.*s", tl - 1, t);
                    pg->inst_count++;
                }
                i++;
                continue;
            }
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

    /* Resolve bra targets to label instruction indices. */
    for (int a = 0; a < pg->inst_count; a++) {
        if (pg->insts[a].kind != OPK_BRA)
            continue;
        pg->insts[a].label = -1;
        for (int b = 0; b < pg->inst_count; b++) {
            if (pg->insts[b].kind == OPK_LABEL &&
                strcmp(pg->insts[b].label_name,
                       pg->insts[a].label_name) == 0) {
                pg->insts[a].label = b;
                break;
            }
        }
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

    uint32_t id_void, id_bool, id_uint, id_u64, id_float, id_uvec3, id_void_fn;
    uint32_t id_ptr_uniform_float, id_ptr_uniform_uint, id_ptr_wg_float, id_ptr_wg_uint;
    uint32_t id_ptr_input_uvec3;
    uint32_t id_glsl;                  /* GLSL.std.450 ExtInst set id */
    uint32_t id_var_tid, id_var_ctaid, id_var_nctaid;
    uint32_t id_workgroupsize;
    unsigned bx, by, bz;
    int      need64;

    uint32_t id_buf_rarr[SUDA_PTX_MAX_PARAMS];
    uint32_t id_buf_struct[SUDA_PTX_MAX_PARAMS];
    uint32_t id_buf_ptr[SUDA_PTX_MAX_PARAMS];
    uint32_t id_buf_var[SUDA_PTX_MAX_PARAMS];

    uint32_t id_args_rarr, id_args_struct, id_args_ptr, id_args_var;

    uint32_t id_sh_arr[MAX_VARS];
    uint32_t id_sh_ptr[MAX_VARS];
    uint32_t id_sh_var[MAX_VARS];

    /* Per-thread private depot (.local): Function-storage uint array. */
    uint32_t id_ptr_fn_uint;   /* OpTypePointer Function %uint */
    uint32_t id_local_arr;     /* OpTypeArray %uint %local_words */
    uint32_t id_local_ptr;     /* OpTypePointer Function %local_arr */
    uint32_t id_local_var;     /* OpVariable (Function) */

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
    UADD(1);
    UADD(2);
    UADD(w->bx);
    UADD(w->by);
    UADD(w->bz);
    int need_barrier = 0;
    int need_subword = 0;
    int need_vec = 0;
    int need_local = 0;
    for (int i = 0; i < pg->inst_count; i++) {
        ptx_instr_t *in = &pg->insts[i];
        if (in->kind == OPK_BAR) need_barrier = 1;
        if ((in->kind == OPK_LD_GLOBAL || in->kind == OPK_LD_SHARED ||
             in->kind == OPK_LD_LOCAL || in->kind == OPK_ST_LOCAL) &&
            in->cmp != SW_NONE)
            need_subword = 1;
        if (in->vec_count) need_vec = 1;
        if (in->kind == OPK_LD_LOCAL || in->kind == OPK_ST_LOCAL)
            need_local = 1;
        if (in->kind == OPK_LD_GLOBAL || in->kind == OPK_ST_GLOBAL ||
            in->kind == OPK_LD_SHARED || in->kind == OPK_ST_SHARED ||
            in->kind == OPK_LD_LOCAL || in->kind == OPK_ST_LOCAL ||
            in->kind == OPK_ATOM_ADD) {
            for (int e = 0; e < in->addr.expr.n; e++)
                if (in->addr.expr.items[e].kind == EX_LEAF_IMM)
                    UADD(in->addr.expr.items[e].imm);
        }
        for (int s = 0; s < in->src_count; s++) {
            if (in->src[s].kind == SK_IMM) UADD(in->src[s].imm);
            if (in->src[s].kind == SK_SCALAR) {
                int slot = ptx_scalar_slot(&pg->sig, in->src[s].name);
                if (slot >= 0) UADD(slot);
            }
        }
    }
    if (need_barrier) { UADD(2); UADD(BARRIER_SEMANTICS); }
    if (need_subword) { UADD(3); UADD(0xFF); UADD(0xFFFF); UADD(16); UADD(24); }
    if (need_vec) { UADD(4); UADD(8); UADD(12); }
    if (need_local || pg->local_bytes > 0) {
        UADD(4); UADD(32); UADD((pg->local_bytes + 3u) / 4u);
    }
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
            if (in->src[s].kind == SK_IMM)
                FADD(in->src[s].is_float_imm ? in->src[s].fimm
                                             : (float)in->src[s].imm);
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

static uint32_t sw_load_scalar_u32(sw_t *w, int slot)
{
    uint32_t c0 = sw_const_uint(w, 0);
    uint32_t cs = sw_const_uint(w, (uint32_t)slot);
    uint32_t ptr = sw_id(w);
    uint32_t o[5] = { w->id_ptr_uniform_uint, ptr, w->id_args_var, c0, cs };
    sw_emit(w, OP_ACCESS_CHAIN, 5, o);
    uint32_t raw = sw_id(w);
    sw_emit3(w, OP_LOAD, w->id_uint, raw, ptr);
    return raw;
}

/* Value of an integer register as a 32-bit id (I64 regs are truncated). */
static uint32_t sw_reg_value_u32(sw_t *w, int ridx)
{
    if (ridx < 0 || ridx >= w->pg->reg_count)
        return sw_const_uint(w, 0);
    ptx_reg_t *r = &w->pg->regs[ridx];
    if (r->type == RT_I64 && r->id) {
        uint32_t c = sw_id(w);
        sw_emit3(w, OP_UCONVERT, w->id_uint, c, r->id);
        return c;
    }
    return r->id ? r->id : sw_const_uint(w, 0);
}

/* Evaluate a byte-offset expression (RPN) to a uint32 id. */
static uint32_t sw_src_uint(sw_t *w, const ptx_src_t *s);

static uint32_t sw_eval_expr(sw_t *w, const ptx_expr_t *ex)
{
    uint32_t st[PTX_EXPR_MAX];
    int sp = 0;
    for (int i = 0; i < ex->n; i++) {
        const ptx_expr_item_t *it = &ex->items[i];
        switch (it->kind) {
        case EX_LEAF_IMM:
            if (sp < PTX_EXPR_MAX) st[sp++] = sw_const_uint(w, (uint32_t)it->imm);
            break;
        case EX_LEAF_REG:
            if (sp < PTX_EXPR_MAX) st[sp++] = sw_reg_value_u32(w, it->reg);
            break;
        case EX_LEAF_SCALAR: {
            int slot = ptx_scalar_slot(&w->pg->sig, it->name);
            uint32_t v = (slot >= 0) ? sw_load_scalar_u32(w, slot)
                                     : sw_const_uint(w, 0);
            if (sp < PTX_EXPR_MAX) st[sp++] = v;
            break;
        }
        case EX_LEAF_SPECIAL: {
            ptx_src_t s = ptx_resolve_src(w->pg, it->name);
            if (sp < PTX_EXPR_MAX) st[sp++] = sw_src_uint(w, &s);
            break;
        }
        case EX_OP_ADD:
        case EX_OP_SUB:
        case EX_OP_MUL: {
            if (sp < 2) break;
            uint32_t b = st[--sp], a = st[--sp];
            uint32_t r = sw_id(w);
            uint16_t op = (it->kind == EX_OP_ADD) ? OP_IADD
                         : (it->kind == EX_OP_SUB) ? OP_ISUB : OP_IMUL;
            sw_emit4(w, op, w->id_uint, r, a, b);
            st[sp++] = r;
            break;
        }
        default:
            break;
        }
    }
    return sp > 0 ? st[0] : sw_const_uint(w, 0);
}

/* Compute the byte offset of an address (as an id), plus its binding/base. */
static uint32_t sw_addr_byteoff(sw_t *w, const ptx_addr_t *addr,
                                int *binding_out, int *shared_out)
{
    uint32_t byteoff = 0;
    *binding_out = -1;
    *shared_out = -1;

    switch (addr->base_kind) {
    case AB_PARAM:
        *binding_out = addr->base_index;
        break;
    case AB_SHARED:
        *shared_out = addr->base_index;
        break;
    case AB_REG: {
        int ridx = addr->base_index;
        if (ridx >= 0 && ridx < w->pg->reg_count) {
            ptx_reg_t *r = &w->pg->regs[ridx];
            if (r->prov_binding == -1)
                *shared_out = r->prov_shared;
            else if (r->prov_binding >= 0)
                *binding_out = r->prov_binding;
            byteoff = r->prov_off;
        }
        break;
    }
    default:
        break;
    }

    uint32_t ex = 0;
    if (addr->expr.n > 0)
        ex = sw_eval_expr(w, &addr->expr);
    if (byteoff && ex) {
        uint32_t s = sw_id(w);
        sw_emit4(w, OP_IADD, w->id_uint, s, byteoff, ex);
        byteoff = s;
    } else if (ex) {
        byteoff = ex;
    }

    return byteoff ? byteoff : sw_const_uint(w, 0);
}

/* Word index (byte offset >> 2) for a 32-bit-element SSBO/workgroup array. */
static uint32_t sw_addr_index(sw_t *w, const ptx_addr_t *addr,
                              int *binding_out, int *shared_out)
{
    uint32_t byteoff = sw_addr_byteoff(w, addr, binding_out, shared_out);
    if (byteoff == sw_const_uint(w, 0))
        return sw_const_uint(w, 0);
    uint32_t c2 = sw_const_uint(w, 2);
    uint32_t idx = sw_id(w);
    sw_emit4(w, OP_SHIFT_RIGHT_LOGICAL, w->id_uint, idx, byteoff, c2);
    return idx;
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
        return (slot >= 0) ? sw_load_scalar_u32(w, slot) : sw_const_uint(w, 0);
    }
    case SK_TID:
    case SK_CTAID:
    case SK_NCTAID: {
        uint32_t var = (s->kind == SK_TID) ? w->id_var_tid
                     : (s->kind == SK_CTAID) ? w->id_var_ctaid
                     : w->id_var_nctaid;
        uint32_t v = sw_id(w);
        sw_emit3(w, OP_LOAD, w->id_uvec3, v, var);
        uint32_t comp = sw_id(w);
        sw_emit4(w, OP_COMPOSITE_EXTRACT, w->id_uint, comp, v, (uint32_t)s->comp);
        return comp;
    }
    case SK_NTID: {
        /* WorkgroupSize is a built-in constant composite (no load needed). */
        uint32_t comp = sw_id(w);
        sw_emit4(w, OP_COMPOSITE_EXTRACT, w->id_uint, comp, w->id_workgroupsize,
                 (uint32_t)s->comp);
        return comp;
    }
    default:
        return sw_const_uint(w, 0);
    }
}

static uint32_t sw_src_float(sw_t *w, const ptx_src_t *s)
{
    if (s->kind == SK_IMM)
        return sw_const_float(w, s->is_float_imm ? s->fimm : (float)s->imm);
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
        uint32_t raw = sw_load_scalar_u32(w, slot);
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

/* Operand as a 64-bit unsigned id (zero/sign-extends 32-bit values). */
static uint32_t sw_src_u64(sw_t *w, const ptx_src_t *s)
{
    if (s->kind == SK_REG) {
        int ri = ptx_reg_find(w->pg, s->name);
        if (ri >= 0 && w->pg->regs[ri].type == RT_I64 && w->pg->regs[ri].id)
            return w->pg->regs[ri].id;
    }
    uint32_t u = sw_src_uint(w, s);
    uint32_t r = sw_id(w);
    sw_emit3(w, OP_UCONVERT, w->id_u64, r, u);
    return r;
}

/* Operand as a boolean id (predicate registers). */
static uint32_t sw_src_bool(sw_t *w, const ptx_src_t *s)
{
    if (s->kind == SK_REG) {
        int ri = ptx_reg_find(w->pg, s->name);
        if (ri >= 0 && w->pg->regs[ri].id)
            return w->pg->regs[ri].id;
    }
    uint32_t f = sw_id(w);
    sw_emit2(w, OP_CONSTANT_FALSE, w->id_bool, f);
    return f;
}

/* Extract a u8/s8/u16/s16 from a loaded 32-bit word given its byte offset. */
static uint32_t sw_subword_from_word(sw_t *w, uint32_t word, uint32_t byteoff,
                                     int kind)
{
    uint32_t c3 = sw_const_uint(w, 3);
    uint32_t bmod = sw_id(w);
    sw_emit4(w, OP_BITWISE_AND, w->id_uint, bmod, byteoff, c3);
    uint32_t shift = sw_id(w);
    sw_emit4(w, OP_SHIFT_LEFT_LOGICAL, w->id_uint, shift, bmod, c3);
    uint32_t shifted = sw_id(w);
    sw_emit4(w, OP_SHIFT_RIGHT_LOGICAL, w->id_uint, shifted, word, shift);
    if (kind == SW_U8 || kind == SW_U16) {
        uint32_t res = sw_id(w);
        sw_emit4(w, OP_BITWISE_AND, w->id_uint, res, shifted,
                 sw_const_uint(w, kind == SW_U8 ? 0xFFu : 0xFFFFu));
        return res;
    }
    uint32_t bits = sw_const_uint(w, kind == SW_S8 ? 24u : 16u);
    uint32_t l = sw_id(w);
    sw_emit4(w, OP_SHIFT_LEFT_LOGICAL, w->id_uint, l, shifted, bits);
    uint32_t res = sw_id(w);
    sw_emit4(w, OP_SHIFT_RIGHT_ARITHMETIC, w->id_uint, res, l, bits);
    return res;
}

/* Scalar element load from a global (is_shared=0, base=binding) or shared
 * (is_shared=1, base=shared index) uint array at the given byte offset. */
static void sw_load_elem(sw_t *w, int is_shared, int base,
                         uint32_t byteoff, int elem_is_float, int dst_reg)
{
    uint32_t c2 = sw_const_uint(w, 2);
    uint32_t widx = sw_id(w);
    sw_emit4(w, OP_SHIFT_RIGHT_LOGICAL, w->id_uint, widx, byteoff, c2);
    uint32_t ptr = sw_id(w);
    if (is_shared) {
        uint32_t o[4] = { w->id_ptr_wg_uint, ptr, w->id_sh_var[base], widx };
        sw_emit(w, OP_ACCESS_CHAIN, 4, o);
    } else {
        uint32_t c0 = sw_const_uint(w, 0);
        uint32_t o[5] = { w->id_ptr_uniform_uint, ptr, w->id_buf_var[base], c0, widx };
        sw_emit(w, OP_ACCESS_CHAIN, 5, o);
    }
    uint32_t uv = sw_id(w);
    sw_emit3(w, OP_LOAD, w->id_uint, uv, ptr);
    if (elem_is_float) {
        uint32_t f = sw_id(w);
        sw_emit3(w, OP_BITCAST, w->id_float, f, uv);
        sw_set_dst(w, dst_reg, f);
    } else {
        sw_set_dst(w, dst_reg, uv);
    }
}

/* Store one element into a global/shared uint array at a byte offset. */
static void sw_store_elem(sw_t *w, int is_shared, int base,
                          uint32_t byteoff, uint32_t val)
{
    uint32_t c2 = sw_const_uint(w, 2);
    uint32_t widx = sw_id(w);
    sw_emit4(w, OP_SHIFT_RIGHT_LOGICAL, w->id_uint, widx, byteoff, c2);
    uint32_t ptr = sw_id(w);
    if (is_shared) {
        uint32_t o[4] = { w->id_ptr_wg_uint, ptr, w->id_sh_var[base], widx };
        sw_emit(w, OP_ACCESS_CHAIN, 4, o);
    } else {
        uint32_t c0 = sw_const_uint(w, 0);
        uint32_t o[5] = { w->id_ptr_uniform_uint, ptr, w->id_buf_var[base], c0, widx };
        sw_emit(w, OP_ACCESS_CHAIN, 5, o);
    }
    sw_emit2(w, OP_STORE, ptr, val);
}

/* A tuple register's stored bits as a uint id (float regs are bitcast). */
static uint32_t sw_reg_bits_u32(sw_t *w, int ridx)
{
    if (ridx < 0 || ridx >= w->pg->reg_count)
        return sw_const_uint(w, 0);
    ptx_reg_t *r = &w->pg->regs[ridx];
    if (r->type == RT_F32) {
        uint32_t f = r->id ? r->id : sw_const_float(w, 0.0f);
        uint32_t u = sw_id(w);
        sw_emit3(w, OP_BITCAST, w->id_uint, u, f);
        return u;
    }
    return r->id ? r->id : sw_const_uint(w, 0);
}

/* Byte offset for a vector element i (base + i*4). */
static uint32_t sw_vec_elem_off(sw_t *w, uint32_t base, int i)
{
    if (i == 0)
        return base;
    uint32_t off = sw_id(w);
    sw_emit4(w, OP_IADD, w->id_uint, off, base, sw_const_uint(w, (uint32_t)(i * 4)));
    return off;
}

/* Pointer to a 32-bit word of the private depot at byte offset. */
static uint32_t sw_local_word_ptr(sw_t *w, uint32_t byteoff)
{
    uint32_t c2 = sw_const_uint(w, 2);
    uint32_t widx = sw_id(w);
    sw_emit4(w, OP_SHIFT_RIGHT_LOGICAL, w->id_uint, widx, byteoff, c2);
    uint32_t ptr = sw_id(w);
    uint32_t o[4] = { w->id_ptr_fn_uint, ptr, w->id_local_var, widx };
    sw_emit(w, OP_ACCESS_CHAIN, 4, o);
    return ptr;
}

/* ld.local.* : load from the private depot (u8/s8/u16/s16/u32/s32/f32/b32/u64). */
static void sw_local_load(sw_t *w, ptx_instr_t *in)
{
    int b = -1, sh = -1;
    uint32_t byteoff = sw_addr_byteoff(w, &in->addr, &b, &sh);
    if (in->is64) {
        uint32_t p0 = sw_local_word_ptr(w, byteoff);
        uint32_t lo = sw_id(w);
        sw_emit3(w, OP_LOAD, w->id_uint, lo, p0);
        uint32_t off1 = sw_vec_elem_off(w, byteoff, 1);
        uint32_t p1 = sw_local_word_ptr(w, off1);
        uint32_t hi = sw_id(w);
        sw_emit3(w, OP_LOAD, w->id_uint, hi, p1);
        uint32_t lo64 = sw_id(w), hi64 = sw_id(w);
        sw_emit3(w, OP_UCONVERT, w->id_u64, lo64, lo);
        sw_emit3(w, OP_UCONVERT, w->id_u64, hi64, hi);
        uint32_t sh32 = sw_const_uint(w, 32);
        uint32_t hs = sw_id(w);
        sw_emit4(w, OP_SHIFT_LEFT_LOGICAL, w->id_u64, hs, hi64, sh32);
        uint32_t res = sw_id(w);
        sw_emit4(w, OP_BITWISE_OR, w->id_u64, res, lo64, hs);
        sw_set_dst(w, in->dst_reg, res);
        return;
    }
    uint32_t ptr = sw_local_word_ptr(w, byteoff);
    uint32_t uv = sw_id(w);
    sw_emit3(w, OP_LOAD, w->id_uint, uv, ptr);
    if (in->cmp != SW_NONE) {
        sw_set_dst(w, in->dst_reg, sw_subword_from_word(w, uv, byteoff, in->cmp));
    } else if (in->elem_is_float) {
        uint32_t f = sw_id(w);
        sw_emit3(w, OP_BITCAST, w->id_float, f, uv);
        sw_set_dst(w, in->dst_reg, f);
    } else {
        sw_set_dst(w, in->dst_reg, uv);
    }
}

/* st.local.* : store into the private depot (RMW for sub-word widths). */
static void sw_local_store(sw_t *w, ptx_instr_t *in)
{
    int b = -1, sh = -1;
    uint32_t byteoff = sw_addr_byteoff(w, &in->addr, &b, &sh);
    if (in->is64) {
        uint32_t v64 = sw_src_u64(w, &in->src[0]);
        uint32_t p0 = sw_local_word_ptr(w, byteoff);
        uint32_t lo = sw_id(w);
        sw_emit3(w, OP_UCONVERT, w->id_uint, lo, v64);
        sw_emit2(w, OP_STORE, p0, lo);
        uint32_t off1 = sw_vec_elem_off(w, byteoff, 1);
        uint32_t p1 = sw_local_word_ptr(w, off1);
        uint32_t sh32 = sw_const_uint(w, 32);
        uint32_t hs = sw_id(w);
        sw_emit4(w, OP_SHIFT_RIGHT_LOGICAL, w->id_u64, hs, v64, sh32);
        uint32_t hi = sw_id(w);
        sw_emit3(w, OP_UCONVERT, w->id_uint, hi, hs);
        sw_emit2(w, OP_STORE, p1, hi);
        return;
    }
    uint32_t ptr = sw_local_word_ptr(w, byteoff);
    uint32_t val;
    if (in->elem_is_float) {
        uint32_t f = sw_src_float(w, &in->src[0]);
        val = sw_id(w);
        sw_emit3(w, OP_BITCAST, w->id_uint, val, f);
    } else {
        val = sw_src_uint(w, &in->src[0]);
    }
    if (in->cmp != SW_NONE) {
        /* Read-modify-write of a sub-word field within the 32-bit word. */
        uint32_t mask = sw_const_uint(w, in->cmp == SW_U8 || in->cmp == SW_S8
                                             ? 0xFFu : 0xFFFFu);
        uint32_t c3 = sw_const_uint(w, 3);
        uint32_t bmod = sw_id(w);
        sw_emit4(w, OP_BITWISE_AND, w->id_uint, bmod, byteoff, c3);
        uint32_t shl = sw_id(w);
        sw_emit4(w, OP_SHIFT_LEFT_LOGICAL, w->id_uint, shl, bmod, c3);
        uint32_t wmask = sw_id(w);
        sw_emit4(w, OP_SHIFT_LEFT_LOGICAL, w->id_uint, wmask, mask, shl);
        uint32_t inv = sw_id(w);
        sw_emit3(w, OP_NOT, w->id_uint, inv, wmask);
        uint32_t cur = sw_id(w);
        sw_emit3(w, OP_LOAD, w->id_uint, cur, ptr);
        uint32_t clr = sw_id(w);
        sw_emit4(w, OP_BITWISE_AND, w->id_uint, clr, cur, inv);
        uint32_t vm = sw_id(w);
        sw_emit4(w, OP_BITWISE_AND, w->id_uint, vm, val, mask);
        uint32_t vs = sw_id(w);
        sw_emit4(w, OP_SHIFT_LEFT_LOGICAL, w->id_uint, vs, vm, shl);
        uint32_t nw = sw_id(w);
        sw_emit4(w, OP_BITWISE_OR, w->id_uint, nw, clr, vs);
        sw_emit2(w, OP_STORE, ptr, nw);
    } else {
        sw_emit2(w, OP_STORE, ptr, val);
    }
}

static void sw_emit_instr(sw_t *w, ptx_instr_t *in)
{
    switch (in->kind) {
    case OPK_LD_GLOBAL: {
        int b = -1, sh = -1;
        if (in->vec_count) {
            uint32_t base = sw_addr_byteoff(w, &in->addr, &b, &sh);
            if (b < 0) b = 0;
            for (int i = 0; i < in->vec_count; i++)
                sw_load_elem(w, 0, b, sw_vec_elem_off(w, base, i),
                             in->elem_is_float, in->vec_reg[i]);
            break;
        }
        if (in->cmp != SW_NONE) {
            uint32_t byteoff = sw_addr_byteoff(w, &in->addr, &b, &sh);
            if (b < 0) b = 0;
            uint32_t c0 = sw_const_uint(w, 0);
            uint32_t c2 = sw_const_uint(w, 2);
            uint32_t widx = sw_id(w);
            sw_emit4(w, OP_SHIFT_RIGHT_LOGICAL, w->id_uint, widx, byteoff, c2);
            uint32_t ptr = sw_id(w);
            uint32_t o[5] = { w->id_ptr_uniform_uint, ptr, w->id_buf_var[b], c0, widx };
            sw_emit(w, OP_ACCESS_CHAIN, 5, o);
            uint32_t word = sw_id(w);
            sw_emit3(w, OP_LOAD, w->id_uint, word, ptr);
            sw_set_dst(w, in->dst_reg,
                       sw_subword_from_word(w, word, byteoff, in->cmp));
            break;
        }
        uint32_t idx = sw_addr_index(w, &in->addr, &b, &sh);
        if (b < 0) b = 0;
        uint32_t c0 = sw_const_uint(w, 0);
        uint32_t ptr = sw_id(w);
        uint32_t o[5] = { w->id_ptr_uniform_uint, ptr, w->id_buf_var[b], c0, idx };
        sw_emit(w, OP_ACCESS_CHAIN, 5, o);
        uint32_t uv = sw_id(w);
        sw_emit3(w, OP_LOAD, w->id_uint, uv, ptr);
        if (in->elem_is_float) {
            uint32_t f = sw_id(w);
            sw_emit3(w, OP_BITCAST, w->id_float, f, uv);
            sw_set_dst(w, in->dst_reg, f);
        } else {
            sw_set_dst(w, in->dst_reg, uv);
        }
        break;
    }
    case OPK_ST_GLOBAL: {
        int b = -1, sh = -1;
        if (in->vec_count) {
            uint32_t base = sw_addr_byteoff(w, &in->addr, &b, &sh);
            if (b < 0) b = 0;
            for (int i = 0; i < in->vec_count; i++)
                sw_store_elem(w, 0, b, sw_vec_elem_off(w, base, i),
                              sw_reg_bits_u32(w, in->vec_reg[i]));
            break;
        }
        uint32_t idx = sw_addr_index(w, &in->addr, &b, &sh);
        if (b < 0) b = 0;
        uint32_t c0 = sw_const_uint(w, 0);
        uint32_t ptr = sw_id(w);
        uint32_t o[5] = { w->id_ptr_uniform_uint, ptr, w->id_buf_var[b], c0, idx };
        sw_emit(w, OP_ACCESS_CHAIN, 5, o);
        uint32_t val;
        if (in->elem_is_float) {
            uint32_t f = sw_src_float(w, &in->src[0]);
            val = sw_id(w);
            sw_emit3(w, OP_BITCAST, w->id_uint, val, f);
        } else {
            val = sw_src_uint(w, &in->src[0]);
        }
        sw_emit2(w, OP_STORE, ptr, val);
        break;
    }
    case OPK_LD_SHARED: {
        int b = -1, sh = -1;
        if (in->vec_count) {
            uint32_t base = sw_addr_byteoff(w, &in->addr, &b, &sh);
            if (sh < 0) {
                for (int i = 0; i < in->vec_count; i++)
                    sw_set_dst(w, in->vec_reg[i],
                               in->elem_is_float ? sw_const_float(w, 0.0f)
                                                 : sw_const_uint(w, 0));
                break;
            }
            for (int i = 0; i < in->vec_count; i++)
                sw_load_elem(w, 1, sh, sw_vec_elem_off(w, base, i),
                             in->elem_is_float, in->vec_reg[i]);
            break;
        }
        if (in->cmp != SW_NONE) {
            uint32_t byteoff = sw_addr_byteoff(w, &in->addr, &b, &sh);
            if (sh < 0) {
                sw_set_dst(w, in->dst_reg, sw_const_uint(w, 0));
                break;
            }
            uint32_t c2 = sw_const_uint(w, 2);
            uint32_t widx = sw_id(w);
            sw_emit4(w, OP_SHIFT_RIGHT_LOGICAL, w->id_uint, widx, byteoff, c2);
            uint32_t ptr = sw_id(w);
            uint32_t o[4] = { w->id_ptr_wg_uint, ptr, w->id_sh_var[sh], widx };
            sw_emit(w, OP_ACCESS_CHAIN, 4, o);
            uint32_t word = sw_id(w);
            sw_emit3(w, OP_LOAD, w->id_uint, word, ptr);
            sw_set_dst(w, in->dst_reg,
                       sw_subword_from_word(w, word, byteoff, in->cmp));
            break;
        }
        uint32_t idx = sw_addr_index(w, &in->addr, &b, &sh);
        if (sh < 0) {
            sw_set_dst(w, in->dst_reg,
                       in->elem_is_float ? sw_const_float(w, 0.0f)
                                         : sw_const_uint(w, 0));
            break;
        }
        uint32_t ptr = sw_id(w);
        uint32_t o[4] = { w->id_ptr_wg_uint, ptr, w->id_sh_var[sh], idx };
        sw_emit(w, OP_ACCESS_CHAIN, 4, o);
        uint32_t uv = sw_id(w);
        sw_emit3(w, OP_LOAD, w->id_uint, uv, ptr);
        if (in->elem_is_float) {
            uint32_t f = sw_id(w);
            sw_emit3(w, OP_BITCAST, w->id_float, f, uv);
            sw_set_dst(w, in->dst_reg, f);
        } else {
            sw_set_dst(w, in->dst_reg, uv);
        }
        break;
    }
    case OPK_ST_SHARED: {
        int b = -1, sh = -1;
        if (in->vec_count) {
            uint32_t base = sw_addr_byteoff(w, &in->addr, &b, &sh);
            if (sh < 0) break;
            for (int i = 0; i < in->vec_count; i++)
                sw_store_elem(w, 1, sh, sw_vec_elem_off(w, base, i),
                              sw_reg_bits_u32(w, in->vec_reg[i]));
            break;
        }
        uint32_t idx = sw_addr_index(w, &in->addr, &b, &sh);
        if (sh < 0) break;
        uint32_t ptr = sw_id(w);
        uint32_t o[4] = { w->id_ptr_wg_uint, ptr, w->id_sh_var[sh], idx };
        sw_emit(w, OP_ACCESS_CHAIN, 4, o);
        uint32_t val;
        if (in->elem_is_float) {
            uint32_t f = sw_src_float(w, &in->src[0]);
            val = sw_id(w);
            sw_emit3(w, OP_BITCAST, w->id_uint, val, f);
        } else {
            val = sw_src_uint(w, &in->src[0]);
        }
        sw_emit2(w, OP_STORE, ptr, val);
        break;
    }
    case OPK_LD_LOCAL:
        sw_local_load(w, in);
        break;
    case OPK_ST_LOCAL:
        sw_local_store(w, in);
        break;
    case OPK_LD_PARAM: {
        int slot = -1;
        if (in->src_count > 0 && in->src[0].kind == SK_SCALAR)
            slot = ptx_scalar_slot(&w->pg->sig, in->src[0].name);
        if (slot < 0) {
            /* A buffer pointer parameter: carry its binding as provenance so a
             * later cvta.to.global / add.s64 / ld.global resolves the right
             * descriptor (nvcc loads params into %rd before cvta). */
            int b = (in->src_count > 0 && in->src[0].kind == SK_REG)
                        ? ptx_buffer_binding(&w->pg->sig, in->src[0].name)
                        : -1;
            if (b >= 0 && in->dst_reg >= 0) {
                ptx_reg_t *d = &w->pg->regs[in->dst_reg];
                d->prov_binding = b;
                d->prov_shared = -1;
                d->prov_off = 0;
            } else {
                sw_set_dst(w, in->dst_reg,
                           in->elem_is_float ? sw_const_float(w, 0.0f)
                                             : sw_const_uint(w, 0));
            }
            break;
        }
        uint32_t raw = sw_load_scalar_u32(w, slot);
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
        int is_float = (in->dst_reg >= 0 &&
                        w->pg->regs[in->dst_reg].type == RT_F32);
        /* `mov.u64 %SPL, __local_depotN` establishes the per-thread local
         * depot base: tag the register with local provenance at that depot's
         * byte base; add.s64 chains then accumulate the offset. */
        if (in->dst_reg >= 0 && in->src_count > 0 &&
            in->src[0].kind == SK_REG &&
            strncmp(in->src[0].name, "__local_depot", 13) == 0) {
            ptx_reg_t *d = &w->pg->regs[in->dst_reg];
            d->prov_binding = -3;
            d->prov_shared = -1;
            d->prov_off = sw_const_uint(w, ptx_local_base(w->pg, in->src[0].name));
            d->id = 0;
            break;
        }
        /* A 64-bit pointer register copied from another pointer must inherit
         * its buffer provenance (nvcc does `mov.u64 %rd, %rd_cvta`). */
        if (!is_float && in->dst_reg >= 0 &&
            w->pg->regs[in->dst_reg].type == RT_I64 &&
            in->src_count > 0 && in->src[0].kind == SK_REG) {
            int ri = ptx_reg_find(w->pg, in->src[0].name);
            if (ri >= 0 && w->pg->regs[ri].prov_binding != -2) {
                ptx_reg_t *d = &w->pg->regs[in->dst_reg];
                d->prov_binding = w->pg->regs[ri].prov_binding;
                d->prov_shared = w->pg->regs[ri].prov_shared;
                d->prov_off = w->pg->regs[ri].prov_off;
                d->id = w->pg->regs[ri].id;
                break;
            }
        }
        /* nvcc copies a .shared symbol's base into a u32 reg via
         * `mov.u32 %r, <shared_name>`; carry the shared provenance. */
        if (!is_float && in->dst_reg >= 0 &&
            in->src_count > 0 && in->src[0].kind == SK_REG) {
            int sh = ptx_shared_find(w->pg, in->src[0].name);
            if (sh >= 0) {
                ptx_reg_t *d = &w->pg->regs[in->dst_reg];
                d->prov_binding = -1;
                d->prov_shared = sh;
                d->prov_off = sw_const_uint(w, 0);
                d->id = sw_const_uint(w, 0);
                break;
            }
        }
        uint32_t v = is_float ? sw_src_float(w, &in->src[0])
                              : sw_src_uint(w, &in->src[0]);
        /* nvcc uses mov.b32 between float and int regs as a bitcast; emit an
         * explicit OpBitcast so the SPIR-V stays type-correct. */
        if (in->dst_reg >= 0 && in->src_count > 0 && in->src[0].kind == SK_REG) {
            int si = ptx_reg_find(w->pg, in->src[0].name);
            if (si >= 0) {
                int sf = (w->pg->regs[si].type == RT_F32);
                int df = (w->pg->regs[in->dst_reg].type == RT_F32);
                if (sf != df) {
                    uint32_t bc = sw_id(w);
                    uint32_t o[3] = { df ? w->id_float : w->id_uint, bc, v };
                    sw_emit(w, 124 /* OpBitcast */, 3, o);
                    sw_set_dst(w, in->dst_reg, bc);
                    break;
                }
                /* cvt between 32- and 64-bit integer regs (e.g. cvt.s64.s32)
                 * must widen/narrow explicitly, not copy a 32-bit id. */
                if (!sf && !df) {
                    int s64 = (w->pg->regs[si].type == RT_I64);
                    int d64 = (w->pg->regs[in->dst_reg].type == RT_I64);
                    if (s64 != d64) {
                        uint32_t a = w->pg->regs[si].id;
                        uint32_t r = sw_id(w);
                        uint32_t o[3] = { d64 ? w->id_u64 : w->id_uint, r, a };
                        sw_emit(w, in->signed_op ? 114 /*OpSConvert*/
                                                 : 113 /*OpUConvert*/, 3, o);
                        sw_set_dst(w, in->dst_reg, r);
                        break;
                    }
                }
            }
        }
        sw_set_dst(w, in->dst_reg, v);
        break;
    }
    case OPK_SETP: {
        uint32_t a, b;
        if (in->elem_is_float) {
            a = sw_src_float(w, &in->src[0]);
            b = sw_src_float(w, &in->src[1]);
        } else {
            a = sw_src_uint(w, &in->src[0]);
            b = sw_src_uint(w, &in->src[1]);
        }
        uint32_t res = sw_id(w);
        uint16_t op = (in->cmp < 0) ? OP_IEQUAL : (uint16_t)in->cmp;
        sw_emit4(w, op, w->id_bool, res, a, b);
        sw_set_dst(w, in->dst_reg, res);
        break;
    }
    case OPK_BITOP: {
        uint32_t rt = in->is64 ? w->id_u64 : w->id_uint;
        uint32_t a = in->is64 ? sw_src_u64(w, &in->src[0])
                              : sw_src_uint(w, &in->src[0]);
        uint32_t r = sw_id(w);
        if (in->cmp == OP_NOT) {
            sw_emit3(w, OP_NOT, rt, r, a);
        } else {
            uint32_t b = in->is64 ? sw_src_u64(w, &in->src[1])
                                  : sw_src_uint(w, &in->src[1]);
            sw_emit4(w, (uint16_t)in->cmp, rt, r, a, b);
        }
        sw_set_dst(w, in->dst_reg, r);
        break;
    }
    case OPK_PREDOP: {
        uint32_t a = sw_src_bool(w, &in->src[0]);
        uint32_t r = sw_id(w);
        if (in->cmp == OP_LOGICAL_NOT) {
            sw_emit3(w, OP_LOGICAL_NOT, w->id_bool, r, a);
        } else {
            uint32_t b = sw_src_bool(w, &in->src[1]);
            sw_emit4(w, (uint16_t)in->cmp, w->id_bool, r, a, b);
        }
        sw_set_dst(w, in->dst_reg, r);
        break;
    }
    case OPK_UNARY_F: {
        uint32_t a = sw_src_float(w, &in->src[0]);
        uint32_t res = sw_id(w);
        uint32_t o[5] = { w->id_float, res, w->id_glsl, (uint32_t)in->cmp, a };
        sw_emit(w, OP_EXT_INST, 5, o);
        sw_set_dst(w, in->dst_reg, res);
        break;
    }
    case OPK_BINARY_F: {
        uint32_t a = sw_src_float(w, &in->src[0]);
        uint32_t b = sw_src_float(w, &in->src[1]);
        uint32_t res = sw_id(w);
        uint32_t o[6] = { w->id_float, res, w->id_glsl, (uint32_t)in->cmp, a, b };
        sw_emit(w, OP_EXT_INST, 6, o);
        sw_set_dst(w, in->dst_reg, res);
        break;
    }
    case OPK_FDIV: {
        uint32_t a = sw_src_float(w, &in->src[0]);
        uint32_t b = sw_src_float(w, &in->src[1]);
        uint32_t res = sw_id(w);
        sw_emit4(w, OP_FDIV, w->id_float, res, a, b);
        sw_set_dst(w, in->dst_reg, res);
        break;
    }
    case OPK_RCP: {
        uint32_t a = sw_src_float(w, &in->src[0]);
        uint32_t one = sw_const_float(w, 1.0f);
        uint32_t res = sw_id(w);
        sw_emit4(w, OP_FDIV, w->id_float, res, one, a);
        sw_set_dst(w, in->dst_reg, res);
        break;
    }
    case OPK_SELP: {
        uint32_t rt = in->elem_is_float ? w->id_float : w->id_uint;
        uint32_t a = in->elem_is_float ? sw_src_float(w, &in->src[0])
                                       : sw_src_uint(w, &in->src[0]);
        uint32_t b = in->elem_is_float ? sw_src_float(w, &in->src[1])
                                       : sw_src_uint(w, &in->src[1]);
        uint32_t p = sw_src_bool(w, &in->src[2]);
        uint32_t res = sw_id(w);
        uint32_t o[5] = { rt, res, p, a, b };
        sw_emit(w, 169 /* OpSelect */, 5, o);
        sw_set_dst(w, in->dst_reg, res);
        break;
    }
    case OPK_I2F: {
        uint32_t a = sw_src_uint(w, &in->src[0]);
        uint32_t res = sw_id(w);
        sw_emit3(w, in->signed_op ? OP_CONVERT_STO_F : OP_CONVERT_UTO_F,
                 w->id_float, res, a);
        sw_set_dst(w, in->dst_reg, res);
        break;
    }
    case OPK_F2I: {
        uint32_t a = sw_src_float(w, &in->src[0]);
        uint32_t res = sw_id(w);
        sw_emit3(w, in->signed_op ? OP_CONVERT_FTO_S : OP_CONVERT_FTO_U,
                 w->id_uint, res, a);
        sw_set_dst(w, in->dst_reg, res);
        break;
    }
    case OPK_FNEG: {
        uint32_t a = sw_src_float(w, &in->src[0]);
        uint32_t res = sw_id(w);
        sw_emit3(w, OP_FNEGATE, w->id_float, res, a);
        sw_set_dst(w, in->dst_reg, res);
        break;
    }
    case OPK_INEG: {
        uint32_t a = sw_src_uint(w, &in->src[0]);
        uint32_t res = sw_id(w);
        sw_emit3(w, OP_SNEGATE, w->id_uint, res, a);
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
        uint32_t res = sw_id(w);
        /* Emit a single fused Fma (GLSL.std.450 #50) rather than a split
         * mul+add: it is more accurate and resists driver reassociation that
         * would otherwise break nvcc's float32-rounding expf bit-trick. */
        uint32_t o[7] = { w->id_float, res, w->id_glsl, 50 /*Fma*/, a, b, c };
        sw_emit(w, OP_EXT_INST, 7, o);
        sw_set_dst(w, in->dst_reg, res);
        break;
    }
    case OPK_IADD:
    case OPK_ISUB: {
        int is_sub = (in->kind == OPK_ISUB);
        if (in->is64) {
            int r0 = (in->src[0].kind == SK_REG)
                         ? ptx_reg_find(w->pg, in->src[0].name) : -1;
            int r1 = (in->src[1].kind == SK_REG)
                         ? ptx_reg_find(w->pg, in->src[1].name) : -1;
            int pb = -2, psh = -1;
            uint32_t poff = 0;
            int valr = -1;
            if (r0 >= 0 && w->pg->regs[r0].prov_binding != -2) {
                pb = w->pg->regs[r0].prov_binding;
                psh = w->pg->regs[r0].prov_shared;
                poff = w->pg->regs[r0].prov_off;
                valr = r1;
            } else if (r1 >= 0 && w->pg->regs[r1].prov_binding != -2) {
                pb = w->pg->regs[r1].prov_binding;
                psh = w->pg->regs[r1].prov_shared;
                poff = w->pg->regs[r1].prov_off;
                valr = r0;
            }
            if (pb != -2 && in->dst_reg >= 0) {
                uint32_t voff = (valr >= 0)
                                    ? sw_reg_value_u32(w, valr)
                                    : sw_src_uint(w, &in->src[in->src_count - 1]);
                uint32_t base_off = poff ? poff : sw_const_uint(w, 0);
                uint32_t noff = base_off;
                if (voff) {
                    uint32_t s = sw_id(w);
                    sw_emit4(w, is_sub ? OP_ISUB : OP_IADD, w->id_uint,
                             s, base_off, voff);
                    noff = s;
                }
                w->pg->regs[in->dst_reg].prov_binding = pb;
                w->pg->regs[in->dst_reg].prov_shared = psh;
                w->pg->regs[in->dst_reg].prov_off = noff;
                break;
            }
            uint32_t a = sw_src_u64(w, &in->src[0]);
            uint32_t b = sw_src_u64(w, &in->src[1]);
            uint32_t r = sw_id(w);
            sw_emit4(w, is_sub ? OP_ISUB : OP_IADD, w->id_u64, r, a, b);
            sw_set_dst(w, in->dst_reg, r);
            break;
        }
        /* 32-bit provenance propagation (nvcc: add.s32 %r2, %r7, %r6). */
        {
            int r0 = (in->src[0].kind == SK_REG)
                         ? ptx_reg_find(w->pg, in->src[0].name) : -1;
            int r1 = (in->src[1].kind == SK_REG)
                         ? ptx_reg_find(w->pg, in->src[1].name) : -1;
            int pb = -2, psh = -1, valr = -1;
            uint32_t poff = 0;
            if (r0 >= 0 && w->pg->regs[r0].prov_binding != -2) {
                pb = w->pg->regs[r0].prov_binding;
                psh = w->pg->regs[r0].prov_shared;
                poff = w->pg->regs[r0].prov_off;
                valr = r1;
            } else if (r1 >= 0 && w->pg->regs[r1].prov_binding != -2) {
                pb = w->pg->regs[r1].prov_binding;
                psh = w->pg->regs[r1].prov_shared;
                poff = w->pg->regs[r1].prov_off;
                valr = r0;
            }
            if (pb != -2 && in->dst_reg >= 0) {
                uint32_t voff = (valr >= 0)
                                    ? sw_reg_value_u32(w, valr)
                                    : sw_src_uint(w, &in->src[in->src_count - 1]);
                uint32_t noff = poff ? poff : sw_const_uint(w, 0);
                if (voff) {
                    uint32_t s = sw_id(w);
                    sw_emit4(w, is_sub ? OP_ISUB : OP_IADD, w->id_uint,
                             s, noff, voff);
                    noff = s;
                }
                w->pg->regs[in->dst_reg].prov_binding = pb;
                w->pg->regs[in->dst_reg].prov_shared = psh;
                w->pg->regs[in->dst_reg].prov_off = noff;
                break;
            }
        }
        uint32_t a = sw_src_uint(w, &in->src[0]);
        uint32_t b = sw_src_uint(w, &in->src[1]);
        uint32_t r = sw_id(w);
        sw_emit4(w, is_sub ? OP_ISUB : OP_IADD, w->id_uint, r, a, b);
        sw_set_dst(w, in->dst_reg, r);
        break;
    }
    case OPK_IMUL: {
        uint32_t a = sw_src_uint(w, &in->src[0]);
        uint32_t b = sw_src_uint(w, &in->src[1]);
        uint32_t r = sw_id(w);
        sw_emit4(w, OP_IMUL, w->id_uint, r, a, b);
        sw_set_dst(w, in->dst_reg, r);
        break;
    }
    case OPK_IMAD: {
        uint32_t a = sw_src_uint(w, &in->src[0]);
        uint32_t b = sw_src_uint(w, &in->src[1]);
        uint32_t c = sw_src_uint(w, &in->src[2]);
        uint32_t t = sw_id(w);
        sw_emit4(w, OP_IMUL, w->id_uint, t, a, b);
        uint32_t r = sw_id(w);
        sw_emit4(w, OP_IADD, w->id_uint, r, t, c);
        sw_set_dst(w, in->dst_reg, r);
        break;
    }
    case OPK_MUL_WIDE: {
        uint32_t a32 = sw_src_uint(w, &in->src[0]);
        uint32_t b32 = sw_src_uint(w, &in->src[1]);
        uint16_t conv = in->signed_op ? OP_SCONVERT : OP_UCONVERT;
        uint32_t a64 = sw_id(w), b64 = sw_id(w);
        sw_emit3(w, conv, w->id_u64, a64, a32);
        sw_emit3(w, conv, w->id_u64, b64, b32);
        uint32_t r = sw_id(w);
        sw_emit4(w, OP_IMUL, w->id_u64, r, a64, b64);
        sw_set_dst(w, in->dst_reg, r);
        break;
    }
    case OPK_CVTA: {
        if (in->dst_reg >= 0) {
            ptx_reg_t *d = &w->pg->regs[in->dst_reg];
            d->prov_binding = -2;
            d->prov_shared = -1;
            d->prov_off = 0;
            if (in->src_count > 0 && in->src[0].kind == SK_REG) {
                int ri0 = ptx_reg_find(w->pg, in->src[0].name);
                if (ri0 >= 0 && w->pg->regs[ri0].prov_binding == -3) {
                    /* cvta.local is an identity for our private depot. */
                    d->prov_binding = -3;
                    d->prov_shared = -1;
                    d->prov_off = w->pg->regs[ri0].prov_off;
                    d->id = 0;
                    break;
                }
                int b = ptx_buffer_binding(&w->pg->sig, in->src[0].name);
                int sh = -1;
                uint32_t off = 0;
                int ri = ptx_reg_find(w->pg, in->src[0].name);
                if (b < 0 && ri >= 0 && w->pg->regs[ri].prov_binding >= 0) {
                    b = w->pg->regs[ri].prov_binding;
                    off = w->pg->regs[ri].prov_off;
                }
                if (b >= 0) {
                    d->prov_binding = b;
                    d->prov_off = off;
                } else {
                    if (ri >= 0 && w->pg->regs[ri].prov_binding == -1) {
                        sh = w->pg->regs[ri].prov_shared;
                        d->prov_off = w->pg->regs[ri].prov_off;
                    } else {
                        sh = ptx_shared_find(w->pg, in->src[0].name);
                    }
                    if (sh >= 0) {
                        d->prov_binding = -1;
                        d->prov_shared = sh;
                    }
                }
            }
        }
        break;
    }
    case OPK_ATOM_ADD: {
        int b = -1, sh = -1;
        uint32_t idx = sw_addr_index(w, &in->addr, &b, &sh);
        uint32_t ptr = sw_id(w);
        if (in->cmp == 2) {
            if (sh < 0) { sw_set_dst(w, in->dst_reg, sw_const_uint(w, 0)); break; }
            uint32_t o[4] = { w->id_ptr_wg_uint, ptr, w->id_sh_var[sh], idx };
            sw_emit(w, OP_ACCESS_CHAIN, 4, o);
        } else {
            if (b < 0) b = 0;
            uint32_t c0 = sw_const_uint(w, 0);
            uint32_t o[5] = { w->id_ptr_uniform_uint, ptr, w->id_buf_var[b], c0, idx };
            sw_emit(w, OP_ACCESS_CHAIN, 5, o);
        }
        uint32_t scope = sw_const_uint(w, (uint32_t)in->cmp);
        uint32_t sem = sw_const_uint(w, 0);
        uint32_t val = sw_src_uint(w, &in->src[0]);
        uint32_t res = sw_id(w);
        uint32_t o[6] = { w->id_uint, res, ptr, scope, sem, val };
        sw_emit(w, OP_ATOMIC_IADD, 6, o);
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

static uint32_t sw_reg_type_id(sw_t *w, int type);

/* Emit a selection block containing one-or-more instructions with the same
 * predicate guard, then continue in a fresh merge block.  Registers written
 * inside the guarded region get an OpPhi at the merge so the value is defined
 * on both the taken and the not-taken path (predicated value ops must not
 * execute unconditionally; predicated stores stay guarded). */
static void sw_emit_guarded(sw_t *w, int pred, int invert,
                            int start, int end)
{
    ptx_program_t *pg = w->pg;
    uint32_t merge = sw_id(w);
    uint32_t exec = sw_id(w);
    uint32_t cond = pg->regs[pred].id;
    uint32_t pre_block = w->cur_block;

    int cand[MAX_REGS], ncand = 0;
    for (int i = start; i < end; i++) {
        int r = pg->insts[i].dst_reg;
        if (r < 0) continue;
        int dup = 0;
        for (int k = 0; k < ncand; k++) if (cand[k] == r) { dup = 1; break; }
        if (!dup && ncand < MAX_REGS) cand[ncand++] = r;
    }
    uint32_t pre[MAX_REGS];
    for (int k = 0; k < ncand; k++) pre[k] = pg->regs[cand[k]].id;

    sw_emit2(w, OP_SELECTION_MERGE, merge, 0);
    if (invert)
        sw_emit3(w, OP_BRANCH_CONDITIONAL, cond, merge, exec);
    else
        sw_emit3(w, OP_BRANCH_CONDITIONAL, cond, exec, merge);

    sw_emit(w, OP_LABEL, 1, &exec);
    w->cur_block = exec;
    int only_ret = (end - start == 1 && pg->insts[start].kind == OPK_RET);
    if (only_ret) {
        sw_emit(w, OP_RETURN, 0, NULL);
        w->terminated = 1;
    } else {
        for (int i = start; i < end; i++)
            sw_emit_instr(w, &pg->insts[i]);
        sw_emit(w, OP_BRANCH, 1, &merge);
    }
    uint32_t execv[MAX_REGS];
    for (int k = 0; k < ncand; k++) execv[k] = pg->regs[cand[k]].id;

    sw_emit(w, OP_LABEL, 1, &merge);
    w->cur_block = merge;
    if (only_ret) {
        for (int k = 0; k < ncand; k++) pg->regs[cand[k]].id = pre[k];
        return;
    }
    for (int k = 0; k < ncand; k++) {
        int r = cand[k];
        uint32_t pv = pre[k];
        if (!pv) {
            if (pg->regs[r].type == RT_F32) pv = sw_const_float(w, 0.0f);
            else if (pg->regs[r].type == RT_I32) pv = sw_const_uint(w, 0);
            else continue;   /* I64/PRED undefined-before-guard: skip (rare) */
        }
        uint32_t ev = execv[k] ? execv[k] : pv;
        uint32_t phi = sw_id(w);
        uint32_t o[6] = { sw_reg_type_id(w, pg->regs[r].type), phi,
                          pv, pre_block, ev, exec };
        sw_emit(w, OP_PHI, 6, o);
        pg->regs[r].id = phi;
    }
}

static uint32_t sw_reg_type_id(sw_t *w, int type)
{
    switch (type) {
    case RT_F32:  return w->id_float;
    case RT_PRED: return w->id_bool;
    case RT_I64:  return w->id_u64;
    default:      return w->id_uint;
    }
}

static void sw_emit_seq(sw_t *w, int from, int to);
static int  sw_emit_loop(sw_t *w, int hdr, int back, int to);

/* Structured selection.  `has_else` selects between if-else
 * (`@p bra L_else; <then> bra L_end; L_else: <else> L_end:`) and if-then
 * (`@p bra L_end; <then> L_end:`).  Emits OpSelectionMerge +
 * OpBranchConditional and OpPhi for every register written in an arm so
 * values merged across the branch remain dominance-correct. */
static void sw_emit_selection(sw_t *w, int cond_reg, int invert,
                              int t0, int t1, int e0, int e1, int has_else)
{
    ptx_program_t *pg = w->pg;
    int cand[MAX_REGS], ncand = 0;
    for (int i = t0; i < t1; i++) {
        int r = pg->insts[i].dst_reg;
        if (r < 0) continue;
        int dup = 0;
        for (int k = 0; k < ncand; k++) if (cand[k] == r) { dup = 1; break; }
        if (!dup) cand[ncand++] = r;
    }
    if (has_else)
        for (int i = e0; i < e1; i++) {
            int r = pg->insts[i].dst_reg;
            if (r < 0) continue;
            int dup = 0;
            for (int k = 0; k < ncand; k++) if (cand[k] == r) { dup = 1; break; }
            if (!dup) cand[ncand++] = r;
        }
    uint32_t pre[MAX_REGS], tval[MAX_REGS], eval[MAX_REGS];
    for (int k = 0; k < ncand; k++) pre[k] = pg->regs[cand[k]].id;

    uint32_t pre_block = w->cur_block;
    uint32_t p = pg->regs[cond_reg].id;
    uint32_t then_b = sw_id(w), else_b = sw_id(w), merge = sw_id(w);
    sw_emit2(w, OP_SELECTION_MERGE, merge, 0);
    if (!has_else) {
        if (invert) sw_emit3(w, OP_BRANCH_CONDITIONAL, p, then_b, merge);
        else        sw_emit3(w, OP_BRANCH_CONDITIONAL, p, merge, then_b);
    } else {
        if (invert) sw_emit3(w, OP_BRANCH_CONDITIONAL, p, then_b, else_b);
        else        sw_emit3(w, OP_BRANCH_CONDITIONAL, p, else_b, then_b);
    }

    sw_emit(w, OP_LABEL, 1, &then_b);
    w->cur_block = then_b;
    sw_emit_seq(w, t0, t1);
    for (int k = 0; k < ncand; k++) tval[k] = pg->regs[cand[k]].id;
    int term_then = w->terminated;
    uint32_t then_end = w->cur_block;
    if (!term_then) sw_emit(w, OP_BRANCH, 1, &merge);

    int term_else = 0;
    uint32_t else_end = pre_block;
    if (has_else) {
        /* Then-arm values must not leak into the else arm. */
        for (int k = 0; k < ncand; k++) pg->regs[cand[k]].id = pre[k];
        w->terminated = 0;
        sw_emit(w, OP_LABEL, 1, &else_b);
        w->cur_block = else_b;
        sw_emit_seq(w, e0, e1);
        for (int k = 0; k < ncand; k++) eval[k] = pg->regs[cand[k]].id;
        term_else = w->terminated;
        else_end = w->cur_block;
        if (!term_else) sw_emit(w, OP_BRANCH, 1, &merge);
    }

    sw_emit(w, OP_LABEL, 1, &merge);
    w->cur_block = merge;
    w->terminated = (term_then && term_else);
    if (term_then || (has_else && term_else)) {
        for (int k = 0; k < ncand; k++) pg->regs[cand[k]].id = pre[k];
        return;
    }

    for (int k = 0; k < ncand; k++) {
        int r = cand[k];
        uint32_t tv = tval[k] ? tval[k] : pre[k];
        uint32_t ev = has_else ? (eval[k] ? eval[k] : pre[k]) : pre[k];
        uint32_t ep = has_else ? else_end : pre_block;
        if (!tv || !ev)
            continue;
        uint32_t phi = sw_id(w);
        uint32_t o[6] = { sw_reg_type_id(w, pg->regs[r].type), phi,
                          tv, then_end, ev, ep };
        sw_emit(w, OP_PHI, 6, o);
        pg->regs[r].id = phi;
    }
}

static int sw_find_back_edge(ptx_program_t *pg, int hdr, int to)
{
    for (int i = hdr + 1; i < to; i++)
        if (pg->insts[i].kind == OPK_BRA && pg->insts[i].label == hdr)
            return i;
    return -1;
}

/* Emit a natural loop: header `hdr`, back edge at `back`.  Handles both
 * top-test (`@!p bra exit` before the body) and bottom-test (`@p bra hdr`
 * back edge) shapes.  Loop-carried registers get an OpPhi at the header;
 * 64-bit pointer registers additionally carry their provenance byte-offset
 * through a parallel uint OpPhi so nvcc's `add.s64 %rd, %rd, 4` stepping is
 * preserved across iterations. */
typedef struct {
    int      r, has_id, has_off;
    uint32_t id_phi, off_phi;
    int      id_v, id_p, off_v, off_p;
} sw_carry_t;

static int sw_emit_loop(sw_t *w, int hdr, int back, int to)
{
    (void)to;
    ptx_program_t *pg = w->pg;
    int exit_bra = -1, exit_label = -1;
    for (int i = hdr + 1; i < back; i++) {
        ptx_instr_t *in = &pg->insts[i];
        if (in->kind == OPK_BRA && in->pred_reg >= 0 && in->label > back) {
            exit_bra = i;
            exit_label = in->label;
            break;
        }
    }
    ptx_instr_t *back_in = &pg->insts[back];
    int back_cond = (exit_bra < 0 && back_in->kind == OPK_BRA &&
                     back_in->pred_reg >= 0);
    int hdr_end = (exit_bra >= 0) ? exit_bra : (back_cond ? hdr : back);

    int written[MAX_REGS] = {0}, readset[MAX_REGS] = {0};
    for (int i = hdr_end + 1; i < back; i++)
        if (pg->insts[i].dst_reg >= 0)
            written[pg->insts[i].dst_reg] = 1;
    for (int i = hdr + 1; i < back; i++) {
        ptx_instr_t *in = &pg->insts[i];
        for (int s = 0; s < in->src_count; s++)
            if (in->src[s].kind == SK_REG) {
                int ri = ptx_reg_find(pg, in->src[s].name);
                if (ri >= 0) readset[ri] = 1;
            }
        if (in->addr.base_kind == AB_REG)
            readset[in->addr.base_index] = 1;
        for (int e = 0; e < in->addr.expr.n; e++)
            if (in->addr.expr.items[e].kind == EX_LEAF_REG)
                readset[in->addr.expr.items[e].reg] = 1;
    }

    uint32_t pre = w->cur_block;
    uint32_t h_b = sw_id(w), b_b = sw_id(w), x_b = sw_id(w), c_b = sw_id(w);

    sw_emit(w, OP_BRANCH, 1, &h_b);
    sw_emit(w, OP_LABEL, 1, &h_b);
    w->cur_block = h_b;

    sw_carry_t car[MAX_REGS];
    int ncar = 0;

    for (int r = 0; r < pg->reg_count; r++) {
        int has_id = (pg->regs[r].id != 0);
        int has_off = (pg->regs[r].prov_binding != -2);
        if (!written[r] || !readset[r] || (!has_id && !has_off))
            continue;
        sw_carry_t c;
        memset(&c, 0, sizeof(c));
        c.r = r;
        if (has_id) {
            uint32_t phi = sw_id(w);
            uint32_t o[6] = { sw_reg_type_id(w, pg->regs[r].type), phi,
                              pg->regs[r].id, pre, 0, 0 };
            sw_emit(w, OP_PHI, 6, o);
            c.has_id = 1; c.id_phi = phi;
            c.id_v = (int)w->bin.count - 2; c.id_p = (int)w->bin.count - 1;
            pg->regs[r].id = phi;
        }
        if (has_off) {
            uint32_t init = pg->regs[r].prov_off ? pg->regs[r].prov_off
                                                 : sw_const_uint(w, 0);
            uint32_t phi = sw_id(w);
            uint32_t o[6] = { w->id_uint, phi, init, pre, 0, 0 };
            sw_emit(w, OP_PHI, 6, o);
            c.has_off = 1; c.off_phi = phi;
            c.off_v = (int)w->bin.count - 2; c.off_p = (int)w->bin.count - 1;
            pg->regs[r].prov_off = phi;
        }
        car[ncar++] = c;
    }

    for (int i = hdr + 1; i < hdr_end; i++) {
        if (pg->insts[i].kind == OPK_LABEL)
            continue;
        sw_emit_instr(w, &pg->insts[i]);
    }

    sw_emit3(w, OP_LOOP_MERGE, x_b, c_b, 0);
    if (exit_bra >= 0) {
        ptx_instr_t *eb = &pg->insts[exit_bra];
        uint32_t cond = (eb->pred_reg >= 0) ? pg->regs[eb->pred_reg].id : 0;
        if (eb->pred_invert)
            sw_emit3(w, OP_BRANCH_CONDITIONAL, cond, b_b, x_b);
        else
            sw_emit3(w, OP_BRANCH_CONDITIONAL, cond, x_b, b_b);
    } else {
        sw_emit(w, OP_BRANCH, 1, &b_b);
    }

    sw_emit(w, OP_LABEL, 1, &b_b);
    w->cur_block = b_b;

    sw_emit_seq(w, hdr_end + 1, back);
    if (!w->terminated)
        sw_emit(w, OP_BRANCH, 1, &c_b);

    sw_emit(w, OP_LABEL, 1, &c_b);
    w->cur_block = c_b;
    if (back_cond) {
        uint32_t cond = pg->regs[back_in->pred_reg].id;
        if (back_in->pred_invert)
            sw_emit3(w, OP_BRANCH_CONDITIONAL, cond, x_b, h_b);
        else
            sw_emit3(w, OP_BRANCH_CONDITIONAL, cond, h_b, x_b);
    } else {
        sw_emit(w, OP_BRANCH, 1, &h_b);
    }

    sw_emit(w, OP_LABEL, 1, &x_b);
    w->cur_block = x_b;

    for (int k = 0; k < ncar; k++) {
        int r = car[k].r;
        if (car[k].has_id) {
            uint32_t body = pg->regs[r].id;
            w->bin.words[car[k].id_v] = body;
            w->bin.words[car[k].id_p] = c_b;
            /* Bottom-tested loops exit after the body, so the body's final
             * value is the post-loop value; top-tested loops exit at the
             * header, where the phi holds the value. */
            pg->regs[r].id = back_cond ? body : car[k].id_phi;
        }
        if (car[k].has_off) {
            uint32_t body = pg->regs[r].prov_off;
            w->bin.words[car[k].off_v] = body;
            w->bin.words[car[k].off_p] = c_b;
            pg->regs[r].prov_off = back_cond ? body : car[k].off_phi;
        }
    }

    return (exit_label >= 0) ? exit_label + 1 : back + 1;
}

static void sw_emit_seq(sw_t *w, int from, int to)
{
    ptx_program_t *pg = w->pg;
    int i = from;
    while (i < to) {
        ptx_instr_t *in = &pg->insts[i];

        if (in->kind == OPK_LABEL) {
            int back = sw_find_back_edge(pg, i, to);
            if (back >= 0) {
                i = sw_emit_loop(w, i, back, to);
                continue;
            }
            i++;
            continue;
        }

        if (in->pred_reg >= 0 && in->kind != OPK_BRA) {
            int j = i + 1;
            while (j < to && pg->insts[j].pred_reg == in->pred_reg &&
                   pg->insts[j].pred_invert == in->pred_invert &&
                   pg->insts[j].kind != OPK_BRA)
                j++;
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

        if (in->kind == OPK_BRA) {
            if (in->pred_reg >= 0 && in->label > i &&
                sw_find_back_edge(pg, in->label, to) < 0) {
                int L1 = in->label;
                /* If the then-arm ends with `bra L2` past L1, this is an
                 * if-else; otherwise it is a plain if-then early-exit. */
                int j = -1, L2 = -1;
                for (int k = i + 1; k < L1; k++) {
                    if (pg->insts[k].kind == OPK_BRA &&
                        pg->insts[k].pred_reg < 0 &&
                        pg->insts[k].label > L1) {
                        j = k; L2 = pg->insts[k].label; break;
                    }
                }
                if (j >= 0) {
                    int e1 = L2;
                    if (e1 - 1 > L1 && pg->insts[e1 - 1].kind == OPK_BRA &&
                        pg->insts[e1 - 1].pred_reg < 0 &&
                        pg->insts[e1 - 1].label == L2)
                        e1--;
                    sw_emit_selection(w, in->pred_reg, in->pred_invert,
                                      i + 1, j, L1 + 1, e1, 1);
                    i = L2 + 1;
                    continue;
                }
                /* nvcc early-exit: `@p bra L` skips a region. */
                sw_emit_selection(w, in->pred_reg, in->pred_invert,
                                  i + 1, L1, 0, 0, 0);
                i = L1 + 1;
                continue;
            }
            i++;
            continue;
        }

        sw_emit_instr(w, in);
        i++;
    }
}

static void sw_emit_body(sw_t *w)
{
    sw_emit_seq(w, 0, w->pg->inst_count);
}

/* =========================================================================
 * Compile
 * ========================================================================= */

/* True if the program needs 64-bit integer support (Int64 capability). */
static int ptx_needs_i64(ptx_program_t *pg)
{
    for (int i = 0; i < pg->inst_count; i++) {
        ptx_instr_t *in = &pg->insts[i];
        if (in->kind == OPK_MUL_WIDE)
            return 1;
        if ((in->kind == OPK_IADD || in->kind == OPK_ISUB) && in->is64)
            return 1;
    }
    return 0;
}

static suda_result_t sw_compile(ptx_program_t *pg, unsigned bx, unsigned by,
                                unsigned bz, suda_spirv_binary_t *out)
{
    sw_t w;
    memset(&w, 0, sizeof(w));
    w.pg = pg;
    w.bx = bx; w.by = by; w.bz = bz;
    w.need64 = ptx_needs_i64(pg) || (pg->local_bytes > 0);
    suda_spirv_binary_init(&w.bin);

    /* ---- Plan module ids ---- */
    w.id_void = sw_id(&w);
    w.id_bool = sw_id(&w);
    w.id_uint = sw_id(&w);
    w.id_u64 = sw_id(&w);
    w.id_float = sw_id(&w);
    w.id_uvec3 = sw_id(&w);
    w.id_void_fn = sw_id(&w);
    w.id_ptr_uniform_float = sw_id(&w);
    w.id_ptr_uniform_uint = sw_id(&w);
    w.id_ptr_wg_float = sw_id(&w);
    w.id_ptr_wg_uint = sw_id(&w);
    w.id_ptr_input_uvec3 = sw_id(&w);
    w.id_var_tid = sw_id(&w);
    w.id_var_ctaid = sw_id(&w);
    w.id_var_nctaid = sw_id(&w);
    w.id_workgroupsize = sw_id(&w);
    w.id_glsl = sw_id(&w);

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
    if (pg->local_bytes > 0) {
        w.id_ptr_fn_uint = sw_id(&w);
        w.id_local_arr = sw_id(&w);
        w.id_local_ptr = sw_id(&w);
        w.id_local_var = sw_id(&w);
    }
    w.id_entry = sw_id(&w);

    /* ---- Header ---- */
    uint32_t header[5] = { 0x07230203u, 0x00010300u, 0x00000000u, 0, 0 };
    for (int i = 0; i < 5; i++)
        sw_push(&w, header[i]);

    /* ---- Capability / memory model ---- */
    uint32_t cap = 1; /* Shader */
    sw_emit(&w, OP_CAPABILITY, 1, &cap);
    if (w.need64) {
        uint32_t cap_i64 = 11; /* Int64 */
        sw_emit(&w, OP_CAPABILITY, 1, &cap_i64);
    }
    /* GLSL.std.450 extended instruction set (ex2/lg2/rsqrt/sqrt/abs/max/min).
     * Must live in the import section, before OpMemoryModel. */
    {
        static const char k_glsl[] = "GLSL.std.450";
        uint32_t ops[8];
        int k = 0;
        size_t nl = sizeof(k_glsl); /* includes trailing NUL */
        size_t nw = (nl + 3) / 4;
        ops[k++] = w.id_glsl;
        for (size_t wi = 0; wi < nw && k < 8; wi++) {
            uint32_t word = 0;
            for (int b = 0; b < 4; b++) {
                size_t idx = wi * 4 + b;
                char c = idx < nl ? k_glsl[idx] : '\0';
                word |= (uint32_t)(unsigned char)c << (8 * b);
            }
            ops[k++] = word;
        }
        sw_emit(&w, OP_EXT_INST_IMPORT, (uint16_t)k, ops);
    }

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
        ops[k++] = w.id_var_nctaid;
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
    sw_emit3(&w, OP_DECORATE, w.id_var_nctaid, DEC_BUILTIN, BUILTIN_NUM_WORKGROUPS);
    sw_emit3(&w, OP_DECORATE, w.id_workgroupsize, DEC_BUILTIN, BUILTIN_WORKGROUP_SIZE);

    /* ---- Types ---- */
    sw_emit(&w, OP_TYPE_VOID, 1, &w.id_void);
    sw_emit(&w, OP_TYPE_BOOL, 1, &w.id_bool);
    sw_emit(&w, OP_TYPE_INT, 3, (uint32_t[]){ w.id_uint, 32, 0 });
    if (w.need64)
        sw_emit(&w, OP_TYPE_INT, 3, (uint32_t[]){ w.id_u64, 64, 0 });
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
            (uint32_t[]){ w.id_ptr_wg_uint, SC_WORKGROUP, w.id_uint });
    sw_emit(&w, OP_TYPE_POINTER, 3,
            (uint32_t[]){ w.id_ptr_input_uvec3, SC_INPUT, w.id_uvec3 });

    /* ---- Constants (all needed, emitted before use) ---- */
    sw_emit_constants(&w);

    /* ---- WorkgroupSize built-in constant composite (uvec3 of block dims) ---- */
    {
        uint32_t ops[5] = { w.id_uvec3, w.id_workgroupsize,
                            sw_const_uint(&w, w.bx), sw_const_uint(&w, w.by),
                            sw_const_uint(&w, w.bz) };
        sw_emit(&w, OP_CONSTANT_COMPOSITE, 5, ops);
    }

    /* ---- Remaining types ---- */
    for (int b = 0; b < pg->sig.buffer_count; b++) {
        sw_emit2(&w, OP_TYPE_RUNTIME_ARRAY, w.id_buf_rarr[b], w.id_uint);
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
        sw_emit3(&w, OP_TYPE_ARRAY, w.id_sh_arr[s], w.id_uint, cnt);
        sw_emit3(&w, OP_TYPE_POINTER, w.id_sh_ptr[s], SC_WORKGROUP, w.id_sh_arr[s]);
    }
    if (pg->local_bytes > 0) {
        uint32_t lcnt = sw_const_uint(&w, (pg->local_bytes + 3u) / 4u);
        sw_emit3(&w, OP_TYPE_POINTER, w.id_ptr_fn_uint, SC_FUNCTION, w.id_uint);
        sw_emit3(&w, OP_TYPE_ARRAY, w.id_local_arr, w.id_uint, lcnt);
        sw_emit3(&w, OP_TYPE_POINTER, w.id_local_ptr, SC_FUNCTION, w.id_local_arr);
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
    sw_emit3(&w, OP_VARIABLE, w.id_ptr_input_uvec3, w.id_var_nctaid, SC_INPUT);

    /* ---- Function ---- */
    sw_emit4(&w, OP_FUNCTION, w.id_void, w.id_entry, 0, w.id_void_fn);
    w.cur_block = sw_id(&w);
    sw_emit(&w, OP_LABEL, 1, &w.cur_block);

    /* Function-storage variables must precede all other instructions in the
     * entry block, so the private depot variable goes here. */
    if (pg->local_bytes > 0)
        sw_emit3(&w, OP_VARIABLE, w.id_local_ptr, w.id_local_var, SC_FUNCTION);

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
    if (r == SUDA_SUCCESS && getenv("SUDA_DEBUG"))
        fprintf(stderr,
                "[suda] PTX parse: entry=%s instrs=%d regs=%d shared=%d; "
                "SPIR-V emit: %zu words\n",
                pg->sig.entry, pg->inst_count, pg->reg_count,
                pg->shared_count, binary_out->count);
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
