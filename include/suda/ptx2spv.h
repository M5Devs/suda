#ifndef SUDA_PTX2SPV_H
#define SUDA_PTX2SPV_H

/*
 * suda/ptx2spv.h — Pure C11 PTX parser and direct SPIR-V uint32 binary emitter.
 *
 * Clean-room implementation: parses PTX text and emits a SPIR-V binary
 * (array of uint32 words) suitable for consumption by a Vulkan compute
 * pipeline. No LLVM, no NVIDIA headers.
 *
 * LGPL-3.0-or-later.
 */

#include <stddef.h>
#include <stdint.h>

#include "suda/abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* A dynamically growable buffer of uint32 SPIR-V words. */
typedef struct suda_spirv_binary {
    uint32_t *words;
    size_t    count;   /* number of words currently in use */
    size_t    cap;     /* allocated capacity in words */
} suda_spirv_binary_t;

/* Initialize an empty SPIR-V binary buffer. */
void suda_spirv_binary_init(suda_spirv_binary_t *bin);

/* Append a single word to the binary. */
void suda_spirv_binary_push(suda_spirv_binary_t *bin, uint32_t word);

/* Free the binary buffer. */
void suda_spirv_binary_destroy(suda_spirv_binary_t *bin);

/* Compile a PTX source string into a SPIR-V binary.
 *
 * ptx_source: NUL-terminated PTX text.
 * binary_out: on success, filled with the emitted SPIR-V words (must be
 *             destroyed with suda_spirv_binary_destroy).
 *
 * Returns SUDA_SUCCESS on success, or an error code (SUDA_ERROR_INVALID_PTX,
 * SUDA_ERROR_OUT_OF_MEMORY, etc.).
 */
suda_result_t suda_ptx2spv_compile(const char *ptx_source,
                                   suda_spirv_binary_t *binary_out);

/* Convenience: compile PTX from a file on disk. */
suda_result_t suda_ptx2spv_compile_file(const char *path,
                                        suda_spirv_binary_t *binary_out);

/* ---- Kernel signature introspection ---------------------------------- */

#define SUDA_PTX_MAX_PARAMS 16

typedef enum suda_ptx_param_kind {
    SUDA_PTX_PARAM_BUFFER = 0,  /* .u64 pointer parameter -> storage buffer */
    SUDA_PTX_PARAM_U32    = 1,  /* .u32 scalar parameter (packed into args) */
    SUDA_PTX_PARAM_F32    = 2,  /* .f32 scalar parameter (packed into args) */
} suda_ptx_param_kind_t;

typedef struct suda_ptx_param {
    char                  name[32];
    suda_ptx_param_kind_t kind;
} suda_ptx_param_t;

typedef struct suda_ptx_signature {
    char             entry[64];
    int              param_count;
    suda_ptx_param_t params[SUDA_PTX_MAX_PARAMS];
    int              buffer_count;   /* count of SUDA_PTX_PARAM_BUFFER */
    int              scalar_count;   /* count of scalar (U32/F32) params */
} suda_ptx_signature_t;

/* Parse the entry-point signature (buffer/scalar parameters) from PTX text.
 * entry may be NULL to use the first `.entry` found. */
suda_result_t suda_ptx2spv_parse_signature(const char *ptx_source,
                                           const char *entry,
                                           suda_ptx_signature_t *sig_out);

/* Compile PTX to SPIR-V using an explicit signature and workgroup size.
 * Buffer parameters bind to storage buffers at bindings 0..buffer_count-1;
 * scalar parameters are packed into one additional storage buffer at binding
 * buffer_count (when scalar_count > 0), in declaration order at 4-byte
 * offsets. block_x/y/z set the SPIR-V LocalSize execution mode. */
suda_result_t suda_ptx2spv_compile_ex(const char *ptx_source,
                                      const suda_ptx_signature_t *sig,
                                      unsigned block_x, unsigned block_y,
                                      unsigned block_z,
                                      suda_spirv_binary_t *binary_out);

#ifdef __cplusplus
}
#endif

#endif /* SUDA_PTX2SPV_H */