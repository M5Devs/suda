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

#ifdef __cplusplus
}
#endif

#endif /* SUDA_PTX2SPV_H */