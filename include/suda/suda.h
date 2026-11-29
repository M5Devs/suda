#ifndef SUDA_H
#define SUDA_H

/*
 * suda.h — Public top-level header for SUDA.
 *
 * Clean-room, zero-bloat CUDA-compatible runtime over Vulkan Compute in Pure C11.
 * LGPL-3.0-or-later.
 *
 * This header pulls in the public ABI surface: driver API, runtime API,
 * and core types. No NVIDIA proprietary headers are referenced.
 */

#include <stddef.h>
#include <stdint.h>

#include "suda/abi.h"
#include "suda/driver.h"
#include "suda/runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Version of the SUDA runtime. */
#define SUDA_VERSION_MAJOR 0
#define SUDA_VERSION_MINOR 1
#define SUDA_VERSION_PATCH 0

#define SUDA_MAKE_VERSION(maj, min, pat) \
    (((maj) << 16) | ((min) << 8) | (pat))

#define SUDA_VERSION \
    SUDA_MAKE_VERSION(SUDA_VERSION_MAJOR, SUDA_VERSION_MINOR, SUDA_VERSION_PATCH)

/* Initialize the SUDA runtime. Must be called before any other SUDA API. */
SUDA_API suda_result_t suda_init(void);

/* Shut down the SUDA runtime and release all resources. */
SUDA_API void suda_shutdown(void);

/* Return the SUDA version as a packed 32-bit integer. */
SUDA_API uint32_t suda_version(void);

#ifdef __cplusplus
}
#endif

#endif /* SUDA_H */