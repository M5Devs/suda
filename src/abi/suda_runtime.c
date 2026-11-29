/*
 * suda_runtime.c — Clean-room libcudart Runtime API shim implementation.
 *
 * Implements only the runtime-specific entry points not present in the driver
 * API: sudaRuntimeGetVersion, sudaGetErrorString, sudaGetErrorName.
 * All driver-like functions (sudaInit, sudaMemcpy, sudaLaunchKernel, etc.)
 * are implemented once in suda_driver.c and redeclared in suda/runtime.h.
 *
 * LGPL-3.0-or-later.
 */

#include "suda/runtime.h"

/* =========================================================================
 * Initialization / version
 * ========================================================================= */

SUDA_API suda_result_t sudaRuntimeGetVersion(int *runtimeVersion)
{
    if (!runtimeVersion)
        return SUDA_ERROR_INVALID_VALUE;

    *runtimeVersion = (0 << 16) | (1 << 8) | 0;
    return SUDA_SUCCESS;
}

/* =========================================================================
 * Error strings
 * ========================================================================= */

SUDA_API const char *sudaGetErrorString(suda_result_t error)
{
    switch (error) {
    case SUDA_SUCCESS:                   return "no error";
    case SUDA_ERROR_INVALID_VALUE:       return "invalid value";
    case SUDA_ERROR_OUT_OF_MEMORY:       return "out of memory";
    case SUDA_ERROR_NOT_INITIALIZED:     return "not initialized";
    case SUDA_ERROR_DEINITIALIZED:       return "deinitialized";
    case SUDA_ERROR_NO_DEVICE:           return "no device";
    case SUDA_ERROR_INVALID_DEVICE:      return "invalid device";
    case SUDA_ERROR_INVALID_IMAGE:       return "invalid image";
    case SUDA_ERROR_INVALID_CONTEXT:     return "invalid context";
    case SUDA_ERROR_INVALID_PTX:         return "invalid PTX";
    case SUDA_ERROR_INVALID_SOURCE:      return "invalid source";
    case SUDA_ERROR_FILE_NOT_FOUND:      return "file not found";
    case SUDA_ERROR_NOT_FOUND:           return "not found";
    case SUDA_ERROR_NOT_READY:           return "not ready";
    case SUDA_ERROR_ILLEGAL_ADDRESS:     return "illegal address";
    case SUDA_ERROR_LAUNCH_OUT_OF_RESOURCES:
        return "launch out of resources";
    case SUDA_ERROR_LAUNCH_TIMEOUT:      return "launch timeout";
    case SUDA_ERROR_LAUNCH_INCOMPATIBLE_TEXTURING:
        return "launch incompatible texturing";
    case SUDA_ERROR_UNKNOWN:             return "unknown error";
    default:                             return "unknown error";
    }
}

SUDA_API const char *sudaGetErrorName(suda_result_t error)
{
    switch (error) {
    case SUDA_SUCCESS:                   return "SUDA_SUCCESS";
    case SUDA_ERROR_INVALID_VALUE:       return "SUDA_ERROR_INVALID_VALUE";
    case SUDA_ERROR_OUT_OF_MEMORY:       return "SUDA_ERROR_OUT_OF_MEMORY";
    case SUDA_ERROR_NOT_INITIALIZED:     return "SUDA_ERROR_NOT_INITIALIZED";
    case SUDA_ERROR_DEINITIALIZED:       return "SUDA_ERROR_DEINITIALIZED";
    case SUDA_ERROR_NO_DEVICE:           return "SUDA_ERROR_NO_DEVICE";
    case SUDA_ERROR_INVALID_DEVICE:      return "SUDA_ERROR_INVALID_DEVICE";
    case SUDA_ERROR_INVALID_IMAGE:       return "SUDA_ERROR_INVALID_IMAGE";
    case SUDA_ERROR_INVALID_CONTEXT:     return "SUDA_ERROR_INVALID_CONTEXT";
    case SUDA_ERROR_INVALID_PTX:         return "SUDA_ERROR_INVALID_PTX";
    case SUDA_ERROR_INVALID_SOURCE:      return "SUDA_ERROR_INVALID_SOURCE";
    case SUDA_ERROR_FILE_NOT_FOUND:      return "SUDA_ERROR_FILE_NOT_FOUND";
    case SUDA_ERROR_NOT_FOUND:           return "SUDA_ERROR_NOT_FOUND";
    case SUDA_ERROR_NOT_READY:           return "SUDA_ERROR_NOT_READY";
    case SUDA_ERROR_ILLEGAL_ADDRESS:     return "SUDA_ERROR_ILLEGAL_ADDRESS";
    case SUDA_ERROR_LAUNCH_OUT_OF_RESOURCES:
        return "SUDA_ERROR_LAUNCH_OUT_OF_RESOURCES";
    case SUDA_ERROR_LAUNCH_TIMEOUT:      return "SUDA_ERROR_LAUNCH_TIMEOUT";
    case SUDA_ERROR_LAUNCH_INCOMPATIBLE_TEXTURING:
        return "SUDA_ERROR_LAUNCH_INCOMPATIBLE_TEXTURING";
    case SUDA_ERROR_UNKNOWN:             return "SUDA_ERROR_UNKNOWN";
    default:                             return "SUDA_ERROR_UNKNOWN";
    }
}