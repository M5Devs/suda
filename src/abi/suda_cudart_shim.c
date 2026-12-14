/*
 * suda_cudart_shim.c — Clean-room libcudart drop-in (LD_PRELOAD).
 *
 * An unmodified nvcc-compiled executable imports cudaMalloc / cudaMemcpy /
 * __cudaRegisterFatBinary / __cudaRegisterFunction / __cudaGetKernel /
 * __cudaLaunchKernel etc. from libcudart.so.  This file implements those
 * entry points on top of the SUDA runtime so the binary runs over the Vulkan
 * backend via `LD_PRELOAD=libcudart.so`.  No NVIDIA headers or source code are
 * referenced.
 *
 * LGPL-3.0-or-later.
 */

#include "suda/cudart_shim.h"
#include "suda/driver.h"
#include "suda/runtime.h"
#include "suda/fatbin.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

/* ---- Lazy runtime + context ---- */

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static int             g_ready;
static suda_context_t  g_ctx;

static int cudart_ready(void)
{
    if (g_ready)
        return 1;
    pthread_mutex_lock(&g_lock);
    if (!g_ready) {
        if (sudaInit(0) == SUDA_SUCCESS &&
            sudaCtxCreate(&g_ctx, 0, NULL) == SUDA_SUCCESS)
            g_ready = 1;
    }
    pthread_mutex_unlock(&g_lock);
    return g_ready;
}

/* ---- Module / function registry ---- */

typedef struct cudart_module {
    suda_module_t          mod;      /* lazily created on first launch */
    char                  *ptx;      /* owned PTX text */
    size_t                 ptx_size;
    struct cudart_module  *next;
} cudart_module_t;

typedef struct cudart_func {
    const void            *host_stub;
    char                  *name;     /* device entry name in the PTX */
    suda_function_t        fn;       /* lazily resolved */
    cudart_module_t       *module;
    struct cudart_func    *next;
} cudart_func_t;

static cudart_module_t *g_modules;
static cudart_func_t   *g_funcs;

static char *cudart_strdup(const char *s)
{
    size_t n = strlen(s) + 1;
    char *p = malloc(n);
    if (p)
        memcpy(p, s, n);
    return p;
}

static cudart_func_t *cudart_find_func(const void *host_stub)
{
    for (cudart_func_t *f = g_funcs; f; f = f->next)
        if (f->host_stub == host_stub)
            return f;
    return NULL;
}

/* ---- Registration ---- */

SUDA_API void **__cudaRegisterFatBinary(void *fatCubin)
{
    if (!cudart_ready() || !fatCubin)
        return NULL;

    suda_fatbin_t fb;
    if (suda_fatbin_parse(fatCubin, sizeof(void *) * 3, &fb) != SUDA_SUCCESS)
        return NULL;

    size_t psz = 0;
    const char *ptx = suda_fatbin_get_ptx(&fb, &psz);
    if (!ptx) {
        suda_fatbin_destroy(&fb);
        return NULL;
    }

    cudart_module_t *m = calloc(1, sizeof(*m));
    if (!m) {
        suda_fatbin_destroy(&fb);
        return NULL;
    }
    m->ptx = malloc(psz);
    if (!m->ptx) {
        free(m);
        suda_fatbin_destroy(&fb);
        return NULL;
    }
    memcpy(m->ptx, ptx, psz);
    m->ptx_size = psz;
    m->next = g_modules;
    g_modules = m;

    suda_fatbin_destroy(&fb);
    return (void **)m;
}

SUDA_API void __cudaRegisterFatBinaryEnd(void) { }

SUDA_API void __cudaUnregisterFatBinary(void **fatCubinHandle)
{
    (void)fatCubinHandle; /* modules stay alive until process exit */
}

SUDA_API void __cudaRegisterFunction(void **fatCubinHandle,
                                     const char *hostFun, char *deviceFun,
                                     const char *deviceName, int thread_limit,
                                     void *tid, void *bid, void *bDim,
                                     void *gDim, int *wSize)
{
    (void)thread_limit;
    (void)tid; (void)bid; (void)bDim; (void)gDim; (void)wSize;

    cudart_module_t *m = (cudart_module_t *)fatCubinHandle;
    if (!m || !hostFun)
        return;
    const char *nm = (deviceFun && deviceFun[0]) ? deviceFun : deviceName;
    if (!nm || !nm[0])
        return;
    cudart_func_t *f = calloc(1, sizeof(*f));
    if (!f)
        return;
    f->host_stub = hostFun;
    f->name = cudart_strdup(nm);
    f->module = m;
    f->next = g_funcs;
    g_funcs = f;
}

SUDA_API int __cudaInitModule(void **fatCubinHandle)
{
    (void)fatCubinHandle;
    return SUDA_CUDA_SUCCESS;
}

/* ---- Launch ---- */

SUDA_API int __cudaGetKernel(void **kernel, const void *hostFun)
{
    if (!cudart_ready() || !kernel || !hostFun)
        return SUDA_CUDA_ERROR_INVALID_VALUE;
    cudart_func_t *f = cudart_find_func(hostFun);
    if (!f)
        return SUDA_CUDA_ERROR_INVALID_DEVICE_FUNCTION;
    if (!f->fn) {
        if (!f->module->mod &&
            sudaModuleLoadData(&f->module->mod, f->module->ptx,
                               f->module->ptx_size) != SUDA_SUCCESS)
            return SUDA_CUDA_ERROR_INVALID_DEVICE_FUNCTION;
        if (sudaModuleGetFunction(&f->fn, f->module->mod, f->name)
                != SUDA_SUCCESS)
            return SUDA_CUDA_ERROR_INVALID_DEVICE_FUNCTION;
    }
    *kernel = (void *)f;
    return SUDA_CUDA_SUCCESS;
}

typedef struct {
    suda_dim3 grid, block;
    size_t    shared;
    void     *stream;
} cudart_cfg_t;

static _Thread_local cudart_cfg_t g_cfg[64];
static _Thread_local int          g_cfg_top;

SUDA_API int __cudaPushCallConfiguration(suda_dim3 gridDim, suda_dim3 blockDim,
                                         size_t sharedMem, void *stream)
{
    if (g_cfg_top >= 64)
        return SUDA_CUDA_ERROR_INVALID_VALUE;
    g_cfg[g_cfg_top].grid = gridDim;
    g_cfg[g_cfg_top].block = blockDim;
    g_cfg[g_cfg_top].shared = sharedMem;
    g_cfg[g_cfg_top].stream = stream;
    g_cfg_top++;
    return SUDA_CUDA_SUCCESS;
}

SUDA_API int __cudaPopCallConfiguration(suda_dim3 *gridDim, suda_dim3 *blockDim,
                                        size_t *sharedMem, void **stream)
{
    if (g_cfg_top <= 0)
        return SUDA_CUDA_ERROR_INVALID_VALUE;
    g_cfg_top--;
    if (gridDim)   *gridDim   = g_cfg[g_cfg_top].grid;
    if (blockDim)  *blockDim  = g_cfg[g_cfg_top].block;
    if (sharedMem) *sharedMem = g_cfg[g_cfg_top].shared;
    if (stream)    *stream    = g_cfg[g_cfg_top].stream;
    return SUDA_CUDA_SUCCESS;
}

SUDA_API int __cudaLaunchKernel(const void *kernel, suda_dim3 gridDim,
                                suda_dim3 blockDim, void **args,
                                size_t sharedMem, void *stream)
{
    cudart_func_t *f = (cudart_func_t *)kernel;
    if (!f || !f->fn)
        return SUDA_CUDA_ERROR_INVALID_DEVICE_FUNCTION;
    return (int)sudaLaunchKernel(f->fn,
                                 gridDim.x, gridDim.y, gridDim.z,
                                 blockDim.x, blockDim.y, blockDim.z,
                                 (unsigned)sharedMem, (suda_stream_t)stream,
                                 args, NULL);
}

SUDA_API int cudaLaunchKernel(const void *func, suda_dim3 gridDim,
                              suda_dim3 blockDim, void **args,
                              size_t sharedMem, void *stream)
{
    void *kernel = NULL;
    int rc = __cudaGetKernel(&kernel, func);
    if (rc != SUDA_CUDA_SUCCESS)
        return rc;
    return __cudaLaunchKernel(kernel, gridDim, blockDim, args, sharedMem,
                              stream);
}

/* ---- Memory / device ---- */

static _Thread_local int g_last_error;

SUDA_API int cudaMalloc(void **devPtr, size_t size)
{
    if (!cudart_ready())
        return g_last_error = SUDA_CUDA_ERROR_INVALID_VALUE;
    return g_last_error = (int)sudaMemAlloc(devPtr, size);
}

SUDA_API int cudaFree(void *devPtr)
{
    return g_last_error = (int)sudaMemFree(devPtr);
}

SUDA_API int cudaMemcpy(void *dst, const void *src, size_t count, int kind)
{
    if (!cudart_ready())
        return g_last_error = SUDA_CUDA_ERROR_INVALID_VALUE;
    int rc;
    switch (kind) {
    case 1:  rc = (int)sudaMemcpyHtoD(dst, src, count); break; /* H2D */
    case 2:  rc = (int)sudaMemcpyDtoH(dst, src, count); break; /* D2H */
    case 3:  rc = (int)sudaMemcpyDtoD(dst, src, count); break; /* D2D */
    case 0:  memcpy(dst, src, count); rc = SUDA_CUDA_SUCCESS; break;
    default: rc = (int)sudaMemcpy(dst, src, count, kind); break;
    }
    return g_last_error = rc;
}

SUDA_API int cudaMemset(void *devPtr, int value, size_t count)
{
    if (!cudart_ready())
        return g_last_error = SUDA_CUDA_ERROR_INVALID_VALUE;
    return g_last_error = (int)sudaMemset(devPtr, value, count);
}

SUDA_API int cudaDeviceSynchronize(void)
{
    if (!cudart_ready())
        return g_last_error = SUDA_CUDA_ERROR_INVALID_VALUE;
    return g_last_error = (int)sudaCtxSynchronize();
}

SUDA_API int cudaGetDeviceCount(int *count)
{
    if (!cudart_ready())
        return g_last_error = SUDA_CUDA_ERROR_INVALID_VALUE;
    return g_last_error = (int)sudaGetDeviceCount(count);
}

SUDA_API int cudaSetDevice(int device)
{
    (void)device;
    return SUDA_CUDA_SUCCESS;
}

SUDA_API int cudaGetDevice(int *device)
{
    if (device)
        *device = 0;
    return SUDA_CUDA_SUCCESS;
}

SUDA_API int cudaGetLastError(void)
{
    int e = g_last_error;
    g_last_error = SUDA_CUDA_SUCCESS;
    return e;
}

SUDA_API int cudaPeekAtLastError(void)
{
    return g_last_error;
}

SUDA_API const char *cudaGetErrorString(int err)
{
    return err == SUDA_CUDA_SUCCESS ? "no error" : "runtime error";
}

SUDA_API const char *cudaGetErrorName(int err)
{
    return err == SUDA_CUDA_SUCCESS ? "cudaSuccess" : "cudaErrorUnknown";
}

/* ---- Streams ---- */

SUDA_API int cudaStreamCreate(void **stream)
{
    if (!cudart_ready())
        return g_last_error = SUDA_CUDA_ERROR_INVALID_VALUE;
    suda_stream_t s = NULL;
    int rc = (int)sudaStreamCreate(&s, 0);
    if (stream)
        *stream = (void *)s;
    return g_last_error = rc;
}

SUDA_API int cudaStreamDestroy(void *stream)
{
    return g_last_error = (int)sudaStreamDestroy((suda_stream_t)stream);
}

SUDA_API int cudaStreamSynchronize(void *stream)
{
    return g_last_error = (int)sudaStreamSynchronize((suda_stream_t)stream);
}
