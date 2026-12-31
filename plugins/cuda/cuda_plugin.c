/*
 * OpenCompute Core (OCC) External Plug-In: NVIDIA CUDA (Driver API + PTX)
 *
 * Probes nvcuda.dll / libcuda.so.1 dynamically at load time with zero
 * compile-time dependency on the CUDA Toolkit.
 *
 * - Hardware mode ("x-nvidia-cuda/1.0-driver"): active when a CUDA driver
 *   library is present, cuInit(0) succeeds, cuDeviceGetCount() >= 1, and
 *   OCC_CUDA_SIM != "1".
 * - Bring-up simulation mode ("x-nvidia-cuda/1.0-sim"): deterministic fallback
 *   when no CUDA GPU/driver is attached. Validates "x.nvidia.ptx.v1" envelopes,
 *   executes "occ.ir.v1" kernels, and serves math.linalg.v1 / comm.collective.v1.
 *
 * Single exported symbol: occ_plugin_bind
 */

#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#include "occ/occ.h"
#include "occ/occ_plugin.h"
#include "occ/occ_ext.h"
#include "../../common/dynload.h"
#include "../../common/occ_mini_ir.h"
#include <stdlib.h>
#include <string.h>

/* Minimal CUDA Driver API ABI declarations (runtime-probed, no cuda.h required) */
typedef int CUresult;
typedef int CUdevice;
typedef void* CUcontext;
typedef void* CUstream;
typedef void* CUmodule;
typedef void* CUfunction;
typedef uint64_t CUdeviceptr;

typedef struct cuda_driver_api_t {
    occ_ext_lib_t lib;
    int active;
    int device_count;
    CUresult (*cuInit)(unsigned int flags);
    CUresult (*cuDeviceGetCount)(int* count);
    CUresult (*cuDeviceGet)(CUdevice* device, int ordinal);
    CUresult (*cuCtxCreate)(CUcontext* pctx, unsigned int flags, CUdevice dev);
    CUresult (*cuCtxDestroy)(CUcontext ctx);
    CUresult (*cuCtxSetCurrent)(CUcontext ctx);
    CUresult (*cuStreamCreate)(CUstream* phStream, unsigned int flags);
    CUresult (*cuStreamSynchronize)(CUstream hStream);
    CUresult (*cuStreamDestroy)(CUstream hStream);
    CUresult (*cuMemAlloc)(CUdeviceptr* dptr, size_t bytesize);
    CUresult (*cuMemFree)(CUdeviceptr dptr);
    CUresult (*cuMemHostAlloc)(void** pp, size_t bytesize, unsigned int flags);
    CUresult (*cuMemFreeHost)(void* p);
    CUresult (*cuMemcpyHtoDAsync)(CUdeviceptr dstDevice, const void* srcHost, size_t ByteCount, CUstream hStream);
    CUresult (*cuMemcpyDtoHAsync)(void* dstHost, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream);
    CUresult (*cuModuleLoadData)(CUmodule* module, const void* image);
    CUresult (*cuModuleUnload)(CUmodule hmod);
    CUresult (*cuModuleGetFunction)(CUfunction* hfunc, CUmodule hmod, const char* name);
    CUresult (*cuLaunchKernel)(CUfunction f,
                               unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                               unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                               unsigned int sharedMemBytes, CUstream hStream,
                               void** kernelParams, void** extra);
} cuda_driver_api_t;

static cuda_driver_api_t g_cuda = {0};
static int g_probed = 0;

static const uint32_t g_supported_exts[] = {
    OCC_EXT_TYPE_STREAM_PRIORITY,
    OCC_EXT_TYPE_PAYLOAD_HINT,
    OCC_EXT_TYPE_FP8_SCALING,
    OCC_EXT_TYPE_ASYNC_DMA,
    OCC_EXT_TYPE_COLLECTIVE_CONFIG,
};

static const char* cuda_backend_mode(void) {
    return g_cuda.active ? "driver" : "sim";
}

static void cuda_probe_driver(void) {
    const char* sim_env;
    int count = 0;
    if (g_probed) return;
    g_probed = 1;

    sim_env = getenv("OCC_CUDA_SIM");
    if (sim_env && strcmp(sim_env, "1") == 0) {
        return;
    }

#ifdef _WIN32
    g_cuda.lib = occ_ext_dlopen("nvcuda.dll");
#else
    g_cuda.lib = occ_ext_dlopen("libcuda.so.1");
    if (!g_cuda.lib) g_cuda.lib = occ_ext_dlopen("libcuda.so");
#endif
    if (!g_cuda.lib) return;

    g_cuda.cuInit              = (CUresult (*)(unsigned int))occ_ext_dlsym(g_cuda.lib, "cuInit");
    g_cuda.cuDeviceGetCount    = (CUresult (*)(int*))occ_ext_dlsym(g_cuda.lib, "cuDeviceGetCount");
    g_cuda.cuDeviceGet         = (CUresult (*)(CUdevice*, int))occ_ext_dlsym(g_cuda.lib, "cuDeviceGet");
    g_cuda.cuCtxCreate         = (CUresult (*)(CUcontext*, unsigned int, CUdevice))occ_ext_dlsym(g_cuda.lib, "cuCtxCreate_v2");
    if (!g_cuda.cuCtxCreate)
        g_cuda.cuCtxCreate     = (CUresult (*)(CUcontext*, unsigned int, CUdevice))occ_ext_dlsym(g_cuda.lib, "cuCtxCreate");
    g_cuda.cuCtxDestroy        = (CUresult (*)(CUcontext))occ_ext_dlsym(g_cuda.lib, "cuCtxDestroy_v2");
    if (!g_cuda.cuCtxDestroy)
        g_cuda.cuCtxDestroy    = (CUresult (*)(CUcontext))occ_ext_dlsym(g_cuda.lib, "cuCtxDestroy");
    g_cuda.cuCtxSetCurrent     = (CUresult (*)(CUcontext))occ_ext_dlsym(g_cuda.lib, "cuCtxSetCurrent");
    g_cuda.cuStreamCreate      = (CUresult (*)(CUstream*, unsigned int))occ_ext_dlsym(g_cuda.lib, "cuStreamCreate");
    g_cuda.cuStreamSynchronize = (CUresult (*)(CUstream))occ_ext_dlsym(g_cuda.lib, "cuStreamSynchronize");
    g_cuda.cuStreamDestroy     = (CUresult (*)(CUstream))occ_ext_dlsym(g_cuda.lib, "cuStreamDestroy_v2");
    if (!g_cuda.cuStreamDestroy)
        g_cuda.cuStreamDestroy = (CUresult (*)(CUstream))occ_ext_dlsym(g_cuda.lib, "cuStreamDestroy");
    g_cuda.cuMemAlloc          = (CUresult (*)(CUdeviceptr*, size_t))occ_ext_dlsym(g_cuda.lib, "cuMemAlloc_v2");
    if (!g_cuda.cuMemAlloc)
        g_cuda.cuMemAlloc      = (CUresult (*)(CUdeviceptr*, size_t))occ_ext_dlsym(g_cuda.lib, "cuMemAlloc");
    g_cuda.cuMemFree           = (CUresult (*)(CUdeviceptr))occ_ext_dlsym(g_cuda.lib, "cuMemFree_v2");
    if (!g_cuda.cuMemFree)
        g_cuda.cuMemFree       = (CUresult (*)(CUdeviceptr))occ_ext_dlsym(g_cuda.lib, "cuMemFree");
    g_cuda.cuMemHostAlloc      = (CUresult (*)(void**, size_t, unsigned int))occ_ext_dlsym(g_cuda.lib, "cuMemHostAlloc");
    g_cuda.cuMemFreeHost       = (CUresult (*)(void*))occ_ext_dlsym(g_cuda.lib, "cuMemFreeHost");
    g_cuda.cuMemcpyHtoDAsync   = (CUresult (*)(CUdeviceptr, const void*, size_t, CUstream))occ_ext_dlsym(g_cuda.lib, "cuMemcpyHtoDAsync_v2");
    g_cuda.cuMemcpyDtoHAsync   = (CUresult (*)(void*, CUdeviceptr, size_t, CUstream))occ_ext_dlsym(g_cuda.lib, "cuMemcpyDtoHAsync_v2");
    g_cuda.cuModuleLoadData    = (CUresult (*)(CUmodule*, const void*))occ_ext_dlsym(g_cuda.lib, "cuModuleLoadData");
    g_cuda.cuModuleUnload      = (CUresult (*)(CUmodule))occ_ext_dlsym(g_cuda.lib, "cuModuleUnload");
    g_cuda.cuModuleGetFunction = (CUresult (*)(CUfunction*, CUmodule, const char*))occ_ext_dlsym(g_cuda.lib, "cuModuleGetFunction");
    g_cuda.cuLaunchKernel      = (CUresult (*)(CUfunction, unsigned int, unsigned int, unsigned int,
                                               unsigned int, unsigned int, unsigned int,
                                               unsigned int, CUstream, void**, void**))occ_ext_dlsym(g_cuda.lib, "cuLaunchKernel");

    if (!g_cuda.cuInit || !g_cuda.cuDeviceGetCount || !g_cuda.cuDeviceGet ||
        !g_cuda.cuCtxCreate || !g_cuda.cuCtxDestroy || !g_cuda.cuStreamCreate ||
        !g_cuda.cuStreamSynchronize || !g_cuda.cuStreamDestroy ||
        !g_cuda.cuMemAlloc || !g_cuda.cuMemFree ||
        !g_cuda.cuMemcpyHtoDAsync || !g_cuda.cuMemcpyDtoHAsync ||
        !g_cuda.cuModuleLoadData || !g_cuda.cuModuleUnload ||
        !g_cuda.cuModuleGetFunction || !g_cuda.cuLaunchKernel) {
        occ_ext_dlclose(g_cuda.lib);
        g_cuda.lib = NULL;
        return;
    }

    if (g_cuda.cuInit(0) == 0 && g_cuda.cuDeviceGetCount(&count) == 0 && count >= 1) {
        g_cuda.active = 1;
        g_cuda.device_count = count;
    } else {
        occ_ext_dlclose(g_cuda.lib);
        g_cuda.lib = NULL;
    }
}

typedef struct cuda_occ_device_t {
    uint32_t index;
    int is_hw;
    CUcontext ctx;
} cuda_occ_device_t;

typedef struct cuda_occ_stream_t {
    cuda_occ_device_t* dev;
    CUstream stream;
} cuda_occ_stream_t;

typedef struct cuda_occ_module_t {
    int is_hw;
    CUmodule hw_mod;
    occ_mini_module_t sim_mod;
} cuda_occ_module_t;

typedef struct cuda_occ_kernel_t {
    int is_hw;
    CUfunction hw_fn;
    occ_mini_kernel_t sim_kernel;
} cuda_occ_kernel_t;

static uint32_t cuda_query_extension(const char* ext_name) {
    if (!ext_name) return 0;
    if (strcmp(ext_name, "x.nvidia.cuda_ptx") == 0) return 1;
    if (strcmp(ext_name, "occ.ext.fp8_fp4") == 0) return 1;
    if (strcmp(ext_name, "occ.ext.async_dma") == 0) return 1;
    if (strcmp(ext_name, "occ.ext.collectives") == 0) return 1;
    return 0;
}

static void* cuda_get_proc_address(const char* symbol_name) {
    if (!symbol_name) return NULL;
    if (strcmp(symbol_name, "occ_cuda_backend_mode") == 0) return (void*)&cuda_backend_mode;
    return NULL;
}

static occ_status_t cuda_acquire_table(occ_device_handle device, const occ_table_request_t* req,
                                       void** out_table_struct) {
    (void)device;
    if (!req || !req->table_name || !out_table_struct) return OCC_ERROR_INVALID_ARG;
    if (req->p_next) {
        occ_status_t vst = occ_plugin_validate_ext_chain(
            req->p_next, g_supported_exts, sizeof(g_supported_exts) / sizeof(g_supported_exts[0]));
        if (vst != OCC_SUCCESS) return vst;
    }
    if (strcmp(req->table_name, "math.linalg.v1") == 0 && req->min_version <= 1u) {
        *out_table_struct = (void*)occ_plugin_get_fallback_linalg_table();
        return OCC_SUCCESS;
    }
    if (strcmp(req->table_name, "comm.collective.v1") == 0 && req->min_version <= 1u) {
        *out_table_struct = (void*)occ_plugin_get_fallback_collective_table();
        return OCC_SUCCESS;
    }
    return OCC_ERROR_UNSUPPORTED;
}

static occ_status_t cuda_device_create(uint32_t index, occ_device_handle* out_device) {
    cuda_occ_device_t* d;
    uint32_t max_dev = g_cuda.active ? (uint32_t)g_cuda.device_count : 1u;
    if (!out_device || index >= max_dev) return OCC_ERROR_INVALID_ARG;
    d = (cuda_occ_device_t*)calloc(1, sizeof(*d));
    if (!d) return OCC_ERROR_OUT_OF_MEMORY;
    d->index = index;
    if (g_cuda.active) {
        CUdevice cudev = 0;
        if (g_cuda.cuDeviceGet(&cudev, (int)index) != 0 ||
            g_cuda.cuCtxCreate(&d->ctx, 0, cudev) != 0) {
            free(d);
            return OCC_ERROR_DEVICE_LOST;
        }
        d->is_hw = 1;
    }
    *out_device = (occ_device_handle)d;
    return OCC_SUCCESS;
}

static void cuda_device_destroy(occ_device_handle device) {
    cuda_occ_device_t* d = (cuda_occ_device_t*)device;
    if (!d) return;
    if (d->is_hw && d->ctx) (void)g_cuda.cuCtxDestroy(d->ctx);
    free(d);
}

static void cuda_ensure_ctx(cuda_occ_device_t* d) {
    if (d && d->is_hw && d->ctx && g_cuda.cuCtxSetCurrent) {
        (void)g_cuda.cuCtxSetCurrent(d->ctx);
    }
}

static occ_status_t cuda_stream_create(occ_device_handle device, occ_stream_handle* out_stream) {
    cuda_occ_device_t* d = (cuda_occ_device_t*)device;
    cuda_occ_stream_t* s;
    if (!d || !out_stream) return OCC_ERROR_INVALID_ARG;
    s = (cuda_occ_stream_t*)calloc(1, sizeof(*s));
    if (!s) return OCC_ERROR_OUT_OF_MEMORY;
    s->dev = d;
    if (d->is_hw) {
        cuda_ensure_ctx(d);
        if (g_cuda.cuStreamCreate(&s->stream, 0) != 0) {
            free(s);
            return OCC_ERROR_DEVICE_LOST;
        }
    }
    *out_stream = (occ_stream_handle)s;
    return OCC_SUCCESS;
}

static occ_status_t cuda_stream_sync(occ_stream_handle stream) {
    cuda_occ_stream_t* s = (cuda_occ_stream_t*)stream;
    if (!s) return OCC_ERROR_INVALID_ARG;
    if (s->dev && s->dev->is_hw) {
        cuda_ensure_ctx(s->dev);
        return (g_cuda.cuStreamSynchronize(s->stream) == 0) ? OCC_SUCCESS : OCC_ERROR_DEVICE_LOST;
    }
    return OCC_SUCCESS;
}

static void cuda_stream_destroy(occ_stream_handle stream) {
    cuda_occ_stream_t* s = (cuda_occ_stream_t*)stream;
    if (!s) return;
    if (s->dev && s->dev->is_hw && s->stream) {
        cuda_ensure_ctx(s->dev);
        (void)g_cuda.cuStreamDestroy(s->stream);
    }
    free(s);
}

static occ_status_t cuda_malloc_dev(occ_device_handle device, size_t bytes, void** out_ptr) {
    cuda_occ_device_t* d = (cuda_occ_device_t*)device;
    if (!d || !out_ptr || bytes == 0) return OCC_ERROR_INVALID_ARG;
    if (d->is_hw) {
        cuda_ensure_ctx(d);
        if (g_cuda.cuMemHostAlloc && g_cuda.cuMemFreeHost) {
            /* CU_MEMHOSTALLOC_DEVICEMAP (0x02): UVA-mapped host+device memory so both
             * real GPU kernels and zero-copy kDLCPU DLPack consumers work safely. */
            void* p = NULL;
            if (g_cuda.cuMemHostAlloc(&p, bytes, 2u) == 0 && p) {
                *out_ptr = p;
                return OCC_SUCCESS;
            }
        }
        {
            CUdeviceptr dptr = 0;
            if (g_cuda.cuMemAlloc(&dptr, bytes) != 0) return OCC_ERROR_OUT_OF_MEMORY;
            *out_ptr = (void*)(uintptr_t)dptr;
            return OCC_SUCCESS;
        }
    }
    *out_ptr = calloc(1, bytes);
    return *out_ptr ? OCC_SUCCESS : OCC_ERROR_OUT_OF_MEMORY;
}

static occ_status_t cuda_free_dev(occ_device_handle device, void* ptr) {
    cuda_occ_device_t* d = (cuda_occ_device_t*)device;
    if (!d) return OCC_ERROR_INVALID_ARG;
    if (!ptr) return OCC_SUCCESS;
    if (d->is_hw) {
        cuda_ensure_ctx(d);
        if (g_cuda.cuMemHostAlloc && g_cuda.cuMemFreeHost) {
            return (g_cuda.cuMemFreeHost(ptr) == 0) ? OCC_SUCCESS : OCC_ERROR_INVALID_ARG;
        }
        return (g_cuda.cuMemFree((CUdeviceptr)(uintptr_t)ptr) == 0) ? OCC_SUCCESS : OCC_ERROR_INVALID_ARG;
    }
    free(ptr);
    return OCC_SUCCESS;
}

static occ_status_t cuda_memcpy_h2d(occ_stream_handle stream, void* dst, const void* src, size_t bytes) {
    cuda_occ_stream_t* s = (cuda_occ_stream_t*)stream;
    if (!s || (bytes > 0 && (!dst || !src))) return OCC_ERROR_INVALID_ARG;
    if (bytes == 0) return OCC_SUCCESS;
    if (s->dev && s->dev->is_hw) {
        cuda_ensure_ctx(s->dev);
        return (g_cuda.cuMemcpyHtoDAsync((CUdeviceptr)(uintptr_t)dst, src, bytes, s->stream) == 0)
            ? OCC_SUCCESS : OCC_ERROR_DEVICE_LOST;
    }
    memcpy(dst, src, bytes);
    return OCC_SUCCESS;
}

static occ_status_t cuda_memcpy_d2h(occ_stream_handle stream, void* dst, const void* src, size_t bytes) {
    cuda_occ_stream_t* s = (cuda_occ_stream_t*)stream;
    if (!s || (bytes > 0 && (!dst || !src))) return OCC_ERROR_INVALID_ARG;
    if (bytes == 0) return OCC_SUCCESS;
    if (s->dev && s->dev->is_hw) {
        cuda_ensure_ctx(s->dev);
        return (g_cuda.cuMemcpyDtoHAsync(dst, (CUdeviceptr)(uintptr_t)src, bytes, s->stream) == 0)
            ? OCC_SUCCESS : OCC_ERROR_DEVICE_LOST;
    }
    memcpy(dst, src, bytes);
    return OCC_SUCCESS;
}

static occ_status_t cuda_module_load(occ_device_handle device, const occ_payload_desc_t* payload,
                                     occ_module_handle* out_module) {
    cuda_occ_device_t* d = (cuda_occ_device_t*)device;
    cuda_occ_module_t* m;
    occ_status_t st;
    if (!d || !payload || !payload->format_tag || !out_module) return OCC_ERROR_INVALID_ARG;
    if (payload->p_next) {
        st = occ_plugin_validate_ext_chain(
            payload->p_next, g_supported_exts, sizeof(g_supported_exts) / sizeof(g_supported_exts[0]));
        if (st != OCC_SUCCESS) return st;
    }

    if (strcmp(payload->format_tag, "x.nvidia.ptx.v1") == 0) {
        m = (cuda_occ_module_t*)calloc(1, sizeof(*m));
        if (!m) return OCC_ERROR_OUT_OF_MEMORY;
        if (d->is_hw) {
            char* nterm = (char*)malloc(payload->size + 1);
            if (!nterm) { free(m); return OCC_ERROR_OUT_OF_MEMORY; }
            memcpy(nterm, payload->bytes, payload->size);
            nterm[payload->size] = '\0';
            cuda_ensure_ctx(d);
            if (g_cuda.cuModuleLoadData(&m->hw_mod, nterm) != 0) {
                free(nterm);
                free(m);
                return OCC_ERROR_INCOMPATIBLE_PAYLOAD;
            }
            free(nterm);
            m->is_hw = 1;
        } else {
            st = occ_mini_parse_ptx_envelope((const char*)payload->bytes, payload->size, &m->sim_mod);
            if (st != OCC_SUCCESS) { free(m); return st; }
        }
        *out_module = (occ_module_handle)m;
        return OCC_SUCCESS;
    }

    if (strcmp(payload->format_tag, "occ.ir.v1") == 0) {
        m = (cuda_occ_module_t*)calloc(1, sizeof(*m));
        if (!m) return OCC_ERROR_OUT_OF_MEMORY;
        st = occ_mini_ir_parse((const char*)payload->bytes, payload->size, &m->sim_mod);
        if (st != OCC_SUCCESS) { free(m); return st; }
        if (d->is_hw) {
            char* ptx = NULL;
            st = occ_mini_ir_emit_ptx30(&m->sim_mod, &ptx);
            if (st != OCC_SUCCESS || !ptx) { free(m); return st; }
            cuda_ensure_ctx(d);
            if (g_cuda.cuModuleLoadData(&m->hw_mod, ptx) != 0) {
                free(ptx);
                free(m);
                return OCC_ERROR_INCOMPATIBLE_PAYLOAD;
            }
            free(ptx);
            m->is_hw = 1;
        }
        *out_module = (occ_module_handle)m;
        return OCC_SUCCESS;
    }

    return OCC_ERROR_INCOMPATIBLE_PAYLOAD;
}

static void cuda_module_destroy(occ_module_handle module) {
    cuda_occ_module_t* m = (cuda_occ_module_t*)module;
    if (!m) return;
    if (m->is_hw && m->hw_mod) (void)g_cuda.cuModuleUnload(m->hw_mod);
    free(m);
}

static occ_status_t cuda_kernel_get(occ_module_handle module, const char* name, occ_kernel_handle* out_kernel) {
    cuda_occ_module_t* m = (cuda_occ_module_t*)module;
    cuda_occ_kernel_t* k;
    if (!m || !name || !out_kernel) return OCC_ERROR_INVALID_ARG;
    k = (cuda_occ_kernel_t*)calloc(1, sizeof(*k));
    if (!k) return OCC_ERROR_OUT_OF_MEMORY;
    if (m->is_hw) {
        if (g_cuda.cuModuleGetFunction(&k->hw_fn, m->hw_mod, name) != 0) {
            free(k);
            return OCC_ERROR_INVALID_ARG;
        }
        k->is_hw = 1;
    } else {
        const occ_mini_kernel_t* found = occ_mini_ir_find_kernel(&m->sim_mod, name);
        if (!found) { free(k); return OCC_ERROR_INVALID_ARG; }
        k->sim_kernel = *found;
    }
    *out_kernel = (occ_kernel_handle)k;
    return OCC_SUCCESS;
}

static void cuda_kernel_destroy(occ_kernel_handle kernel) {
    free(kernel);
}

static occ_status_t cuda_launch_kernel(occ_stream_handle stream, occ_kernel_handle kernel,
                                       occ_launch_config_t cfg, void** kernel_args, size_t arg_count) {
    cuda_occ_stream_t* s = (cuda_occ_stream_t*)stream;
    cuda_occ_kernel_t* k = (cuda_occ_kernel_t*)kernel;
    if (!s || !k) return OCC_ERROR_INVALID_ARG;
    if (cfg.p_next) {
        occ_status_t vst = occ_plugin_validate_ext_chain(
            cfg.p_next, g_supported_exts, sizeof(g_supported_exts) / sizeof(g_supported_exts[0]));
        if (vst != OCC_SUCCESS) return vst;
    }
    if (k->is_hw) {
        cuda_ensure_ctx(s->dev);
        return (g_cuda.cuLaunchKernel(k->hw_fn,
                                      cfg.grid_x, cfg.grid_y, cfg.grid_z,
                                      cfg.block_x, cfg.block_y, cfg.block_z,
                                      cfg.shared_mem_bytes, s->stream,
                                      kernel_args, NULL) == 0)
            ? OCC_SUCCESS : OCC_ERROR_DEVICE_LOST;
    }
    return occ_mini_ir_execute(&k->sim_kernel, cfg, kernel_args, arg_count);
}

static uint32_t cuda_device_count(void) {
    return g_cuda.active ? (uint32_t)g_cuda.device_count : 1u;
}

static occ_plugin_vtable_t g_cuda_vtable = {
    OCC_PLUGIN_ABI_VERSION,
    "x-nvidia-cuda/1.0-sim",
    cuda_query_extension,
    cuda_get_proc_address,
    cuda_acquire_table,
    cuda_device_create,
    cuda_device_destroy,
    cuda_stream_create,
    cuda_stream_sync,
    cuda_stream_destroy,
    cuda_malloc_dev,
    cuda_free_dev,
    cuda_memcpy_h2d,
    cuda_memcpy_d2h,
    cuda_module_load,
    cuda_kernel_get,
    cuda_launch_kernel,
    cuda_module_destroy,
    cuda_kernel_destroy,
    cuda_device_count
};

OCC_PLUGIN_EXPORT occ_status_t occ_plugin_bind(uint32_t host_abi_version,
                                               const occ_ext_header_t* p_next,
                                               const occ_plugin_vtable_t** out_vtable) {
    if (!out_vtable || host_abi_version != OCC_PLUGIN_ABI_VERSION) {
        return OCC_ERROR_INVALID_ARG;
    }
    if (p_next) {
        occ_status_t vst = occ_plugin_validate_ext_chain(
            p_next, g_supported_exts, sizeof(g_supported_exts) / sizeof(g_supported_exts[0]));
        if (vst != OCC_SUCCESS) return vst;
    }
    cuda_probe_driver();
    g_cuda_vtable.implementation_tag = g_cuda.active
        ? "x-nvidia-cuda/1.0-driver"
        : "x-nvidia-cuda/1.0-sim";
    *out_vtable = &g_cuda_vtable;
    return OCC_SUCCESS;
}
