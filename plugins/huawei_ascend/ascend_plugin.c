/*
 * OpenCompute Core (OCC) External Plug-In: Huawei Ascend (CANN / AscendCL + HCCL)
 *
 * Probes ascendcl.dll / libascendcl.so dynamically at load time with zero
 * compile-time dependency on the Huawei CANN SDK.
 *
 * - Hardware mode ("x-huawei-ascend-cann/1.0-hw"): active when AscendCL loads,
 *   aclInit(NULL) succeeds, aclrtGetDeviceCount() >= 1, and OCC_ASCEND_SIM != "1".
 * - Bring-up simulation mode ("x-huawei-ascend-cann/1.0-sim"): deterministic
 *   fallback when no Ascend NPU / CANN runtime is attached. Validates
 *   "x.huawei.ascend_c.v1" and "x.huawei.ascend_om.v1" envelopes, executes
 *   "occ.ir.v1" kernels, and serves math.linalg.v1 (Cube/aclnn) &
 *   comm.collective.v1 (HCCL AllReduce).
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

typedef int aclError;
typedef void* aclrtStream;

static struct {
    occ_ext_lib_t lib;
    int active;
    uint32_t device_count;
    aclError (*aclInit)(const char* configPath);
    aclError (*aclrtGetDeviceCount)(uint32_t* count);
    aclError (*aclrtSetDevice)(int32_t deviceId);
    aclError (*aclrtCreateStream)(aclrtStream* stream);
    aclError (*aclrtSynchronizeStream)(aclrtStream stream);
    aclError (*aclrtDestroyStream)(aclrtStream stream);
    aclError (*aclrtMalloc)(void** devPtr, size_t size, int policy);
    aclError (*aclrtFree)(void* devPtr);
    aclError (*aclrtMemcpyAsync)(void* dst, size_t destMax, const void* src, size_t count, int kind, aclrtStream stream);
} g_ascend = {0};
static int g_probed = 0;

static const uint32_t g_supported_exts[] = {
    OCC_EXT_TYPE_STREAM_PRIORITY,
    OCC_EXT_TYPE_PAYLOAD_HINT,
    OCC_EXT_TYPE_FP8_SCALING,
    OCC_EXT_TYPE_ASYNC_DMA,
    OCC_EXT_TYPE_COLLECTIVE_CONFIG,
};

static const char* ascend_backend_mode(void) {
    return g_ascend.active ? "cann-acl" : "sim";
}

static void ascend_probe_runtime(void) {
    const char* sim_env;
    uint32_t count = 0;
    if (g_probed) return;
    g_probed = 1;

    sim_env = getenv("OCC_ASCEND_SIM");
    if (sim_env && strcmp(sim_env, "1") == 0) {
        return;
    }

#ifdef _WIN32
    g_ascend.lib = occ_ext_dlopen("ascendcl.dll");
#else
    g_ascend.lib = occ_ext_dlopen("libascendcl.so");
#endif
    if (!g_ascend.lib) return;

    g_ascend.aclInit                = (aclError (*)(const char*))occ_ext_dlsym(g_ascend.lib, "aclInit");
    g_ascend.aclrtGetDeviceCount    = (aclError (*)(uint32_t*))occ_ext_dlsym(g_ascend.lib, "aclrtGetDeviceCount");
    g_ascend.aclrtSetDevice         = (aclError (*)(int32_t))occ_ext_dlsym(g_ascend.lib, "aclrtSetDevice");
    g_ascend.aclrtCreateStream      = (aclError (*)(aclrtStream*))occ_ext_dlsym(g_ascend.lib, "aclrtCreateStream");
    g_ascend.aclrtSynchronizeStream = (aclError (*)(aclrtStream))occ_ext_dlsym(g_ascend.lib, "aclrtSynchronizeStream");
    g_ascend.aclrtDestroyStream     = (aclError (*)(aclrtStream))occ_ext_dlsym(g_ascend.lib, "aclrtDestroyStream");
    g_ascend.aclrtMalloc            = (aclError (*)(void**, size_t, int))occ_ext_dlsym(g_ascend.lib, "aclrtMalloc");
    g_ascend.aclrtFree              = (aclError (*)(void*))occ_ext_dlsym(g_ascend.lib, "aclrtFree");
    g_ascend.aclrtMemcpyAsync       = (aclError (*)(void*, size_t, const void*, size_t, int, aclrtStream))occ_ext_dlsym(g_ascend.lib, "aclrtMemcpyAsync");

    if (!g_ascend.aclInit || !g_ascend.aclrtGetDeviceCount || !g_ascend.aclrtSetDevice ||
        !g_ascend.aclrtCreateStream || !g_ascend.aclrtSynchronizeStream ||
        !g_ascend.aclrtDestroyStream || !g_ascend.aclrtMalloc ||
        !g_ascend.aclrtFree || !g_ascend.aclrtMemcpyAsync) {
        occ_ext_dlclose(g_ascend.lib);
        g_ascend.lib = NULL;
        return;
    }

    if (g_ascend.aclInit(NULL) == 0 && g_ascend.aclrtGetDeviceCount(&count) == 0 && count >= 1) {
        g_ascend.active = 1;
        g_ascend.device_count = count;
    } else {
        occ_ext_dlclose(g_ascend.lib);
        g_ascend.lib = NULL;
    }
}

typedef struct ascend_device_t { uint32_t index; int is_hw; } ascend_device_t;
typedef struct ascend_stream_t { ascend_device_t* dev; aclrtStream hw_stream; } ascend_stream_t;
typedef struct ascend_module_t { occ_mini_module_t mod; } ascend_module_t;
typedef struct ascend_kernel_t { occ_mini_kernel_t kernel; } ascend_kernel_t;

static uint32_t ascend_query_extension(const char* ext_name) {
    if (!ext_name) return 0;
    if (strcmp(ext_name, "x.huawei.cann_acl") == 0) return 1;
    if (strcmp(ext_name, "occ.ext.fp8_fp4") == 0) return 1;
    if (strcmp(ext_name, "occ.ext.async_dma") == 0) return 1;
    if (strcmp(ext_name, "occ.ext.collectives") == 0) return 1;
    return 0;
}

static void* ascend_get_proc_address(const char* symbol_name) {
    if (!symbol_name) return NULL;
    if (strcmp(symbol_name, "occ_ascend_backend_mode") == 0) return (void*)&ascend_backend_mode;
    return NULL;
}

static occ_status_t ascend_acquire_table(occ_device_handle device, const occ_table_request_t* req,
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

static occ_status_t ascend_device_create(uint32_t index, occ_device_handle* out_device) {
    ascend_device_t* d;
    uint32_t max_dev = g_ascend.active ? g_ascend.device_count : 1u;
    if (!out_device || index >= max_dev) return OCC_ERROR_INVALID_ARG;
    d = (ascend_device_t*)calloc(1, sizeof(*d));
    if (!d) return OCC_ERROR_OUT_OF_MEMORY;
    d->index = index;
    if (g_ascend.active) {
        if (g_ascend.aclrtSetDevice((int32_t)index) != 0) {
            free(d);
            return OCC_ERROR_DEVICE_LOST;
        }
        d->is_hw = 1;
    }
    *out_device = (occ_device_handle)d;
    return OCC_SUCCESS;
}

static void ascend_device_destroy(occ_device_handle device) { free(device); }

static occ_status_t ascend_stream_create(occ_device_handle device, occ_stream_handle* out_stream) {
    ascend_device_t* d = (ascend_device_t*)device;
    ascend_stream_t* s;
    if (!d || !out_stream) return OCC_ERROR_INVALID_ARG;
    s = (ascend_stream_t*)calloc(1, sizeof(*s));
    if (!s) return OCC_ERROR_OUT_OF_MEMORY;
    s->dev = d;
    if (d->is_hw && g_ascend.aclrtCreateStream(&s->hw_stream) != 0) {
        free(s);
        return OCC_ERROR_DEVICE_LOST;
    }
    *out_stream = (occ_stream_handle)s;
    return OCC_SUCCESS;
}

static occ_status_t ascend_stream_sync(occ_stream_handle stream) {
    ascend_stream_t* s = (ascend_stream_t*)stream;
    if (!s) return OCC_ERROR_INVALID_ARG;
    if (s->dev && s->dev->is_hw) {
        return (g_ascend.aclrtSynchronizeStream(s->hw_stream) == 0) ? OCC_SUCCESS : OCC_ERROR_DEVICE_LOST;
    }
    return OCC_SUCCESS;
}

static void ascend_stream_destroy(occ_stream_handle stream) {
    ascend_stream_t* s = (ascend_stream_t*)stream;
    if (!s) return;
    if (s->dev && s->dev->is_hw && s->hw_stream) (void)g_ascend.aclrtDestroyStream(s->hw_stream);
    free(s);
}

static occ_status_t ascend_malloc_dev(occ_device_handle device, size_t bytes, void** out_ptr) {
    ascend_device_t* d = (ascend_device_t*)device;
    if (!d || !out_ptr || bytes == 0) return OCC_ERROR_INVALID_ARG;
    if (d->is_hw) {
        void* p = NULL;
        if (g_ascend.aclrtMalloc(&p, bytes, 0 /* ACL_MEM_MALLOC_HUGE_FIRST */) != 0) {
            return OCC_ERROR_OUT_OF_MEMORY;
        }
        *out_ptr = p;
        return OCC_SUCCESS;
    }
    *out_ptr = calloc(1, bytes);
    return *out_ptr ? OCC_SUCCESS : OCC_ERROR_OUT_OF_MEMORY;
}

static occ_status_t ascend_free_dev(occ_device_handle device, void* ptr) {
    ascend_device_t* d = (ascend_device_t*)device;
    if (!d) return OCC_ERROR_INVALID_ARG;
    if (!ptr) return OCC_SUCCESS;
    if (d->is_hw) {
        return (g_ascend.aclrtFree(ptr) == 0) ? OCC_SUCCESS : OCC_ERROR_INVALID_ARG;
    }
    free(ptr);
    return OCC_SUCCESS;
}

static occ_status_t ascend_memcpy_h2d(occ_stream_handle stream, void* dst, const void* src, size_t bytes) {
    ascend_stream_t* s = (ascend_stream_t*)stream;
    if (!s || (bytes > 0 && (!dst || !src))) return OCC_ERROR_INVALID_ARG;
    if (bytes == 0) return OCC_SUCCESS;
    if (s->dev && s->dev->is_hw) {
        /* 1 = ACL_MEMCPY_HOST_TO_DEVICE */
        return (g_ascend.aclrtMemcpyAsync(dst, bytes, src, bytes, 1, s->hw_stream) == 0)
            ? OCC_SUCCESS : OCC_ERROR_DEVICE_LOST;
    }
    memcpy(dst, src, bytes);
    return OCC_SUCCESS;
}

static occ_status_t ascend_memcpy_d2h(occ_stream_handle stream, void* dst, const void* src, size_t bytes) {
    ascend_stream_t* s = (ascend_stream_t*)stream;
    if (!s || (bytes > 0 && (!dst || !src))) return OCC_ERROR_INVALID_ARG;
    if (bytes == 0) return OCC_SUCCESS;
    if (s->dev && s->dev->is_hw) {
        /* 2 = ACL_MEMCPY_DEVICE_TO_HOST */
        return (g_ascend.aclrtMemcpyAsync(dst, bytes, src, bytes, 2, s->hw_stream) == 0)
            ? OCC_SUCCESS : OCC_ERROR_DEVICE_LOST;
    }
    memcpy(dst, src, bytes);
    return OCC_SUCCESS;
}

static occ_status_t ascend_module_load(occ_device_handle device, const occ_payload_desc_t* payload,
                                       occ_module_handle* out_module) {
    ascend_module_t* m;
    occ_status_t st;
    if (!device || !payload || !payload->format_tag || !out_module) return OCC_ERROR_INVALID_ARG;
    if (payload->p_next) {
        st = occ_plugin_validate_ext_chain(
            payload->p_next, g_supported_exts, sizeof(g_supported_exts) / sizeof(g_supported_exts[0]));
        if (st != OCC_SUCCESS) return st;
    }

    if (strcmp(payload->format_tag, "x.huawei.ascend_c.v1") == 0) {
        m = (ascend_module_t*)calloc(1, sizeof(*m));
        if (!m) return OCC_ERROR_OUT_OF_MEMORY;
        st = occ_mini_parse_ascend_c_envelope((const char*)payload->bytes, payload->size, &m->mod);
        if (st != OCC_SUCCESS) { free(m); return st; }
        *out_module = (occ_module_handle)m;
        return OCC_SUCCESS;
    }
    if (strcmp(payload->format_tag, "x.huawei.ascend_om.v1") == 0) {
        m = (ascend_module_t*)calloc(1, sizeof(*m));
        if (!m) return OCC_ERROR_OUT_OF_MEMORY;
        st = occ_mini_parse_ascend_om_envelope((const char*)payload->bytes, payload->size, &m->mod);
        if (st != OCC_SUCCESS) { free(m); return st; }
        *out_module = (occ_module_handle)m;
        return OCC_SUCCESS;
    }
    if (strcmp(payload->format_tag, "occ.ir.v1") == 0) {
        m = (ascend_module_t*)calloc(1, sizeof(*m));
        if (!m) return OCC_ERROR_OUT_OF_MEMORY;
        st = occ_mini_ir_parse((const char*)payload->bytes, payload->size, &m->mod);
        if (st != OCC_SUCCESS) { free(m); return st; }
        *out_module = (occ_module_handle)m;
        return OCC_SUCCESS;
    }
    return OCC_ERROR_INCOMPATIBLE_PAYLOAD;
}

static void ascend_module_destroy(occ_module_handle module) { free(module); }

static occ_status_t ascend_kernel_get(occ_module_handle module, const char* name, occ_kernel_handle* out_kernel) {
    ascend_module_t* m = (ascend_module_t*)module;
    const occ_mini_kernel_t* found;
    ascend_kernel_t* k;
    if (!m || !name || !out_kernel) return OCC_ERROR_INVALID_ARG;
    found = occ_mini_ir_find_kernel(&m->mod, name);
    if (!found) return OCC_ERROR_INVALID_ARG;
    k = (ascend_kernel_t*)calloc(1, sizeof(*k));
    if (!k) return OCC_ERROR_OUT_OF_MEMORY;
    k->kernel = *found;
    *out_kernel = (occ_kernel_handle)k;
    return OCC_SUCCESS;
}

static void ascend_kernel_destroy(occ_kernel_handle kernel) { free(kernel); }

static occ_status_t ascend_launch_kernel(occ_stream_handle stream, occ_kernel_handle kernel,
                                         occ_launch_config_t cfg, void** kernel_args, size_t arg_count) {
    ascend_kernel_t* k = (ascend_kernel_t*)kernel;
    if (!stream || !k) return OCC_ERROR_INVALID_ARG;
    if (cfg.p_next) {
        occ_status_t vst = occ_plugin_validate_ext_chain(
            cfg.p_next, g_supported_exts, sizeof(g_supported_exts) / sizeof(g_supported_exts[0]));
        if (vst != OCC_SUCCESS) return vst;
    }
    return occ_mini_ir_execute(&k->kernel, cfg, kernel_args, arg_count);
}

static uint32_t ascend_device_count(void) {
    return g_ascend.active ? g_ascend.device_count : 1u;
}

static occ_plugin_vtable_t g_ascend_vtable = {
    OCC_PLUGIN_ABI_VERSION,
    "x-huawei-ascend-cann/1.0-sim",
    ascend_query_extension,
    ascend_get_proc_address,
    ascend_acquire_table,
    ascend_device_create,
    ascend_device_destroy,
    ascend_stream_create,
    ascend_stream_sync,
    ascend_stream_destroy,
    ascend_malloc_dev,
    ascend_free_dev,
    ascend_memcpy_h2d,
    ascend_memcpy_d2h,
    ascend_module_load,
    ascend_kernel_get,
    ascend_launch_kernel,
    ascend_module_destroy,
    ascend_kernel_destroy,
    ascend_device_count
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
    ascend_probe_runtime();
    g_ascend_vtable.implementation_tag = g_ascend.active
        ? "x-huawei-ascend-cann/1.0-hw"
        : "x-huawei-ascend-cann/1.0-sim";
    *out_vtable = &g_ascend_vtable;
    return OCC_SUCCESS;
}
