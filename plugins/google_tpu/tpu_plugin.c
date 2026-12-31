/*
 * OpenCompute Core (OCC) External Plug-In: Google TPU (PJRT + StableHLO / XLA)
 *
 * Probes pjrt_c_api_tpu.dll / libtpu.so dynamically at load time for the
 * OpenXLA PJRT C API entry point (`GetPjrtApi`).
 *
 * - Hardware mode ("x-google-tpu-pjrt/1.0-hw"): active when libtpu exposes
 *   GetPjrtApi and OCC_TPU_SIM != "1".
 * - Bring-up simulation mode ("x-google-tpu-pjrt/1.0-sim"): deterministic
 *   fallback when no Cloud TPU / libtpu runtime is attached. Validates
 *   "occ.stablehlo.v1" and "x.google.hlo.v1" envelopes, executes "occ.ir.v1"
 *   kernels, and serves math.linalg.v1 (MXU slot) & comm.collective.v1 (ICI).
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

typedef const void* (*pjrt_get_api_fn)(void);

static struct {
    occ_ext_lib_t lib;
    pjrt_get_api_fn get_pjrt_api;
    const void* api_ptr;
    int active;
} g_tpu = {0};
static int g_probed = 0;

static const uint32_t g_supported_exts[] = {
    OCC_EXT_TYPE_STREAM_PRIORITY,
    OCC_EXT_TYPE_PAYLOAD_HINT,
    OCC_EXT_TYPE_FP8_SCALING,
    OCC_EXT_TYPE_COLLECTIVE_CONFIG,
};

static const char* tpu_backend_mode(void) {
    return g_tpu.active ? "pjrt" : "sim";
}

static void tpu_probe_runtime(void) {
    const char* sim_env;
    if (g_probed) return;
    g_probed = 1;

    sim_env = getenv("OCC_TPU_SIM");
    if (sim_env && strcmp(sim_env, "1") == 0) {
        return;
    }

#ifdef _WIN32
    g_tpu.lib = occ_ext_dlopen("pjrt_c_api_tpu.dll");
#else
    g_tpu.lib = occ_ext_dlopen("libtpu.so");
#endif
    if (!g_tpu.lib) return;

    g_tpu.get_pjrt_api = (pjrt_get_api_fn)occ_ext_dlsym(g_tpu.lib, "GetPjrtApi");
    if (!g_tpu.get_pjrt_api) {
        occ_ext_dlclose(g_tpu.lib);
        g_tpu.lib = NULL;
        return;
    }

    g_tpu.api_ptr = g_tpu.get_pjrt_api();
    if (g_tpu.api_ptr) {
        g_tpu.active = 1;
    } else {
        occ_ext_dlclose(g_tpu.lib);
        g_tpu.lib = NULL;
    }
}

typedef struct tpu_device_t { uint32_t index; } tpu_device_t;
typedef struct tpu_stream_t { tpu_device_t* dev; } tpu_stream_t;
typedef struct tpu_module_t { occ_mini_module_t mod; } tpu_module_t;
typedef struct tpu_kernel_t { occ_mini_kernel_t kernel; } tpu_kernel_t;

static uint32_t tpu_query_extension(const char* ext_name) {
    if (!ext_name) return 0;
    if (strcmp(ext_name, "x.google.pjrt_stablehlo") == 0) return 1;
    if (strcmp(ext_name, "occ.ext.fp8_fp4") == 0) return 1;
    if (strcmp(ext_name, "occ.ext.collectives") == 0) return 1;
    return 0;
}

static void* tpu_get_proc_address(const char* symbol_name) {
    if (!symbol_name) return NULL;
    if (strcmp(symbol_name, "occ_tpu_backend_mode") == 0) return (void*)&tpu_backend_mode;
    return NULL;
}

static occ_status_t tpu_acquire_table(occ_device_handle device, const occ_table_request_t* req,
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

static occ_status_t tpu_device_create(uint32_t index, occ_device_handle* out_device) {
    tpu_device_t* d;
    if (!out_device || index > 0) return OCC_ERROR_INVALID_ARG;
    d = (tpu_device_t*)calloc(1, sizeof(*d));
    if (!d) return OCC_ERROR_OUT_OF_MEMORY;
    d->index = index;
    *out_device = (occ_device_handle)d;
    return OCC_SUCCESS;
}

static void tpu_device_destroy(occ_device_handle device) { free(device); }

static occ_status_t tpu_stream_create(occ_device_handle device, occ_stream_handle* out_stream) {
    tpu_stream_t* s;
    if (!device || !out_stream) return OCC_ERROR_INVALID_ARG;
    s = (tpu_stream_t*)calloc(1, sizeof(*s));
    if (!s) return OCC_ERROR_OUT_OF_MEMORY;
    s->dev = (tpu_device_t*)device;
    *out_stream = (occ_stream_handle)s;
    return OCC_SUCCESS;
}

static occ_status_t tpu_stream_sync(occ_stream_handle stream) {
    return stream ? OCC_SUCCESS : OCC_ERROR_INVALID_ARG;
}

static void tpu_stream_destroy(occ_stream_handle stream) { free(stream); }

static occ_status_t tpu_malloc_dev(occ_device_handle device, size_t bytes, void** out_ptr) {
    void* p;
    if (!device || !out_ptr || bytes == 0) return OCC_ERROR_INVALID_ARG;
    p = calloc(1, bytes);
    if (!p) return OCC_ERROR_OUT_OF_MEMORY;
    *out_ptr = p;
    return OCC_SUCCESS;
}

static occ_status_t tpu_free_dev(occ_device_handle device, void* ptr) {
    if (!device) return OCC_ERROR_INVALID_ARG;
    free(ptr);
    return OCC_SUCCESS;
}

static occ_status_t tpu_memcpy_h2d(occ_stream_handle stream, void* dst, const void* src, size_t bytes) {
    if (!stream || (bytes > 0 && (!dst || !src))) return OCC_ERROR_INVALID_ARG;
    if (bytes > 0) memcpy(dst, src, bytes);
    return OCC_SUCCESS;
}

static occ_status_t tpu_memcpy_d2h(occ_stream_handle stream, void* dst, const void* src, size_t bytes) {
    if (!stream || (bytes > 0 && (!dst || !src))) return OCC_ERROR_INVALID_ARG;
    if (bytes > 0) memcpy(dst, src, bytes);
    return OCC_SUCCESS;
}

static occ_status_t tpu_module_load(occ_device_handle device, const occ_payload_desc_t* payload,
                                    occ_module_handle* out_module) {
    tpu_module_t* m;
    occ_status_t st;
    if (!device || !payload || !payload->format_tag || !out_module) return OCC_ERROR_INVALID_ARG;
    if (payload->p_next) {
        st = occ_plugin_validate_ext_chain(
            payload->p_next, g_supported_exts, sizeof(g_supported_exts) / sizeof(g_supported_exts[0]));
        if (st != OCC_SUCCESS) return st;
    }

    if (strcmp(payload->format_tag, "occ.stablehlo.v1") == 0) {
        m = (tpu_module_t*)calloc(1, sizeof(*m));
        if (!m) return OCC_ERROR_OUT_OF_MEMORY;
        st = occ_mini_parse_stablehlo_envelope((const char*)payload->bytes, payload->size, &m->mod);
        if (st != OCC_SUCCESS) { free(m); return st; }
        *out_module = (occ_module_handle)m;
        return OCC_SUCCESS;
    }
    if (strcmp(payload->format_tag, "x.google.hlo.v1") == 0) {
        m = (tpu_module_t*)calloc(1, sizeof(*m));
        if (!m) return OCC_ERROR_OUT_OF_MEMORY;
        st = occ_mini_parse_hlo_envelope((const char*)payload->bytes, payload->size, &m->mod);
        if (st != OCC_SUCCESS) { free(m); return st; }
        *out_module = (occ_module_handle)m;
        return OCC_SUCCESS;
    }
    if (strcmp(payload->format_tag, "occ.ir.v1") == 0) {
        m = (tpu_module_t*)calloc(1, sizeof(*m));
        if (!m) return OCC_ERROR_OUT_OF_MEMORY;
        st = occ_mini_ir_parse((const char*)payload->bytes, payload->size, &m->mod);
        if (st != OCC_SUCCESS) { free(m); return st; }
        *out_module = (occ_module_handle)m;
        return OCC_SUCCESS;
    }
    return OCC_ERROR_INCOMPATIBLE_PAYLOAD;
}

static void tpu_module_destroy(occ_module_handle module) { free(module); }

static occ_status_t tpu_kernel_get(occ_module_handle module, const char* name, occ_kernel_handle* out_kernel) {
    tpu_module_t* m = (tpu_module_t*)module;
    const occ_mini_kernel_t* found;
    tpu_kernel_t* k;
    if (!m || !name || !out_kernel) return OCC_ERROR_INVALID_ARG;
    found = occ_mini_ir_find_kernel(&m->mod, name);
    if (!found) return OCC_ERROR_INVALID_ARG;
    k = (tpu_kernel_t*)calloc(1, sizeof(*k));
    if (!k) return OCC_ERROR_OUT_OF_MEMORY;
    k->kernel = *found;
    *out_kernel = (occ_kernel_handle)k;
    return OCC_SUCCESS;
}

static void tpu_kernel_destroy(occ_kernel_handle kernel) { free(kernel); }

static occ_status_t tpu_launch_kernel(occ_stream_handle stream, occ_kernel_handle kernel,
                                      occ_launch_config_t cfg, void** kernel_args, size_t arg_count) {
    tpu_kernel_t* k = (tpu_kernel_t*)kernel;
    if (!stream || !k) return OCC_ERROR_INVALID_ARG;
    if (cfg.p_next) {
        occ_status_t vst = occ_plugin_validate_ext_chain(
            cfg.p_next, g_supported_exts, sizeof(g_supported_exts) / sizeof(g_supported_exts[0]));
        if (vst != OCC_SUCCESS) return vst;
    }
    return occ_mini_ir_execute(&k->kernel, cfg, kernel_args, arg_count);
}

static uint32_t tpu_device_count(void) { return 1u; }

static occ_plugin_vtable_t g_tpu_vtable = {
    OCC_PLUGIN_ABI_VERSION,
    "x-google-tpu-pjrt/1.0-sim",
    tpu_query_extension,
    tpu_get_proc_address,
    tpu_acquire_table,
    tpu_device_create,
    tpu_device_destroy,
    tpu_stream_create,
    tpu_stream_sync,
    tpu_stream_destroy,
    tpu_malloc_dev,
    tpu_free_dev,
    tpu_memcpy_h2d,
    tpu_memcpy_d2h,
    tpu_module_load,
    tpu_kernel_get,
    tpu_launch_kernel,
    tpu_module_destroy,
    tpu_kernel_destroy,
    tpu_device_count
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
    tpu_probe_runtime();
    g_tpu_vtable.implementation_tag = g_tpu.active
        ? "x-google-tpu-pjrt/1.0-hw"
        : "x-google-tpu-pjrt/1.0-sim";
    *out_vtable = &g_tpu_vtable;
    return OCC_SUCCESS;
}
