# occ-accelerator-plugins

Standalone external plug-in repository for **OpenCompute Core (OCC) v1.0** demonstrating zero-vendor-list ICD discovery across three accelerator ecosystems:

| Plug-In | `provider_id` | Dynamic Runtime Probe | Native `payload_formats` | Extensions |
| --- | --- | --- | --- | --- |
| **NVIDIA CUDA** | `x.nvidia.cuda` | `nvcuda.dll` / `libcuda.so.1` | `x.nvidia.ptx.v1`, `occ.ir.v1` | `x.nvidia.cuda_ptx`, `occ.ext.fp8_fp4`, `occ.ext.async_dma`, `occ.ext.collectives` |
| **Google TPU** | `x.google.tpu` | `pjrt_c_api_tpu.dll` / `libtpu.so` (`GetPjrtApi`) | `occ.stablehlo.v1`, `x.google.hlo.v1`, `occ.ir.v1` | `x.google.pjrt_stablehlo`, `occ.ext.fp8_fp4`, `occ.ext.collectives` |
| **Huawei Ascend** | `x.huawei.ascend` | `ascendcl.dll` / `libascendcl.so` | `x.huawei.ascend_c.v1`, `x.huawei.ascend_om.v1`, `occ.ir.v1` | `x.huawei.cann_acl`, `occ.ext.fp8_fp4`, `occ.ext.async_dma`, `occ.ext.collectives` |

All three plug-ins build independently against the frozen OCC v1.0 C headers vendored in `third_party/occ/include/occ/`, export only `occ_plugin_bind`, and load into an **unmodified** `opencompute-core` runtime via `OCC_MANIFEST_DIRS`.

---

## Hardware vs. Bring-Up Simulation Mode

Each plug-in probes its vendor runtime dynamically at load time (`LoadLibraryA` / `dlopen`) with zero compile-time vendor SDK dependencies:

- **Hardware / Driver Mode** (reported via `implementation_tag`):
  - `x-nvidia-cuda/1.0-driver` — when CUDA Driver API loads and reports ≥ 1 GPU (accepts both native `"x.nvidia.ptx.v1"` and on-the-fly `"occ.ir.v1" → PTX 3.0 (sm_30)` JIT lowering; tested on real NVIDIA Quadro K2100M CC 3.0 with UVA-mapped `cuMemHostAlloc` for zero-copy DLPack safety)
  - `x-google-tpu-pjrt/1.0-hw` — when `libtpu.so` / `pjrt_c_api_tpu.dll` exposes `GetPjrtApi`
  - `x-huawei-ascend-cann/1.0-hw` — when AscendCL initializes and reports ≥ 1 NPU
- **Bring-Up Simulation Mode** (transparent fallback when hardware/drivers are absent, or forced via `OCC_CUDA_SIM=1`, `OCC_TPU_SIM=1`, `OCC_ASCEND_SIM=1`):
  - `x-nvidia-cuda/1.0-sim`
  - `x-google-tpu-pjrt/1.0-sim`
  - `x-huawei-ascend-cann/1.0-sim`
  - Validates native payload envelopes (`x.nvidia.ptx.v1`, `occ.stablehlo.v1`, `x.google.hlo.v1`, `x.huawei.ascend_c.v1`, `x.huawei.ascend_om.v1`), routes multi-payload bundles, serves `math.linalg.v1` and `comm.collective.v1`, and executes kernels deterministically on CPU for portability & conformance testing.

---

## Build

### Windows (PowerShell + MSVC)

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

### Linux / macOS

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

*(Override the vendored headers with `-DOCC_INCLUDE_DIR=/path/to/opencompute-core/include` if desired.)*

Artifacts produced under `build/bin/Release/` (Windows) or `build/bin/` (POSIX):
- `occ_plugin_cuda.dll` / `libocc_plugin_cuda.so`
- `occ_plugin_tpu.dll` / `libocc_plugin_tpu.so`
- `occ_plugin_ascend.dll` / `libocc_plugin_ascend.so`
- `manifests/{cuda,tpu,ascend}.json` — JSON Schema 1.0.0 compliant provider manifests

---

## Run the Example Scenarios

Ensure the sibling `../opencompute-core` repo is built (or set `OCC_LIB_PATH`), then run:

```powershell
python examples/scenario_1_cuda_ptx.py
python examples/scenario_2_google_tpu_stablehlo.py
python examples/scenario_3_huawei_ascend_cann.py
python examples/scenario_4_cross_vendor_matrix.py
```

1. **`scenario_1_cuda_ptx.py`** — Routes `[x.nvidia.ptx.v1, occ.ir.v1]`, executes `fma` with zero-copy DLPack readback, and calls `math.linalg.v1` (`gemm_f32`, cuBLAS slot).
2. **`scenario_2_google_tpu_stablehlo.py`** — Routes `[occ.stablehlo.v1, occ.ir.v1]`, executes `fma`, calls `math.linalg.v1` (MXU slot) and `comm.collective.v1` (ICI AllReduce, 8 ranks).
3. **`scenario_3_huawei_ascend_cann.py`** — Routes `[x.huawei.ascend_c.v1, occ.ir.v1]`, executes `fma`, calls `math.linalg.v1` (Cube/aclnn slot) and `comm.collective.v1` (HCCL AllReduce, 4 ranks).
4. **`scenario_4_cross_vendor_matrix.py`** — Sends a single 4-payload bundle (`[PTX, StableHLO, Ascend C, occ.ir.v1]`) and runs `vec_add` + `fma` across all 5 backends (`x.nvidia.cuda`, `x.google.tpu`, `x.huawei.ascend`, `occ.ref_cpu`, `occ.portable_ir`).

---

## Run Tests

```powershell
python -m pytest tests/test_accelerator_plugins.py -v
```

*(If running under pytest 9+ with an older globally installed `pytest-asyncio` plugin, pass `-p no:asyncio`.)*

Validates all 3 generated manifests against `opencompute-core/schemas/provider-manifest.schema.json`, deterministic bundle selection across all 5 backends, invalid-envelope rejection (`OCC_ERROR_INCOMPATIBLE_PAYLOAD`), extension queries, library tables, and numerical parity (`<= 1e-5`).

## License

Apache License 2.0 — see [LICENSE](LICENSE).
