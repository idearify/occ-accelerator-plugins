cmake_minimum_required(VERSION 3.16)
project(occ_accelerator_plugins VERSION 1.0.0 LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

set(OCC_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/occ/include"
    CACHE PATH "Path to OpenCompute Core (OCC) include directory containing occ/occ.h")

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

if(MSVC)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
    add_compile_options(/W3)
else()
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# ---------------------------------------------------------------------------
# 1. NVIDIA CUDA Plug-In (x.nvidia.cuda)
# ---------------------------------------------------------------------------
add_library(occ_plugin_cuda SHARED
    plugins/cuda/cuda_plugin.c
    common/occ_mini_ir.c
)
target_include_directories(occ_plugin_cuda PRIVATE
    "${OCC_INCLUDE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/common"
)
if(UNIX)
    target_link_libraries(occ_plugin_cuda PRIVATE dl)
endif()

# ---------------------------------------------------------------------------
# 2. Google TPU Plug-In (x.google.tpu)
# ---------------------------------------------------------------------------
add_library(occ_plugin_tpu SHARED
    plugins/google_tpu/tpu_plugin.c
    common/occ_mini_ir.c
)
target_include_directories(occ_plugin_tpu PRIVATE
    "${OCC_INCLUDE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/common"
)
if(UNIX)
    target_link_libraries(occ_plugin_tpu PRIVATE dl)
endif()

# ---------------------------------------------------------------------------
# 3. Huawei Ascend Plug-In (x.huawei.ascend)
# ---------------------------------------------------------------------------
add_library(occ_plugin_ascend SHARED
    plugins/huawei_ascend/ascend_plugin.c
    common/occ_mini_ir.c
)
target_include_directories(occ_plugin_ascend PRIVATE
    "${OCC_INCLUDE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/common"
)
if(UNIX)
    target_link_libraries(occ_plugin_ascend PRIVATE dl)
endif()

# ---------------------------------------------------------------------------
# Generate schema-compliant JSON manifests with exact binary paths
# ---------------------------------------------------------------------------
file(GENERATE
    OUTPUT "$<TARGET_FILE_DIR:occ_plugin_cuda>/manifests/cuda.json"
    CONTENT "{\n  \"schema_version\": \"1.0.0\",\n  \"provider_id\": \"x.nvidia.cuda\",\n  \"display_name\": \"NVIDIA CUDA Plug-In (Driver API + PTX)\",\n  \"abi_version\": 1,\n  \"library_path\": \"$<TARGET_FILE:occ_plugin_cuda>\",\n  \"priority\": 500,\n  \"device_count_hint\": 1,\n  \"payload_formats\": [\"x.nvidia.ptx.v1\", \"occ.ir.v1\"],\n  \"extensions\": [\n    { \"name\": \"x.nvidia.cuda_ptx\", \"version\": 1, \"tier\": \"EXT\" },\n    { \"name\": \"occ.ext.fp8_fp4\", \"version\": 1, \"tier\": \"EXP\" },\n    { \"name\": \"occ.ext.async_dma\", \"version\": 1, \"tier\": \"EXP\" },\n    { \"name\": \"occ.ext.collectives\", \"version\": 1, \"tier\": \"EXP\" }\n  ],\n  \"tables\": [\n    { \"name\": \"math.linalg.v1\", \"version\": 1 },\n    { \"name\": \"comm.collective.v1\", \"version\": 1 }\n  ],\n  \"metadata\": {\n    \"vendor_stack\": \"CUDA Driver API (nvcuda.dll / libcuda.so.1)\",\n    \"simulation_env\": \"OCC_CUDA_SIM=1\",\n    \"license\": \"Apache-2.0\"\n  }\n}\n"
)

file(GENERATE
    OUTPUT "$<TARGET_FILE_DIR:occ_plugin_tpu>/manifests/tpu.json"
    CONTENT "{\n  \"schema_version\": \"1.0.0\",\n  \"provider_id\": \"x.google.tpu\",\n  \"display_name\": \"Google TPU Plug-In (OpenXLA PJRT + StableHLO)\",\n  \"abi_version\": 1,\n  \"library_path\": \"$<TARGET_FILE:occ_plugin_tpu>\",\n  \"priority\": 450,\n  \"device_count_hint\": 1,\n  \"payload_formats\": [\"occ.stablehlo.v1\", \"x.google.hlo.v1\", \"occ.ir.v1\"],\n  \"extensions\": [\n    { \"name\": \"x.google.pjrt_stablehlo\", \"version\": 1, \"tier\": \"EXT\" },\n    { \"name\": \"occ.ext.fp8_fp4\", \"version\": 1, \"tier\": \"EXP\" },\n    { \"name\": \"occ.ext.collectives\", \"version\": 1, \"tier\": \"EXP\" }\n  ],\n  \"tables\": [\n    { \"name\": \"math.linalg.v1\", \"version\": 1 },\n    { \"name\": \"comm.collective.v1\", \"version\": 1 }\n  ],\n  \"metadata\": {\n    \"vendor_stack\": \"OpenXLA PJRT C API (libtpu.so / pjrt_c_api_tpu.dll)\",\n    \"simulation_env\": \"OCC_TPU_SIM=1\",\n    \"license\": \"Apache-2.0\"\n  }\n}\n"
)

file(GENERATE
    OUTPUT "$<TARGET_FILE_DIR:occ_plugin_ascend>/manifests/ascend.json"
    CONTENT "{\n  \"schema_version\": \"1.0.0\",\n  \"provider_id\": \"x.huawei.ascend\",\n  \"display_name\": \"Huawei Ascend Plug-In (CANN / AscendCL + HCCL)\",\n  \"abi_version\": 1,\n  \"library_path\": \"$<TARGET_FILE:occ_plugin_ascend>\",\n  \"priority\": 400,\n  \"device_count_hint\": 1,\n  \"payload_formats\": [\"x.huawei.ascend_c.v1\", \"x.huawei.ascend_om.v1\", \"occ.ir.v1\"],\n  \"extensions\": [\n    { \"name\": \"x.huawei.cann_acl\", \"version\": 1, \"tier\": \"EXT\" },\n    { \"name\": \"occ.ext.fp8_fp4\", \"version\": 1, \"tier\": \"EXP\" },\n    { \"name\": \"occ.ext.async_dma\", \"version\": 1, \"tier\": \"EXP\" },\n    { \"name\": \"occ.ext.collectives\", \"version\": 1, \"tier\": \"EXP\" }\n  ],\n  \"tables\": [\n    { \"name\": \"math.linalg.v1\", \"version\": 1 },\n    { \"name\": \"comm.collective.v1\", \"version\": 1 }\n  ],\n  \"metadata\": {\n    \"vendor_stack\": \"Huawei CANN / AscendCL (ascendcl.dll / libascendcl.so)\",\n    \"simulation_env\": \"OCC_ASCEND_SIM=1\",\n    \"license\": \"Apache-2.0\"\n  }\n}\n"
)
