"""Shared helpers for running occ-accelerator-plugins scenarios against unmodified OCC."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
OCC_CORE_ROOT = REPO_ROOT.parent / "opencompute-core"

OCC_FMA_IR = """\
OCC_IR_V1
KERNEL fma(a, b, c, out, n)
  LET gid = GLOBAL_ID_X
  IF_GE gid n RET
  LOAD r0 a gid
  LOAD r1 b gid
  LOAD r2 c gid
  FMA r3 r0 r1 r2
  STORE out gid r3
END
"""

PTX_FMA_SOURCE = """\
.version 3.0
.target sm_30
.address_size 64

.visible .entry fma(
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_c,
    .param .u64 p_out,
    .param .u32 p_n
)
{
    .reg .pred %p<2>;
    .reg .u32 %r<5>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<5>;

    ld.param.u64 %rd1, [p_a];
    ld.param.u64 %rd2, [p_b];
    ld.param.u64 %rd3, [p_c];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r1, [p_n];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r2, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra DONE;

    mul.wide.u32 %rd5, %r2, 4;
    add.u64 %rd6, %rd1, %rd5;
    add.u64 %rd7, %rd2, %rd5;
    add.u64 %rd8, %rd3, %rd5;
    add.u64 %rd9, %rd4, %rd5;

    ld.global.f32 %f1, [%rd6];
    ld.global.f32 %f2, [%rd7];
    ld.global.f32 %f3, [%rd8];
    fma.rn.f32 %f4, %f1, %f2, %f3;
    st.global.f32 [%rd9], %f4;
DONE:
    ret;
}
"""

STABLEHLO_FMA_MLIR = """\
module @occ_tpu_fma {
  func.func @fma(%a: tensor<1024xf32>, %b: tensor<1024xf32>, %c: tensor<1024xf32>) -> tensor<1024xf32> {
    %0 = stablehlo.multiply %a, %b : tensor<1024xf32>
    %1 = stablehlo.add %0, %c : tensor<1024xf32>
    return %1 : tensor<1024xf32>
  }
}
"""

ASCEND_C_FMA_SOURCE = """\
// ASCEND_C_V1
extern "C" __global__ __aicore__ void fma(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR out, uint32_t n) {
    // Lowered via BiSheng / AscendCL Cube & Vector pipelines on Ascend 910B/910C
}
"""


def _find_plugin_manifest_dir() -> Path:
    candidates = [
        REPO_ROOT / "build" / "bin" / "Release" / "manifests",
        REPO_ROOT / "build" / "bin" / "Debug" / "manifests",
        REPO_ROOT / "build" / "bin" / "manifests",
    ]
    for p in candidates:
        if p.is_dir():
            return p
    raise FileNotFoundError(
        "Could not locate built plug-in manifests under occ-accelerator-plugins/build/bin/.../manifests. "
        "Build the project with CMake first."
    )


def _find_occ_lib() -> Path:
    env_lib = os.environ.get("OCC_LIB_PATH")
    if env_lib and Path(env_lib).is_file():
        return Path(env_lib)
    candidates = [
        OCC_CORE_ROOT / "build" / "bin" / "Release" / "occ.dll",
        OCC_CORE_ROOT / "build" / "bin" / "Debug" / "occ.dll",
        OCC_CORE_ROOT / "build" / "bin" / "libocc.so",
        OCC_CORE_ROOT / "build" / "bin" / "libocc.dylib",
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(
        "Could not locate opencompute-core shared library (occ.dll / libocc.so). "
        "Set OCC_LIB_PATH explicitly."
    )


def configure_environment() -> Tuple[Path, Path]:
    """Ensure OCC_LIB_PATH, OCC_MANIFEST_DIRS, and opencompute Python bindings are wired up."""
    plugin_manifests = _find_plugin_manifest_dir()
    occ_lib = _find_occ_lib()

    os.environ["OCC_LIB_PATH"] = str(occ_lib)

    sep = ";" if os.name == "nt" else ":"
    existing = os.environ.get("OCC_MANIFEST_DIRS", "")
    parts = [p for p in existing.split(sep) if p]
    if str(plugin_manifests) not in parts:
        parts.insert(0, str(plugin_manifests))
    os.environ["OCC_MANIFEST_DIRS"] = sep.join(parts)

    py_bindings = str(OCC_CORE_ROOT / "bindings" / "python")
    if py_bindings not in sys.path:
        sys.path.insert(0, py_bindings)

    return occ_lib, plugin_manifests


def find_device_index(rt: object, provider_id: str) -> int:
    for idx in range(rt.device_count):  # type: ignore[attr-defined]
        if rt.device_info(idx).provider_id == provider_id:  # type: ignore[attr-defined]
            return idx
    raise RuntimeError(f"Provider {provider_id!r} not discovered in OCC_MANIFEST_DIRS.")


# ---------------------------------------------------------------------------
# ctypes wrappers for occ_acquire_table (math.linalg.v1 & comm.collective.v1)
# ---------------------------------------------------------------------------

AXPY_FN = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_float,
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
)
GEMM_FN = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.c_float,
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_float,
    ctypes.POINTER(ctypes.c_float),
)
DOT_FN = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
)
ALLREDUCE_FN = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_uint32,
)


class MathLinalgV1(ctypes.Structure):
    _fields_ = [
        ("table_version", ctypes.c_uint32),
        ("axpy_f32", AXPY_FN),
        ("gemm_f32", GEMM_FN),
        ("dot_f32", DOT_FN),
    ]


class CommCollectiveV1(ctypes.Structure):
    _fields_ = [
        ("table_version", ctypes.c_uint32),
        ("allreduce_f32", ALLREDUCE_FN),
    ]


def _setup_acquire_table_sig(lib: ctypes.CDLL) -> None:
    lib.occ_acquire_table.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.occ_acquire_table.restype = ctypes.c_int


def acquire_linalg_table(rt: object, dev: object) -> MathLinalgV1:
    lib = rt._lib  # type: ignore[attr-defined]
    _setup_acquire_table_sig(lib)
    out = ctypes.c_void_p(0)
    st = lib.occ_acquire_table(dev._handle, b"math.linalg.v1", 1, None, ctypes.byref(out))  # type: ignore[attr-defined]
    if st != 0 or not out.value:
        raise RuntimeError(f"occ_acquire_table('math.linalg.v1') failed with status {st}")
    return ctypes.cast(out, ctypes.POINTER(MathLinalgV1)).contents


def acquire_collective_table(rt: object, dev: object) -> CommCollectiveV1:
    lib = rt._lib  # type: ignore[attr-defined]
    _setup_acquire_table_sig(lib)
    out = ctypes.c_void_p(0)
    st = lib.occ_acquire_table(dev._handle, b"comm.collective.v1", 1, None, ctypes.byref(out))  # type: ignore[attr-defined]
    if st != 0 or not out.value:
        raise RuntimeError(f"occ_acquire_table('comm.collective.v1') failed with status {st}")
    return ctypes.cast(out, ctypes.POINTER(CommCollectiveV1)).contents


def call_gemm_f32(table: MathLinalgV1, stream: object, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a32 = np.ascontiguousarray(a, dtype=np.float32)
    b32 = np.ascontiguousarray(b, dtype=np.float32)
    m, k = a32.shape
    k2, n = b32.shape
    assert k == k2
    c32 = np.zeros((m, n), dtype=np.float32)
    st = table.gemm_f32(
        stream._handle,  # type: ignore[attr-defined]
        m,
        n,
        k,
        1.0,
        a32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        b32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        0.0,
        c32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if st != 0:
        raise RuntimeError(f"gemm_f32 failed with status {st}")
    return c32


def call_axpy_f32(table: MathLinalgV1, stream: object, alpha: float, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x32 = np.ascontiguousarray(x, dtype=np.float32)
    y32 = np.ascontiguousarray(y, dtype=np.float32).copy()
    st = table.axpy_f32(
        stream._handle,  # type: ignore[attr-defined]
        x32.size,
        float(alpha),
        x32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if st != 0:
        raise RuntimeError(f"axpy_f32 failed with status {st}")
    return y32


def call_dot_f32(table: MathLinalgV1, stream: object, x: np.ndarray, y: np.ndarray) -> float:
    x32 = np.ascontiguousarray(x, dtype=np.float32)
    y32 = np.ascontiguousarray(y, dtype=np.float32)
    out = ctypes.c_float(0.0)
    st = table.dot_f32(
        stream._handle,  # type: ignore[attr-defined]
        x32.size,
        x32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(out),
    )
    if st != 0:
        raise RuntimeError(f"dot_f32 failed with status {st}")
    return float(out.value)


def call_allreduce_f32(table: CommCollectiveV1, stream: object, send: np.ndarray, rank_count: int) -> np.ndarray:
    s32 = np.ascontiguousarray(send, dtype=np.float32)
    r32 = np.zeros_like(s32)
    st = table.allreduce_f32(
        stream._handle,  # type: ignore[attr-defined]
        s32.size,
        s32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        r32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(rank_count),
    )
    if st != 0:
        raise RuntimeError(f"allreduce_f32 failed with status {st}")
    return r32
