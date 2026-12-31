"""Conformance, manifest schema, bundle routing & parity tests for occ-accelerator-plugins."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import jsonschema
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "examples"
SCHEMA_PATH = REPO_ROOT.parent / "opencompute-core" / "schemas" / "provider-manifest.schema.json"

sys.path.insert(0, str(EXAMPLES_DIR))
from _helpers import (  # noqa: E402
    ASCEND_C_FMA_SOURCE,
    OCC_FMA_IR,
    PTX_FMA_SOURCE,
    STABLEHLO_FMA_MLIR,
    acquire_collective_table,
    acquire_linalg_table,
    call_allreduce_f32,
    call_axpy_f32,
    call_dot_f32,
    call_gemm_f32,
    configure_environment,
    find_device_index,
)


@pytest.fixture(scope="module")
def occ_env():
    occ_lib, plugin_manifests = configure_environment()
    import opencompute

    return opencompute, occ_lib, plugin_manifests


def test_manifests_validate_against_occ_schema(occ_env):
    _occ, _lib, manifest_dir = occ_env
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    files = sorted(manifest_dir.glob("*.json"))
    assert len(files) == 3, f"Expected 3 generated manifests in {manifest_dir}, got {files}"
    seen_ids = set()
    for mf in files:
        data = json.loads(mf.read_text(encoding="utf-8"))
        jsonschema.validate(instance=data, schema=schema)
        seen_ids.add(data["provider_id"])
    assert seen_ids == {"x.nvidia.cuda", "x.google.tpu", "x.huawei.ascend"}


def test_discovery_finds_all_five_providers(occ_env):
    occ, _lib, _manifest_dir = occ_env
    with occ.Runtime() as rt:
        ids = {rt.device_info(i).provider_id for i in range(rt.device_count)}
    assert {"x.nvidia.cuda", "x.google.tpu", "x.huawei.ascend", "occ.ref_cpu", "occ.portable_ir"}.issubset(ids)


def test_unified_bundle_routes_deterministically(occ_env):
    occ, _lib, _manifest_dir = occ_env
    bundle = [
        occ.PayloadDesc("x.nvidia.ptx.v1", PTX_FMA_SOURCE.encode("utf-8")),
        occ.PayloadDesc("occ.stablehlo.v1", STABLEHLO_FMA_MLIR.encode("utf-8")),
        occ.PayloadDesc("x.huawei.ascend_c.v1", ASCEND_C_FMA_SOURCE.encode("utf-8")),
        occ.PayloadDesc("occ.ir.v1", OCC_FMA_IR.encode("utf-8")),
    ]
    expected_choice = {
        "x.nvidia.cuda": 0,
        "x.google.tpu": 1,
        "x.huawei.ascend": 2,
        "occ.ref_cpu": 3,
        "occ.portable_ir": 3,
    }
    with occ.Runtime() as rt:
        for pid, want_idx in expected_choice.items():
            idx = find_device_index(rt, pid)
            with rt.create_device(idx) as dev, dev.load_bundle(bundle) as mod:
                assert mod.selected_index == want_idx, (
                    f"{pid}: expected bundle[{want_idx}], got bundle[{mod.selected_index}]"
                )


def test_invalid_payload_envelope_rejected(occ_env):
    occ, _lib, _manifest_dir = occ_env
    bad_cases = [
        ("x.nvidia.cuda", "x.nvidia.ptx.v1", b"not valid ptx"),
        ("x.google.tpu", "occ.stablehlo.v1", b"not valid stablehlo"),
        ("x.huawei.ascend", "x.huawei.ascend_c.v1", b"not valid ascend c"),
        ("x.nvidia.cuda", "x.unknown.format", b"\x00\x01\x02"),
    ]
    with occ.Runtime() as rt:
        for pid, tag, blob in bad_cases:
            idx = find_device_index(rt, pid)
            with rt.create_device(idx) as dev:
                with pytest.raises(occ.OCCError) as exc:
                    dev.load_module(tag, blob)
                assert exc.value.status == occ.OCCStatus.INCOMPATIBLE_PAYLOAD


def test_extensions_and_library_tables(occ_env):
    occ, _lib, _manifest_dir = occ_env
    expected_exts = {
        "x.nvidia.cuda": ["x.nvidia.cuda_ptx", "occ.ext.fp8_fp4", "occ.ext.async_dma", "occ.ext.collectives"],
        "x.google.tpu": ["x.google.pjrt_stablehlo", "occ.ext.fp8_fp4", "occ.ext.collectives"],
        "x.huawei.ascend": ["x.huawei.cann_acl", "occ.ext.fp8_fp4", "occ.ext.async_dma", "occ.ext.collectives"],
    }
    ma = np.arange(1, 13, dtype=np.float32).reshape(3, 4)
    mb = np.arange(1, 9, dtype=np.float32).reshape(4, 2)
    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    y = np.array([5.0, 6.0, 7.0, 8.0], dtype=np.float32)

    with occ.Runtime() as rt:
        for pid, exts in expected_exts.items():
            idx = find_device_index(rt, pid)
            for ext in exts:
                assert rt.query_extension(idx, ext) >= 1, f"{pid} missing {ext}"
            assert rt.query_extension(idx, "x.nonexistent.ext") == 0

            with rt.create_device(idx) as dev, dev.create_stream() as stream:
                linalg = acquire_linalg_table(rt, dev)
                assert linalg.table_version == 1
                np.testing.assert_allclose(call_gemm_f32(linalg, stream, ma, mb), ma @ mb, atol=1e-4)
                np.testing.assert_allclose(call_axpy_f32(linalg, stream, 2.0, x, y), 2.0 * x + y, atol=1e-5)
                assert abs(call_dot_f32(linalg, stream, x, y) - float(np.dot(x, y))) <= 1e-4

                comm = acquire_collective_table(rt, dev)
                assert comm.table_version == 1
                np.testing.assert_allclose(call_allreduce_f32(comm, stream, x, 4), x * 4.0, atol=1e-5)


def test_cross_backend_parity_vec_add_and_fma(occ_env):
    occ, _lib, _manifest_dir = occ_env
    n = 4096
    a = np.linspace(0.0, 10.0, n, dtype=np.float32)
    b = np.linspace(1.0, 5.0, n, dtype=np.float32)
    c = np.linspace(-2.0, 3.0, n, dtype=np.float32)

    add_results = occ.run_across_all_backends("vec_add", a, b)
    assert len(add_results) >= 5
    for r in add_results:
        assert r.max_abs_diff <= 1e-5, f"vec_add drift on {r.provider_id}"
        np.testing.assert_allclose(r.output, a + b, atol=1e-5)

    fma_results = occ.run_across_all_backends("fma", a, b, c)
    assert len(fma_results) >= 5
    for r in fma_results:
        assert r.max_abs_diff <= 1e-5, f"fma drift on {r.provider_id}"
        np.testing.assert_allclose(r.output, a * b + c, atol=1e-5)
