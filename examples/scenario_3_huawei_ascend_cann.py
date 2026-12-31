#!/usr/bin/env python3
"""Scenario 3: Huawei Ascend plug-in (x.huawei.ascend) — CANN/Ascend C bundle, DMA ext, Cube GEMM & HCCL AllReduce."""

from __future__ import annotations

import numpy as np

from _helpers import (
    ASCEND_C_FMA_SOURCE,
    OCC_FMA_IR,
    acquire_collective_table,
    acquire_linalg_table,
    call_allreduce_f32,
    call_gemm_f32,
    configure_environment,
    find_device_index,
)


def main() -> int:
    configure_environment()
    from opencompute import LaunchConfig, PayloadDesc, Runtime

    print("Scenario 3: Huawei Ascend Plug-In (CANN / AscendCL + HCCL)")
    print("=" * 68)

    with Runtime() as rt:
        idx = find_device_index(rt, "x.huawei.ascend")
        info = rt.device_info(idx)
        print(f"Provider ID : {info.provider_id}")
        print(f"Tag / Mode  : {info.implementation_tag}")
        for ext in ("x.huawei.cann_acl", "occ.ext.async_dma", "occ.ext.collectives"):
            print(f"Extension   : {ext:<24} -> v{rt.query_extension(idx, ext)}")

        bundle = [
            PayloadDesc("x.huawei.ascend_c.v1", ASCEND_C_FMA_SOURCE.encode("utf-8")),
            PayloadDesc("occ.ir.v1", OCC_FMA_IR.encode("utf-8")),
        ]

        n = 1024
        a = np.linspace(0.0, 10.0, n, dtype=np.float32)
        b = np.linspace(1.0, 5.0, n, dtype=np.float32)
        c = np.linspace(-2.0, 3.0, n, dtype=np.float32)
        expected = a * b + c

        with rt.create_device(idx) as dev, dev.create_stream() as stream:
            with dev.load_bundle(bundle) as mod, mod.kernel("fma") as kern:
                print(f"Selected    : bundle[{mod.selected_index}] -> {bundle[mod.selected_index].format_tag}")
                assert mod.selected_index == 0, "Expected Ascend plug-in to pick x.huawei.ascend_c.v1"
                with dev.alloc((n,)) as da, dev.alloc((n,)) as db, dev.alloc((n,)) as dc, dev.alloc((n,)) as dout:
                    da.copy_from_bytes(stream, a)
                    db.copy_from_bytes(stream, b)
                    dc.copy_from_bytes(stream, c)
                    kern.launch(stream, LaunchConfig(grid=(8, 1, 1), block=(128, 1, 1)), [da, db, dc, dout, n])
                    stream.sync()
                    out = np.from_dlpack(dout).copy()

            max_diff = float(np.max(np.abs(out - expected)))
            print(f"Ascend C    : n={n}, max_diff={max_diff:.2e}")
            assert max_diff <= 1e-5

            linalg = acquire_linalg_table(rt, dev)
            ma = np.arange(1, 13, dtype=np.float32).reshape(3, 4)
            mb = np.arange(1, 9, dtype=np.float32).reshape(4, 2)
            mc = call_gemm_f32(linalg, stream, ma, mb)
            gemm_diff = float(np.max(np.abs(mc - (ma @ mb))))
            print(f"Cube GEMM   : math.linalg.v1 (aclnn slot), max_diff={gemm_diff:.2e}")
            assert gemm_diff <= 1e-4

            comm = acquire_collective_table(rt, dev)
            grad = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float32)
            reduced = call_allreduce_f32(comm, stream, grad, rank_count=4)
            comm_diff = float(np.max(np.abs(reduced - (grad * 4.0))))
            print(f"HCCL AllRed : comm.collective.v1 (4 ranks), max_diff={comm_diff:.2e}")
            assert comm_diff <= 1e-5

    print("Scenario 3 PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
