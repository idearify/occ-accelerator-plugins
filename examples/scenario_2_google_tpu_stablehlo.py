#!/usr/bin/env python3
"""Scenario 2: Google TPU plug-in (x.google.tpu) — StableHLO/PJRT bundle, FP8 ext, MXU GEMM & ICI AllReduce."""

from __future__ import annotations

import numpy as np

from _helpers import (
    OCC_FMA_IR,
    STABLEHLO_FMA_MLIR,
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

    print("Scenario 2: Google TPU Plug-In (OpenXLA PJRT + StableHLO)")
    print("=" * 68)

    with Runtime() as rt:
        idx = find_device_index(rt, "x.google.tpu")
        info = rt.device_info(idx)
        print(f"Provider ID : {info.provider_id}")
        print(f"Tag / Mode  : {info.implementation_tag}")
        for ext in ("x.google.pjrt_stablehlo", "occ.ext.fp8_fp4", "occ.ext.collectives"):
            print(f"Extension   : {ext:<24} -> v{rt.query_extension(idx, ext)}")

        bundle = [
            PayloadDesc("occ.stablehlo.v1", STABLEHLO_FMA_MLIR.encode("utf-8")),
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
                assert mod.selected_index == 0, "Expected TPU plug-in to pick occ.stablehlo.v1"
                with dev.alloc((n,)) as da, dev.alloc((n,)) as db, dev.alloc((n,)) as dc, dev.alloc((n,)) as dout:
                    da.copy_from_bytes(stream, a)
                    db.copy_from_bytes(stream, b)
                    dc.copy_from_bytes(stream, c)
                    kern.launch(stream, LaunchConfig(grid=(8, 1, 1), block=(128, 1, 1)), [da, db, dc, dout, n])
                    stream.sync()
                    out = np.from_dlpack(dout).copy()

            max_diff = float(np.max(np.abs(out - expected)))
            print(f"StableHLO   : n={n}, max_diff={max_diff:.2e}")
            assert max_diff <= 1e-5

            linalg = acquire_linalg_table(rt, dev)
            ma = np.arange(1, 17, dtype=np.float32).reshape(4, 4)
            mb = np.eye(4, dtype=np.float32) * 2.0
            mc = call_gemm_f32(linalg, stream, ma, mb)
            gemm_diff = float(np.max(np.abs(mc - (ma @ mb))))
            print(f"MXU GEMM    : math.linalg.v1, max_diff={gemm_diff:.2e}")
            assert gemm_diff <= 1e-4

            comm = acquire_collective_table(rt, dev)
            grad = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
            reduced = call_allreduce_f32(comm, stream, grad, rank_count=8)
            comm_diff = float(np.max(np.abs(reduced - (grad * 8.0))))
            print(f"ICI AllRed  : comm.collective.v1 (8 ranks), max_diff={comm_diff:.2e}")
            assert comm_diff <= 1e-5

    print("Scenario 2 PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
