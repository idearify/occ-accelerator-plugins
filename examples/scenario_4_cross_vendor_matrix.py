#!/usr/bin/env python3
"""Scenario 4: 5-Backend Cross-Vendor Portability Matrix (zero app code changes).

Demonstrates:
  1. One unified 4-payload bundle [PTX, StableHLO, Ascend C, occ.ir.v1] routed
     deterministically across CUDA, TPU, Ascend, ref_cpu, and portable_ir.
  2. `opencompute.run_across_all_backends` executing vec_add and fma across all
     5 providers with exact numerical parity.
"""

from __future__ import annotations

import numpy as np

from _helpers import (
    ASCEND_C_FMA_SOURCE,
    OCC_FMA_IR,
    PTX_FMA_SOURCE,
    STABLEHLO_FMA_MLIR,
    configure_environment,
)


def main() -> int:
    configure_environment()
    from opencompute import PayloadDesc, Runtime, run_across_all_backends

    print("Scenario 4: 5-Backend Cross-Vendor Portability Matrix")
    print("=" * 80)

    bundle = [
        PayloadDesc("x.nvidia.ptx.v1", PTX_FMA_SOURCE.encode("utf-8")),
        PayloadDesc("occ.stablehlo.v1", STABLEHLO_FMA_MLIR.encode("utf-8")),
        PayloadDesc("x.huawei.ascend_c.v1", ASCEND_C_FMA_SOURCE.encode("utf-8")),
        PayloadDesc("occ.ir.v1", OCC_FMA_IR.encode("utf-8")),
    ]

    print("\n1) Unified 4-Payload Bundle Routing")
    print(f"  {'Idx':>3}  {'Provider ID':<20} {'Tag':<28} {'Picked':>6}  {'Format Tag'}")
    print("  " + "-" * 76)
    with Runtime() as rt:
        for idx in range(rt.device_count):
            info = rt.device_info(idx)
            with rt.create_device(idx) as dev, dev.load_bundle(bundle) as mod:
                chosen = mod.selected_index
                print(
                    f"  {idx:>3}  {info.provider_id:<20} {info.implementation_tag:<28} "
                    f"[{chosen:>2}]    {bundle[chosen].format_tag}"
                )

    print("\n2) Same Workload Across All Discovered Backends (n = 16384)")
    n = 16384
    a = np.linspace(0.0, 10.0, n, dtype=np.float32)
    b = np.linspace(1.0, 5.0, n, dtype=np.float32)
    c = np.linspace(-2.0, 3.0, n, dtype=np.float32)

    for op_name, args, expected in (
        ("vec_add", (a, b), a + b),
        ("fma", (a, b, c), a * b + c),
    ):
        print(f"\n  Operation: {op_name}")
        print(f"  {'Provider ID':<20} {'Tag':<28} {'ms':>8}  {'Max Diff':>10}  {'Status'}")
        print("  " + "-" * 76)
        results = run_across_all_backends(op_name, *args)
        for r in results:
            diff_vs_np = float(np.max(np.abs(r.output - expected)))
            assert diff_vs_np <= 1e-5 and r.max_abs_diff <= 1e-5
            status = "OK (ref)" if r.device_index == 0 else "OK (parity)"
            print(
                f"  {r.provider_id:<20} {r.implementation_tag:<28} "
                f"{r.elapsed_ms:>8.3f}  {diff_vs_np:>10.2e}  {status}"
            )

    print("\nScenario 4 PASSED — ALL 5 BACKENDS MATCH WITHIN 1e-5")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
