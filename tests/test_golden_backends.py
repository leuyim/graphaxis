"""Golden tests verifying visual equivalence across rust-wgpu, rust-cpu, and python-numpy."""

from __future__ import annotations

import numpy as np
import pytest

from graphaxis.demos import DEMO_SCENES
from graphaxis.engine.router import GraphAxisEngine, probe_devices


def _assert_close_outputs(a, b, label: str, max_mad: float = 4.0) -> None:
    mad = float(np.mean(np.abs(a.rgba[..., :3].astype(np.float32) - b.rgba[..., :3].astype(np.float32))))
    assert mad < max_mad, f"{label}: RGB mean abs diff {mad:.3f} >= {max_mad}"

    mask_match = float(np.mean(a.masks == b.masks))
    assert mask_match > 0.99, f"{label}: mask agreement {mask_match:.4f} <= 0.99"

    depth_diff = float(np.mean(np.abs(a.depth - b.depth)))
    assert depth_diff < 0.01, f"{label}: depth mean diff {depth_diff:.4f} >= 0.01"


@pytest.mark.parametrize("scene_name", ["01_cyber_sunset", "04_pixel_sprite", "05_sdf_sculpture"])
def test_rust_cpu_matches_numpy_golden(scene_name: str) -> None:
    engine = GraphAxisEngine()
    gax = DEMO_SCENES[scene_name]
    r_cpu = engine.render(gax, width=192, height=192, device="cpu")
    r_np = engine.render(gax, width=192, height=192, force_numpy=True)
    assert r_cpu.audit.render_device == "rust-cpu"
    assert r_np.audit.render_device == "python-numpy"
    _assert_close_outputs(r_cpu, r_np, f"{scene_name} cpu-vs-numpy", max_mad=4.0)


@pytest.mark.parametrize("scene_name", ["01_cyber_sunset", "04_pixel_sprite", "05_sdf_sculpture"])
def test_rust_wgpu_matches_rust_cpu_golden(scene_name: str) -> None:
    hw = probe_devices()
    hw_gpus = [g for g in hw["gpus"] if g["device_type"] in ("DiscreteGpu", "IntegratedGpu")]
    if not hw_gpus:
        pytest.skip("No hardware Vulkan/WebGPU GPU available for golden comparison.")
    engine = GraphAxisEngine()
    gax = DEMO_SCENES[scene_name]
    r_gpu = engine.render(gax, width=192, height=192, device="gpu")
    r_cpu = engine.render(gax, width=192, height=192, device="cpu")
    assert r_gpu.audit.render_device.startswith("rust-wgpu")
    _assert_close_outputs(r_gpu, r_cpu, f"{scene_name} gpu-vs-cpu", max_mad=4.0)
