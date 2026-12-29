"""Tests for GraphAxis v1.7.0: pure-Rust sub-pixel edge-aligned vision engine (vision.rs)."""

from __future__ import annotations

import numpy as np

import graphaxis
from graphaxis import _native, segment_by_points


def test_v170_version() -> None:
    assert graphaxis.__version__ == "1.7.0"


def test_v170_guided_filter_native() -> None:
    h, w = 64, 64
    rgb = np.full((h, w, 3), (20, 22, 32), dtype=np.uint8)
    rgb[:, 32:] = (242, 244, 248)
    p = np.zeros((h, w), dtype=np.float32)
    p[:, 32:] = 1.0
    raw = _native.guided_filter_native(rgb.tobytes(), p.tobytes(), w, h, radius=3, eps=1e-4)
    q = np.frombuffer(raw, dtype=np.float32).reshape((h, w))
    assert float(q[32, 10]) < 0.05
    assert float(q[32, 54]) > 0.95
    assert float(q[32, 31]) < 0.25
    assert float(q[32, 32]) > 0.75


def test_v170_point_segment_native_returns_guided_alpha() -> None:
    h, w = 96, 96
    rgba = np.full((h, w, 4), (242, 244, 248, 255), dtype=np.uint8)
    rgba[24:72, 24:72, :3] = (14, 18, 28)
    pm = segment_by_points(rgba, [[0.5, 0.5]], negative_points=[[0.1, 0.1]], threshold=0.28)
    assert pm.alpha_matte is not None
    assert pm.alpha_matte.shape == (h, w)
    assert float(pm.alpha_matte[48, 48]) > 0.95
    assert float(pm.alpha_matte[6, 6]) == 0.0
    assert "alpha_matte" not in pm.to_dict()


def test_v170_refine_dark_panels_native_prunes_slivers() -> None:
    h, w = 96, 96
    rgb = np.full((h, w, 3), (235, 238, 244), dtype=np.uint8)
    rgb[20:60, 20:60] = (18, 20, 32)
    core = np.zeros((h, w), dtype=np.uint8)
    core[20:60, 20:60] = 1
    # Tiny stray 4-pixel sliver must be pruned cleanly
    core[80:82, 80:82] = 1
    roi = np.ones((h, w), dtype=np.uint8)
    excl = np.zeros((h, w), dtype=np.uint8)
    raw = _native.refine_dark_panels_native(rgb.tobytes(), core.tobytes(), roi.tobytes(), excl.tobytes(), w, h)
    alpha = np.frombuffer(raw, dtype=np.float32).reshape((h, w))
    assert float(alpha[40, 40]) > 0.95
    assert float(alpha[80, 80]) == 0.0
