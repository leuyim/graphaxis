"""Contract tests for optional post-v1 plugins and package version parity."""

from __future__ import annotations

import graphaxis
from graphaxis.plugins import Parametric3DPlugin, PhotoRefinerPlugin


def test_version_and_plugin_abcs() -> None:
    assert graphaxis.__version__ == "0.2.0"
    assert hasattr(Parametric3DPlugin, "render_3d")
    assert hasattr(PhotoRefinerPlugin, "refine")
