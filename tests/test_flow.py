"""Generic RG-flow summary uses the injected zone path and spectrum."""

from __future__ import annotations

from typing import Any, cast

import plotly.graph_objects as go

from qrg import Node
from qrg.diagnostics import attach_rg_flow_summary, record_cycle_windows
from qrg.tree import TensorLike


class _Operator:
    def __init__(self, tag: str) -> None:
        self.tag = tag

    def plot(
        self,
        method: str,
        backend: str = "plotly",
        show: bool = False,
        bz_path: object = None,
    ) -> go.Figure:
        return go.Figure(data=[go.Scatter(x=[0.0, 1.0], y=[1.0, 0.5], name=self.tag)])


class _Path:
    path_positions = [0.0, 2.0]
    waypoint_indices = [0, 1]
    labels = ["A", "B"]


def _spectrum(_operator: object) -> dict[str, Any]:
    return {
        "n_k": 4,
        "n_orbitals": 2,
        "energy_range": [-1.0, 1.0],
        "direct_gap": 0.4,
        "direct_gap_k": [0.0],
        "gap_to_bandwidth": 0.2,
    }


def test_flow_summary_reads_the_injected_brillouin_zone_path() -> None:
    seen: list[str] = []

    def bz_path(operator: _Operator) -> _Path:
        seen.append(operator.tag)
        return _Path()

    root = Node.new(name="model", operator=cast(TensorLike, _Operator("initial")))
    wannier = Node.new(name="wannier", operator=cast(TensorLike, _Operator("courier")))
    upscale = Node.new(name="upscale", operator=cast(TensorLike, _Operator("upscale")))
    wannier._children["upscale"] = upscale

    attach_rg_flow_summary(
        root,
        [wannier],
        spectrum=_spectrum,
        symmetry_count=lambda _operator: "1 / 1",
        can_interpolate=lambda _operator: True,
        bz_path=bz_path,
    )

    figure = root.info["plots"]["RG Flow — Upscale vs initial bands"]
    assert seen == ["upscale", "initial"]
    assert list(figure.layout.xaxis.ticktext) == ["A", "B"]
    assert root.info["rg_flow_summary"][0]["D3d_Seitz_ops"] == "1 / 1"
    assert root.info["rg_flow_summary"][1]["stage"] == "Cycle 1 Courier"


class _Node:
    def __init__(self, operator: object, parent: _Node | None = None) -> None:
        self._operator = operator
        self._parent = parent
        self.info: dict[str, Any] = {}

    def is_root(self) -> bool:
        return self._parent is None

    def parent(self) -> _Node:
        assert self._parent is not None
        return self._parent

    def operator(self) -> object:
        return self._operator

    def record(self, key: str, value: object) -> None:
        self.info[key] = value


def test_cycle_windows_record_the_three_gaps() -> None:
    root = _Node("parent")
    blocked = _Node("blocked", root)
    wannier = _Node("coarse", blocked)
    upscale = _Node("fine", wannier)

    record_cycle_windows(upscale, _spectrum)

    windows = upscale.info["cycle_windows"]
    assert windows["parent_gap"] == 0.4
    assert windows["coarse_gap"] == 0.4
    assert windows["upscale_gap"] == 0.4
    assert windows["window_overshoot"] == 0.0
