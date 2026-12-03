"""Model-independent RG-flow notes and the upscale-versus-initial band plot.

Diamond (or any other example) supplies the spectrum, the Brillouin-zone path,
the symmetry count, and the Wilson figure. The recorded keys stay
``cycle_windows``, ``rg_flow_summary``, ``rg_top_hoppings``, and ``plots``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import plotly.graph_objects as go
from qten.geometries.decay import window_overshoot


def record_cycle_windows(node: Any, spectrum: Callable[[Any], Mapping[str, Any]]) -> None:
    """Parent, blocked, and upscaled gaps for one finished RG cycle.

    Callers that only want this record on a particular orbital count apply
    that gate before calling. A root node is ignored.
    """
    if node.is_root():
        return
    wannier = node.parent()
    blocked = wannier.parent()
    parent = blocked.parent()
    upscale = node.operator()
    parent_metrics = spectrum(parent.operator())
    coarse_metrics = spectrum(wannier.operator())
    up_metrics = spectrum(upscale)
    node.record(
        "cycle_windows",
        {
            "parent_gap": parent_metrics["direct_gap"],
            "parent_gap_k": parent_metrics["direct_gap_k"],
            "parent_window": parent_metrics["energy_range"],
            "coarse_gap": coarse_metrics["direct_gap"],
            "coarse_window": coarse_metrics["energy_range"],
            "upscale_gap": up_metrics["direct_gap"],
            "upscale_gap_k": up_metrics["direct_gap_k"],
            "upscale_window": up_metrics["energy_range"],
            "window_overshoot": window_overshoot(
                coarse_metrics["energy_range"], up_metrics["energy_range"]
            ),
        },
    )


def flow_physics(
    info: Mapping[str, Any],
    spread: Mapping[str, Any],
    windows: Mapping[str, Any],
) -> dict[str, Any]:
    """Bond amplitudes, spreads, and gaps that the RG-flow table compares."""
    decay = info.get("hopping_decay") if isinstance(info.get("hopping_decay"), Mapping) else {}
    bonds = decay.get("bonds") if isinstance(decay.get("bonds"), Mapping) else {}
    filled = spread.get("frozen_filled") if isinstance(spread.get("frozen_filled"), Mapping) else {}
    empty = spread.get("frozen_empty") if isinstance(spread.get("frozen_empty"), Mapping) else {}
    courier = spread.get("courier") if isinstance(spread.get("courier"), Mapping) else {}
    return {
        "gap_k": windows.get("upscale_gap_k", info.get("direct_gap_k")),
        "xi": decay.get("xi"),
        "omega_filled": filled.get("omega"),
        "omega_empty": empty.get("omega"),
        "omega": courier.get("omega"),
        "t_111": bonds.get("t_111"),
        "t_perp": bonds.get("t_perp"),
        "t_soc": bonds.get("t_soc"),
        "t_soc_im": bonds.get("t_soc_im"),
        "max_abs_t_gt_4": bonds.get("max_abs_t_gt_4"),
        "max_abs_t_gt_6": bonds.get("max_abs_t_gt_6"),
        "parent_gap": windows.get("parent_gap"),
        "parent_gap_k": windows.get("parent_gap_k"),
        "coarse_gap": windows.get("coarse_gap"),
        "coarse_window": windows.get("coarse_window"),
        "upscale_gap": windows.get("upscale_gap"),
        "upscale_gap_k": windows.get("upscale_gap_k"),
        "upscale_window": windows.get("upscale_window"),
        "window_overshoot": windows.get("window_overshoot"),
        "tr_err": info.get("tr_err"),
        "hermiticity_error": info.get("hermiticity_error"),
        "d3d_err": info.get("d3d_symmetry_error"),
    }


def upscale_info(node: Any) -> Mapping[str, Any]:
    child = node.children.get("upscale")
    if child is not None and not child.failed:
        return child.info
    return node.info


def upscale_operator(node: Any) -> Any | None:
    """Fine-mesh Hamiltonian from the upscale child of a wannier node."""
    child = node.children.get("upscale")
    if child is None or child.failed:
        return None
    try:
        return child.operator()
    except (KeyError, RuntimeError):
        return None


def attach_rg_flow_summary(
    root: Any,
    wannier_nodes: Sequence[Any],
    *,
    first_cycle: int = 1,
    root_stage: str | None = None,
    spectrum: Callable[[Any], Mapping[str, Any]],
    symmetry_count: Callable[[Any], str],
    can_interpolate: Callable[[Any], bool],
    bz_path: Callable[..., Any],
    wilson_figure: Callable[[Sequence[Mapping[str, Any]]], Any] | None = None,
) -> None:
    """Build a multi-cycle RG flow summary and an upscale-versus-initial band plot.

    ``bz_path(operator)`` supplies the high-symmetry path. ``symmetry_count``
    is the point-group check printed in the flow table. ``wilson_figure``
    draws the charge-center comparison when a series was recorded.
    """
    if isinstance(first_cycle, bool) or not isinstance(first_cycle, int) or first_cycle < 1:
        raise ValueError(f"first_cycle must be a positive integer, got {first_cycle!r}")
    rows: list[dict[str, Any]] = []
    root_metrics = spectrum(root.operator())
    if root_stage is None:
        root_stage = (
            "Cycle 0 (Primitive)" if first_cycle == 1 else f"Cycle {first_cycle - 1} (resumed)"
        )
    rows.append(
        {
            "stage": root_stage,
            "k_points": root_metrics["n_k"],
            "orbitals": root_metrics["n_orbitals"],
            "energy_window": root_metrics["energy_range"],
            "direct_gap": root_metrics["direct_gap"],
            "gap / width": root_metrics["gap_to_bandwidth"],
            "frozen_Z2": "—",
            "courier_Z2": root.info.get("z2", "—"),
            "D3d_Seitz_ops": symmetry_count(root.operator()),
            "courier_overlap": "—",
            "courier_cond": "—",
            **flow_physics(root.info, {}, {}),
        }
    )
    top_hoppings: list[dict[str, Any]] = []
    wilson_series: list[dict[str, Any]] = []
    root_wilson = root.info.get("wilson_wcc")
    if isinstance(root_wilson, Mapping) and "planes" in root_wilson:
        wilson_series.append({"label": "Cycle 0", "wilson": root_wilson})
    root_decay = root.info.get("hopping_decay")
    if isinstance(root_decay, Mapping):
        for bond in root_decay.get("top_hoppings") or []:
            top_hoppings.append({"stage": root_stage, **bond})

    comp_fig = go.Figure()
    palette = ["#d1495b", "#2a9d8f", "#e76f51", "#6d597a", "#457b9d"]
    axis_ready = False

    def add_comparison_traces(
        op: Any,
        label: str,
        color: str,
        *,
        dash: str = "solid",
        width: float = 1.6,
        legendrank: int = 1,
    ) -> None:
        nonlocal axis_ready
        if not can_interpolate(op):
            return
        path = bz_path(op)
        try:
            sub = op.plot("bandstructure", backend="plotly", show=False, mode="path", bz_path=path)
        except TypeError:
            sub = op.plot("bandstructure", backend="plotly", show=False, bz_path=path)
        x_raw = np.array(path.path_positions, dtype=float)
        x_norm = x_raw / float(x_raw[-1]) if float(x_raw[-1]) > 0 else x_raw
        for b_idx, tr in enumerate(sub.data):
            comp_fig.add_trace(
                go.Scatter(
                    x=x_norm,
                    y=list(tr.y),
                    mode="lines",
                    name=label,
                    legendgroup=label,
                    legendrank=legendrank,
                    showlegend=(b_idx == 0),
                    line=dict(color=color, width=width, dash=dash),
                )
            )
        if not axis_ready:
            wp_x = [float(x_norm[i]) for i in path.waypoint_indices]
            comp_fig.update_layout(
                xaxis=dict(tickvals=wp_x, ticktext=list(path.labels)),
            )
            for x_pos in wp_x:
                comp_fig.add_vline(x=x_pos, line_dash="dash", line_color="#c5bbaa", line_width=0.8)
            axis_ready = True

    upscale_stages: list[tuple[Any, str, str, int]] = []
    for cycle_idx, w_node in enumerate(wannier_nodes, start=first_cycle):
        c_info = w_node.info.get("courier", {})
        f_info = w_node.info.get("frozen", {})
        c_metrics = spectrum(w_node.operator())
        effective = upscale_info(w_node)
        windows = effective.get("cycle_windows")
        if not isinstance(windows, Mapping):
            windows = {}
        spread = w_node.info.get("wannier_spread")
        if not isinstance(spread, Mapping):
            spread = {}
        stage = f"Cycle {cycle_idx} Courier"
        rows.append(
            {
                "stage": stage,
                "k_points": c_metrics["n_k"],
                "orbitals": c_metrics["n_orbitals"],
                "energy_window": c_metrics["energy_range"],
                "direct_gap": c_metrics["direct_gap"],
                "gap / width": c_metrics["gap_to_bandwidth"],
                "frozen_Z2": f_info.get("z2", "—"),
                "courier_Z2": c_info.get("z2", "—"),
                "D3d_Seitz_ops": symmetry_count(w_node.operator()),
                "courier_overlap": round(float(c_info.get("overlap", 0.0)), 4),
                "courier_cond": round(float(c_info.get("conditioning", 0.0)), 4),
                **flow_physics(effective, spread, windows),
            }
        )
        decay = effective.get("hopping_decay")
        if isinstance(decay, Mapping):
            for bond in decay.get("top_hoppings") or []:
                top_hoppings.append({"stage": stage, **bond})
        wilson = effective.get("wilson_wcc")
        if isinstance(wilson, Mapping) and "planes" in wilson:
            wilson_series.append({"label": f"Cycle {cycle_idx}", "wilson": wilson})
        upscaled = upscale_operator(w_node)
        if upscaled is not None:
            upscale_stages.append(
                (
                    upscaled,
                    f"Cycle {cycle_idx} upscale",
                    palette[(cycle_idx - 1) % len(palette)],
                    cycle_idx,
                )
            )

    for operator, label, color, rank in upscale_stages:
        add_comparison_traces(operator, label, color, legendrank=rank)
    add_comparison_traces(
        root.operator(),
        root_stage,
        "#243447",
        width=2.4,
        legendrank=0,
    )

    comp_fig.update_layout(
        title="Upscaled energy bands compared with the initial bands",
        yaxis_title="Energy (eV)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
    )
    root.record("rg_flow_summary", rows)
    root.record("rg_top_hoppings", top_hoppings)
    existing_plots = dict(root.info.get("plots", {}))
    ordered_plots: dict[str, Any] = {"RG Flow — Upscale vs initial bands": comp_fig}
    if wilson_series and wilson_figure is not None:
        ordered_plots["Wilson loop — Wannier charge centers"] = wilson_figure(wilson_series)
    ordered_plots.update(existing_plots)
    root.record("plots", ordered_plots)
