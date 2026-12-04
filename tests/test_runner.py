"""Checkpoint keys, logging, KeyboardInterrupt handling, and full-tree resume."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, cast

from qrg import Node
from qrg.runner import (
    RUN_FORMAT,
    RunStore,
    apply_threads,
    close_logging,
    configure_logging,
    execute,
    format_cycle_table,
    layer_key,
    log,
    log_debug,
    next_step,
    parse_layer_key,
)
from qrg.strat import register, unregister
from qrg.tree import Branch, Strategy, TensorLike


class _FakeData:
    def __init__(self, shape: tuple[int, ...]) -> None:
        self.shape = shape
        self.ndim = len(shape)


class _PickleTensor:
    def __init__(self, name: str, shape: tuple[int, ...] = (4, 2, 2)) -> None:
        self.name = name
        self.data = _FakeData(shape)
        self.dims = ()


def _extract_payload(html_text: str) -> dict[str, Any]:
    match = re.search(
        r'<script id="tree-data" type="application/json">(.*?)</script>',
        html_text,
        re.S,
    )
    assert match is not None
    payload: dict[str, Any] = json.loads(match.group(1))
    return payload


def test_layer_keys_and_the_checkpoint_format(tmp_path: Path) -> None:
    assert parse_layer_key("0:root") == (0, "root")
    assert next_step(1, "wannier") == (1, "upscale")
    root = Node.new(name="model", operator=cast(TensorLike, _PickleTensor("primitive")))
    root.record("direct_gap", 0.2)
    store = RunStore(tmp_path, config={"shape": [2, 2, 2], "delta_t1": "2/5"})
    store.add_layer(root, 0, "root")

    loaded = RunStore.read(store.checkpoint_path)
    assert loaded.payload()["format"] == RUN_FORMAT == "qrg.run"
    assert loaded.latest == {"cycle": 0, "step": "root"}
    restored = Node.from_snapshot(loaded.layers[layer_key(0, "root")])
    assert cast(_PickleTensor, restored.operator()).name == "primitive"
    assert restored.info["direct_gap"] == 0.2


def test_logging_verbose_vs_default_and_run_log(tmp_path: Path, capsys: Any) -> None:
    run_dir = tmp_path / "run1"
    try:
        configure_logging(run_dir, verbose=False)
        log("info progress line")
        log_debug("debug detail line")
        captured = capsys.readouterr().out
        assert "info progress line" in captured
        assert "debug detail line" not in captured

        close_logging()
        log_text = (run_dir / "run.log").read_text(encoding="utf-8")
        assert "info progress line" in log_text
        assert "debug detail line" in log_text

        run_dir_v = tmp_path / "run2"
        configure_logging(run_dir_v, verbose=True)
        log("verbose info")
        log_debug("verbose debug")
        captured_v = capsys.readouterr().out
        assert "verbose info" in captured_v
        assert "verbose debug" in captured_v
        close_logging()
    finally:
        close_logging()


def test_format_cycle_table() -> None:
    text = format_cycle_table(
        [{"cycle": 1, "gap": 0.1234, "g_bw": 0.25, "topo": "C = +1", "sym_err": 1e-13}]
    )
    assert "cycle" in text
    assert "C = +1" in text
    assert "1.00e-13" in text


def test_keyboard_interrupt_writes_interrupted_node_html_and_summary(tmp_path: Path) -> None:
    def ok_blocking(node: Node, **_params: Any) -> Branch:
        return Branch(
            data={"H": cast(TensorLike, _PickleTensor("blocked"))},
            info={"direct_gap": 0.5},
        )

    def interrupt_wannier(node: Node, **_params: Any) -> Branch:
        raise KeyboardInterrupt("user pressed Ctrl+C")

    register("test-blk", ok_blocking)
    register("test-int-wan", interrupt_wannier)
    register("test-up", ok_blocking)
    store = RunStore(tmp_path, config={"shape": [2, 2], "cycles": 2})

    def build_root(s: RunStore) -> tuple[Node, Node | None]:
        root = Node.new(name="demo", operator=cast(TensorLike, _PickleTensor("H0")))
        s.add_layer(root, 0, "root")
        return root, None

    def reg(node: Node) -> None:
        node.add_strat("blocking", Strategy("test-blk"))
        node.add_strat("wannier", Strategy("test-int-wan"))
        node.add_strat("upscale", Strategy("test-up"))

    try:
        root, _wannier, error_node = execute(
            store,
            cycles=2,
            resume_from=None,
            build_root=build_root,
            register=reg,
            annotate=lambda *_a, **_kw: None,
            root_name="demo",
        )
    finally:
        unregister("test-blk")
        unregister("test-int-wan")
        unregister("test-up")

    assert error_node is not None
    assert error_node.failed
    assert error_node.info["error"]["interrupted"] is True
    assert (tmp_path / "checkpoint.pkl").is_file()
    assert (tmp_path / "rg.html").is_file()
    assert (tmp_path / "summary.json").is_file()

    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "interrupted"
    assert summary["error"]["error"]["type"] == "KeyboardInterrupt"

    payload = _extract_payload((tmp_path / "rg.html").read_text(encoding="utf-8"))
    assert payload["selected"] == error_node.path()
    by_id = {n["id"]: n for n in payload["nodes"]}
    assert by_id[error_node.path()]["error"]["interrupted"] is True
    assert "STOP" in by_id[error_node.path()]["label"]


def test_resume_rebuilds_full_history_chain_and_marks_resumed_anchor(tmp_path: Path) -> None:
    def ok_step(node: Node, **_params: Any) -> Branch:
        return Branch(
            data={"H": cast(TensorLike, _PickleTensor("H_step"))},
            info={"direct_gap": 0.4},
        )

    register("test-res-blk", ok_step)
    register("test-res-wan", ok_step)
    register("test-res-up", ok_step)

    run1_dir = tmp_path / "run1"
    store1 = RunStore(run1_dir, config={"shape": [2, 2], "cycles": 1})

    def build_root(s: RunStore) -> tuple[Node, Node | None]:
        root = Node.new(name="demo", operator=cast(TensorLike, _PickleTensor("H0")))
        s.add_layer(root, 0, "root")
        return root, None

    def reg(node: Node) -> None:
        node.add_strat("blocking", Strategy("test-res-blk"))
        node.add_strat("wannier", Strategy("test-res-wan"))
        node.add_strat("upscale", Strategy("test-res-up"))

    recorded_flow: list[tuple[int, int, str | None]] = []

    def flow_summary(
        root: Node,
        wannier_nodes: list[Node],
        *,
        first_cycle: int = 1,
        root_stage: str | None = None,
    ) -> None:
        recorded_flow.append((len(wannier_nodes), first_cycle, root_stage))
        root.record(
            "rg_flow_summary",
            [
                {"stage": "Cycle 0", "direct_gap": 0.2},
                *[
                    {"stage": f"Cycle {i}", "direct_gap": 0.4}
                    for i in range(1, len(wannier_nodes) + 1)
                ],
            ],
        )

    try:
        execute(
            store1,
            cycles=1,
            resume_from=None,
            build_root=build_root,
            register=reg,
            annotate=lambda *_a, **_kw: None,
            root_name="demo",
            flow_summary=flow_summary,
        )

        # Resume from 1:upscale through cycle 2
        loaded = RunStore.read(store1.checkpoint_path)
        run2_dir = tmp_path / "run2"
        store2 = RunStore(
            run2_dir,
            config={**loaded.config, "cycles": 2, "resumed_from": str(store1.checkpoint_path)},
            layers=loaded.layers,
            latest=loaded.latest,
        )
        root2, wannier2, err2 = execute(
            store2,
            cycles=2,
            resume_from=(1, "upscale"),
            build_root=build_root,
            register=reg,
            annotate=lambda *_a, **_kw: None,
            root_name="demo",
            flow_summary=flow_summary,
        )
    finally:
        unregister("test-res-blk")
        unregister("test-res-wan")
        unregister("test-res-up")

    assert err2 is None
    assert len(wannier2) == 1
    # Flow summary saw BOTH Cycle 1 and Cycle 2 wannier nodes from Cycle 0!
    assert recorded_flow[-1] == (2, 1, None)

    report_path = root2.report(run2_dir / "rg.html")
    payload = _extract_payload(report_path.read_text(encoding="utf-8"))
    by_id = {n["id"]: n for n in payload["nodes"]}
    # Complete historical chain from Cycle 0 to Cycle 2 upscale
    assert "demo" in by_id
    assert "blocking" in by_id
    assert "blocking.wannier" in by_id
    assert "blocking.wannier.upscale" in by_id
    assert "blocking.wannier.upscale.blocking.wannier.upscale" in by_id

    anchor = by_id["blocking.wannier.upscale"]
    assert anchor["resumed_anchor"] is True
    assert anchor["error"] is None
    assert anchor["role"] != "error"


def test_apply_threads_caps_blas_with_torch() -> None:
    import torch
    from threadpoolctl import ThreadpoolController

    previous = torch.get_num_threads()
    try:
        apply_threads(None)
        assert torch.get_num_threads() == previous
        apply_threads(2)
        assert torch.get_num_threads() == 2
        blas = [
            int(info["num_threads"])
            for info in ThreadpoolController().info()
            if info.get("user_api") == "blas" and info.get("num_threads") is not None
        ]
        assert blas
        assert set(blas) == {2}
    finally:
        apply_threads(previous)
        assert torch.get_num_threads() == previous
