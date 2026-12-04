"""Checkpointed RG runs: ``start``, ``resume --from cycle:step``, and the record.

The step names are the shared blocking / Wannier / upscale cycle. A model
supplies the Hamiltonian, the annotation, and an optional symmetry polish.
``checkpoint.pkl`` keeps the ``qrg.run`` payload
``{format, config, latest, layers}``.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .tree import Node, _ensure_frozendict_picklable

RUN_FORMAT = "qrg.run"
STEP_RANK = {"root": 0, "blocking": 1, "wannier": 2, "upscale": 3}
GROW_STEPS = ("blocking", "wannier", "upscale")

Annotate = Callable[..., None]
Polish = Callable[[Node], None]
AfterWannier = Callable[[Node], None]
LogStep = Callable[[int, str, Node, float], None]
FlowSummary = Callable[..., None]
Timing = Callable[[str, float], None]
BuildRoot = Callable[["RunStore"], tuple[Node, Node | None]]


def layer_key(cycle: int, step: str) -> str:
    """Return the checkpoint key of one finished layer, such as ``1:wannier``."""
    parse_layer_key(f"{cycle}:{step}")
    return f"{cycle}:{step}"


def parse_layer_key(text: str) -> tuple[int, str]:
    """Parse ``cycle:step``. The root is ``0:root``; later steps start at cycle 1."""
    if not isinstance(text, str) or ":" not in text:
        raise ValueError(f"layer must be cycle:step, for example 2:wannier, got {text!r}")
    cycle_text, step = text.split(":", 1)
    if step not in STEP_RANK or not cycle_text.isdecimal():
        raise ValueError(f"layer must be cycle:step, for example 2:wannier, got {text!r}")
    cycle = int(cycle_text)
    if step == "root":
        if cycle != 0:
            raise ValueError(f"the root layer is 0:root, got {text!r}")
    elif cycle < 1:
        raise ValueError(f"{step} starts at cycle 1, got {text!r}")
    return cycle, step


def next_step(cycle: int, step: str) -> tuple[int, str]:
    """Return the strategy that follows a saved layer."""
    parse_layer_key(layer_key(cycle, step))
    if step in {"root", "upscale"}:
        return (1, "blocking") if step == "root" else (cycle + 1, "blocking")
    return cycle, GROW_STEPS[GROW_STEPS.index(step) + 1]


def copy_layers_through(layers: Mapping[str, Any], cycle: int, step: str) -> dict[str, Any]:
    """Copy snapshots up to and including ``cycle:step``, in step order."""
    target = layer_key(cycle, step)
    if target not in layers:
        raise SystemExit(f"Checkpoint has no layer {target}")
    target_rank = (cycle, STEP_RANK[step])
    chosen: dict[str, Any] = {}
    for key in sorted(layers, key=layer_sort_key):
        key_cycle, key_step = parse_layer_key(key)
        if (key_cycle, STEP_RANK[key_step]) <= target_rank:
            chosen[key] = layers[key]
    return chosen


def require_remaining_work(cycle: int, step: str, cycles: int) -> None:
    """Reject a resume whose ``--cycles`` ends before the next strategy."""
    if step in {"root", "upscale"} and cycles <= cycle:
        raise SystemExit(
            f"--cycles must be greater than {cycle} after {layer_key(cycle, step)}; "
            f"got --cycles {cycles}"
        )
    next_cycle, _next_name = next_step(cycle, step)
    if cycles < next_cycle:
        raise SystemExit(
            f"--cycles must reach cycle {next_cycle} after {layer_key(cycle, step)}; "
            f"got --cycles {cycles}"
        )


def allocate_run_dir(root: Path) -> Path:
    """Create ``<root>/<YYYYMMDD-HHMMSS>/`` for this invocation."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    candidate = root / stamp
    suffix = 1
    while candidate.exists():
        candidate = root / f"{stamp}-{suffix}"
        suffix += 1
    candidate.mkdir(parents=True)
    return candidate


_LOGGER_NAME = "qrg"
_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(message)s"
_LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"


class _DynamicStdoutHandler(logging.StreamHandler):  # type: ignore[type-arg]
    """StreamHandler that always writes to the current ``sys.stdout``."""

    def __init__(self) -> None:
        super().__init__(sys.stdout)

    @property
    def stream(self) -> Any:
        return sys.stdout

    @stream.setter
    def stream(self, _value: Any) -> None:
        pass


def get_logger() -> logging.Logger:
    """Return the shared qRG logger, attaching a default INFO console handler if needed."""
    logger = logging.getLogger(_LOGGER_NAME)
    if not logger.handlers:
        handler = _DynamicStdoutHandler()
        handler.setLevel(logging.INFO)
        handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATEFMT))
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
    return logger


def close_logging() -> None:
    """Close and remove all handlers on the shared qRG logger."""
    logger = logging.getLogger(_LOGGER_NAME)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass


def configure_logging(run_dir: Path | None = None, *, verbose: bool = False) -> logging.Logger:
    """Configure console (INFO or DEBUG) and ``<run_dir>/run.log`` (always DEBUG)."""
    close_logging()
    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATEFMT)

    console = _DynamicStdoutHandler()
    console.setLevel(logging.DEBUG if verbose else logging.INFO)
    console.setFormatter(formatter)
    logger.addHandler(console)

    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def log(message: str) -> None:
    """Emit an INFO log message to console and run.log."""
    get_logger().info("%s", message)


def log_debug(message: str) -> None:
    """Emit a DEBUG log message (always in run.log; on console only with --verbose)."""
    get_logger().debug("%s", message)


def log_warning(message: str) -> None:
    """Emit a WARNING log message."""
    get_logger().warning("%s", message)


def log_error(message: str) -> None:
    """Emit an ERROR log message."""
    get_logger().error("%s", message)


def log_timing(label: str, started: float) -> float:
    """Log elapsed seconds for `label` at DEBUG level and return the duration."""
    elapsed = time.perf_counter() - started
    get_logger().debug("timing %-38s %.2fs", label, elapsed)
    return elapsed


DEFAULT_CYCLE_COLUMNS: tuple[tuple[str, str, int, str], ...] = (
    ("cycle", "cycle", 5, "d"),
    ("gap", "gap", 8, "n"),
    ("g/bw", "g_bw", 7, "n"),
    ("topo", "topo", 10, "s"),
    ("sym", "sym_err", 9, "e"),
    ("over", "window_overshoot", 8, "n"),
    ("ovF", "filled_overlap", 6, "n"),
    ("ovE", "empty_overlap", 6, "n"),
    ("ovC", "courier_overlap", 6, "n"),
    ("xi", "xi", 7, "n"),
)


def _format_table_cell(value: Any, kind: str) -> str:
    if value is None:
        return "-"
    if kind == "d":
        return f"{int(value):d}"
    if kind == "e":
        return f"{float(value):.2e}"
    if kind == "s":
        return str(value)
    return f"{float(value):.4f}"


def format_cycle_table(
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[tuple[str, str, int, str]] | None = None,
) -> str:
    """Format an aligned text summary table of RG cycles."""
    cols = DEFAULT_CYCLE_COLUMNS if columns is None else columns
    header = " ".join(f"{label:>{width}}" for label, _key, width, _kind in cols)
    rule = " ".join("-" * width for _label, _key, width, _kind in cols)
    lines = [header, rule]
    for row in rows:
        cells = [
            f"{_format_table_cell(row.get(key), kind):>{width}}"
            for _label, key, width, kind in cols
        ]
        lines.append(" ".join(cells))
    return "\n".join(lines)


def operator_shape(operator: object) -> tuple[int, ...]:
    data = getattr(operator, "data")  # noqa: B009
    return tuple(int(size) for size in data.shape)


_BLAS_CONTROLLER: Any = None
_BLAS_LIMIT: Any = None


def apply_threads(threads: int | None) -> None:
    """Limit torch intra-op threads and loaded BLAS pools to ``threads``.

    NumPy's OpenBLAS is loaded before the scan, then capped with
    ``threadpoolctl``. The limiter is retained so the pool does not return to
    the full machine width when this function returns. A later call replaces
    that limiter without restoring its snapshot: the snapshot also contains
    OpenMP counts owned by ``torch.set_num_threads``.
    """
    if threads is None:
        return
    import importlib

    import torch
    from threadpoolctl import ThreadpoolController

    global _BLAS_CONTROLLER, _BLAS_LIMIT
    importlib.import_module("numpy")
    torch.set_num_threads(threads)
    if _BLAS_CONTROLLER is None:
        _BLAS_CONTROLLER = ThreadpoolController()
    _BLAS_LIMIT = _BLAS_CONTROLLER.limit(limits=threads, user_api="blas")
    blas = [
        int(info["num_threads"])
        for info in _BLAS_CONTROLLER.info()
        if info.get("user_api") == "blas" and info.get("num_threads") is not None
    ]
    if blas:
        log(f"torch threads {torch.get_num_threads()}; blas threads {max(blas)}")
    else:
        log(f"torch threads {torch.get_num_threads()}")


def layer_sort_key(key: str) -> tuple[int, int]:
    cycle, step = parse_layer_key(key)
    return cycle, STEP_RANK[step]


class RunStore:
    """One run folder and the checkpoint written into it."""

    def __init__(
        self,
        directory: Path,
        *,
        config: dict[str, Any],
        layers: Mapping[str, Any] | None = None,
        latest: dict[str, Any] | None = None,
    ) -> None:
        self.directory = directory
        self.config = config
        self.layers = {} if layers is None else dict(layers)
        self.latest = latest

    @property
    def checkpoint_path(self) -> Path:
        return self.directory / "checkpoint.pkl"

    def payload(self) -> dict[str, Any]:
        return {
            "format": RUN_FORMAT,
            "config": self.config,
            "latest": self.latest,
            "layers": self.layers,
        }

    def write(self) -> None:
        """Replace ``checkpoint.pkl`` atomically with every stored layer."""
        write_run_checkpoint(self.checkpoint_path, self.payload())

    def add_layer(self, node: Node, cycle: int, step: str) -> None:
        """Snapshot `node` under ``cycle:step`` and rewrite the checkpoint."""
        key = layer_key(cycle, step)
        try:
            self.layers[key] = node.snapshot()
            self.latest = {"cycle": cycle, "step": step}
            self.write()
        except Exception as exc:
            log_warning(f"checkpoint write failed for {key}: {type(exc).__name__}: {exc}")
            return
        log_debug(f"saved checkpoint {key}")

    @classmethod
    def read(cls, path: Path) -> RunStore:
        payload = read_run_checkpoint(path)
        latest = payload.get("latest")
        return cls(
            Path(path).resolve().parent,
            config=dict(payload["config"]),
            layers=dict(payload["layers"]),
            latest=None if latest is None else dict(latest),
        )


def write_run_checkpoint(path: Path, payload: Mapping[str, Any]) -> None:
    """Pickle `payload` to `path` via a temporary file in the same directory."""
    _ensure_frozendict_picklable()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("wb") as handle:
            pickle.dump(dict(payload), handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def read_run_checkpoint(path: Path) -> dict[str, Any]:
    """Load a run checkpoint and check its format."""
    path = Path(path)
    if not path.is_file():
        raise SystemExit(
            f"No checkpoint at {path}. Run start, then resume with that run's checkpoint.pkl."
        )
    try:
        with path.open("rb") as handle:
            payload = pickle.load(handle)
    except Exception as exc:
        raise SystemExit(f"Could not read checkpoint {path}: {type(exc).__name__}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("format") != RUN_FORMAT:
        raise SystemExit(f"{path} is not a qRG run checkpoint")
    layers = payload.get("layers")
    config = payload.get("config")
    latest = payload.get("latest")
    if not isinstance(layers, dict) or not isinstance(config, dict):
        raise SystemExit(f"{path} is missing checkpoint layers or config")
    if latest is not None and (
        not isinstance(latest, dict) or "cycle" not in latest or "step" not in latest
    ):
        raise SystemExit(f"{path} has no latest layer")
    return payload


def load_layer(store: RunStore, cycle: int, step: str, *, root_name: str) -> Node:
    """Rebuild a saved layer and drop a stored annotation error."""
    key = layer_key(cycle, step)
    node = Node.from_snapshot(store.layers[key])
    # An annotation error is stored on the layer, but the operator is usable.
    # Drop it on the live node so the next strategy can grow.
    node._info.pop("error", None)
    node.name = root_name if step == "root" else f"cycle {cycle} {step}"
    node.record("resumed_anchor", True)
    node.record("resumed_from_cycle", cycle)
    node.record("resumed_from_step", step)
    node.record("resumed_from", store.config.get("resumed_from"))
    return node


def rebuild_tree_through(
    store: RunStore,
    cycle: int,
    step: str,
    *,
    root_name: str,
    mark_resumed: bool = True,
) -> tuple[Node, Node]:
    """Rebuild the full historical tree ``0:root -> ... -> cycle:step``.

    Returns ``(root, anchor)`` where ``anchor`` is the ``cycle:step`` node
    marked with ``resumed_anchor=True`` and ``resumed_from_step=step``.
    Falls back to an isolated ``load_layer`` root if ``0:root`` is absent.
    """
    chosen = copy_layers_through(store.layers, cycle, step)
    ordered_keys = sorted(chosen, key=layer_sort_key)
    root_key = layer_key(0, "root")
    if root_key not in chosen:
        isolated = load_layer(store, cycle, step, root_name=root_name)
        return isolated, isolated

    root = Node.from_snapshot(chosen[root_key])
    root._info.pop("error", None)
    root._info.pop("saved_path", None)
    root.name = root_name

    current = root
    for key in ordered_keys:
        if key == root_key:
            continue
        _key_cycle, key_step = parse_layer_key(key)
        child = Node.from_snapshot(chosen[key])
        child._info.pop("error", None)
        child._info.pop("saved_path", None)
        child._parent = current
        child._key = key_step
        current._children[key_step] = child
        current = child

    if mark_resumed:
        current.record("resumed_anchor", True)
        current.record("resumed_from_cycle", cycle)
        current.record("resumed_from_step", step)
        current.record("resumed_from", store.config.get("resumed_from"))
    return root, current


def spine_wannier_nodes(root: Node) -> list[tuple[int, Node]]:
    """Collect ``(cycle, wannier_node)`` along the main RG spine from ``root``."""
    found: list[tuple[int, Node]] = []
    current = root
    cycle_idx = 1
    while True:
        blocking = current.children.get("blocking")
        if blocking is None or blocking.failed:
            break
        wannier = blocking.children.get("wannier")
        if wannier is None or wannier.failed:
            break
        found.append((cycle_idx, wannier))
        upscale_node = wannier.children.get("upscale")
        if upscale_node is None or upscale_node.failed:
            break
        current = upscale_node
        cycle_idx += 1
    return found


def first_new_wannier_cycle(cycle: int, step: str) -> int:
    if step == "root":
        return 1
    if step == "blocking":
        return cycle
    return cycle + 1


def flow_root_stage(cycle: int, step: str) -> str | None:
    if step == "root":
        return None
    if step == "blocking":
        return f"Cycle {cycle} blocked (resumed)"
    if step == "wannier":
        return f"Cycle {cycle} wannier (resumed)"
    return f"Cycle {cycle} (resumed)"


def _mark(label: str, started: float, timing: Timing | None) -> None:
    if timing is not None:
        timing(label, started)


def _normalize_live_report(live_report: str | bool) -> str:
    if live_report is True:
        return "cycle"
    if live_report is False:
        return "none"
    if live_report not in {"cycle", "step", "none"}:
        raise ValueError(f"live_report must be 'cycle', 'step', or 'none', got {live_report!r}")
    return live_report


def _mark_interrupted(node: Node, exc: KeyboardInterrupt, *, stage: str) -> Node:
    node.record_error(exc, stage=stage)
    err = node._info.get("error")
    if isinstance(err, dict):
        err["interrupted"] = True
    return node


def execute(
    store: RunStore,
    *,
    cycles: int,
    resume_from: tuple[int, str] | None,
    build_root: BuildRoot,
    register: Callable[[Node], None],
    annotate: Annotate,
    root_name: str,
    polish: Polish | None = None,
    after_wannier: AfterWannier | None = None,
    log_step: LogStep | None = None,
    flow_summary: FlowSummary | None = None,
    timing: Timing | None = None,
    live_report: str | bool = "cycle",
) -> tuple[Node, list[tuple[int, Node]], Node | None]:
    """Build or resume one RG tree, capturing any step errors or interrupts.

    `resume_from` is the saved ``(cycle, step)`` already stored in `store`.
    The run continues at the following strategy and stops after `cycles`.
    """
    live_mode = _normalize_live_report(live_report)
    root: Node | None = None
    wannier_nodes: list[tuple[int, Node]] = []
    error_node: Node | None = None
    has_full_history = True

    try:
        if resume_from is None:
            root, failed = build_root(store)
            if failed is not None:
                error_node = failed
                return root, [], failed
            first = (1, "blocking")
            first_cycle = 1
            stage = None
        else:
            saved_cycle, saved_step = resume_from
            has_full_history = layer_key(0, "root") in store.layers
            root, anchor = rebuild_tree_through(store, saved_cycle, saved_step, root_name=root_name)
            log(
                f"resuming after {layer_key(saved_cycle, saved_step)}: "
                f"H {operator_shape(anchor.operator())}"
            )
            try:
                annotate(anchor, saved_cycle, saved_step, resumed=True)
            except KeyboardInterrupt as exc:
                log_warning(
                    f"interrupted while annotating resumed {layer_key(saved_cycle, saved_step)}"
                )
                error_node = _mark_interrupted(
                    anchor, exc, stage=f"resume_{saved_cycle}_{saved_step}_interrupted"
                )
                return root, [], error_node
            except Exception as exc:
                log_warning(
                    f"annotating resumed {layer_key(saved_cycle, saved_step)}: "
                    f"{type(exc).__name__}: {exc}"
                )
            first = next_step(saved_cycle, saved_step)
            first_cycle = (
                1 if has_full_history else first_new_wannier_cycle(saved_cycle, saved_step)
            )
            stage = None if has_full_history else flow_root_stage(saved_cycle, saved_step)

            register(root)
            wannier_nodes, error_node = _grow_from(
                anchor,
                root=root,
                first=first,
                last_cycle=cycles,
                store=store,
                annotate=annotate,
                polish=polish,
                after_wannier=after_wannier,
                log_step=log_step,
                timing=timing,
                live_report=live_mode,
            )
            if not root.failed and error_node is None and flow_summary is not None:
                summary_wanniers = spine_wannier_nodes(root) if has_full_history else wannier_nodes
                try:
                    flow_summary(
                        root,
                        [node for _cycle, node in summary_wanniers],
                        first_cycle=first_cycle,
                        root_stage=stage,
                    )
                except KeyboardInterrupt as exc:
                    log_warning("interrupted while building RG flow summary")
                    error_node = _mark_interrupted(
                        root, exc, stage="attach_rg_flow_summary_interrupted"
                    )
                except Exception as exc:
                    log_error(f"building RG flow summary: {type(exc).__name__}: {exc}")
                    root.record_error(exc, stage="attach_rg_flow_summary")
                    error_node = root
            return root, wannier_nodes, error_node

        register(root)
        wannier_nodes, error_node = _grow_from(
            root,
            root=root,
            first=first,
            last_cycle=cycles,
            store=store,
            annotate=annotate,
            polish=polish,
            after_wannier=after_wannier,
            log_step=log_step,
            timing=timing,
            live_report=live_mode,
        )
        if not root.failed and error_node is None and flow_summary is not None:
            try:
                flow_summary(
                    root,
                    [node for _cycle, node in wannier_nodes],
                    first_cycle=first_cycle,
                    root_stage=stage,
                )
            except KeyboardInterrupt as exc:
                log_warning("interrupted while building RG flow summary")
                error_node = _mark_interrupted(
                    root, exc, stage="attach_rg_flow_summary_interrupted"
                )
            except Exception as exc:
                log_error(f"building RG flow summary: {type(exc).__name__}: {exc}")
                root.record_error(exc, stage="attach_rg_flow_summary")
                error_node = root
        return root, wannier_nodes, error_node
    except KeyboardInterrupt as exc:
        log_warning("RG run interrupted by user (KeyboardInterrupt)")
        if root is not None:
            error_node = _mark_interrupted(root, exc, stage="run_interrupted")
            return root, wannier_nodes, error_node
        raise
    finally:
        if root is not None and error_node is not None:
            try:
                store.write()
            except Exception as exc:
                log_warning(f"checkpoint write failed on exit: {type(exc).__name__}: {exc}")
            try:
                write_record(store, root, error_node, cycles=cycles, quiet=True)
            except Exception as exc:
                log_warning(f"report write failed on exit: {type(exc).__name__}: {exc}")


def _grow_from(
    layer: Node,
    *,
    root: Node | None = None,
    first: tuple[int, str],
    last_cycle: int,
    store: RunStore,
    annotate: Annotate,
    polish: Polish | None,
    after_wannier: AfterWannier | None,
    log_step: LogStep | None,
    timing: Timing | None,
    live_report: str = "cycle",
) -> tuple[list[tuple[int, Node]], Node | None]:
    tree_root = layer.root() if root is None else root
    wannier_nodes: list[tuple[int, Node]] = []
    cycle, step = first
    while cycle <= last_cycle:
        started = time.perf_counter()
        log_debug(f"cycle {cycle}: grow {step}")
        grow_started = time.perf_counter()
        parent = layer
        try:
            layer = parent.grow(step, on_error="record")
        except KeyboardInterrupt as exc:
            log_warning(f"cycle {cycle}: interrupted during {step}")
            strat = tree_root._strats.get(step)
            interrupted = parent.fail(
                step,
                exc,
                impl=strat.impl if strat is not None else "external",
                params=strat.params if strat is not None else None,
            )
            _mark_interrupted(interrupted, exc, stage=f"cycle_{cycle}_{step}_interrupted")
            return wannier_nodes, interrupted

        _mark(f"cycle {cycle} {step} strategy", grow_started, timing)
        if layer.failed:
            err = layer.info.get("error", {})
            log_error(f"cycle {cycle}: {step} failed: {err.get('type')}: {err.get('message')}")
            return wannier_nodes, layer

        try:
            if step == "upscale" and polish is not None:
                try:
                    polish(layer)
                except Exception as exc:
                    log_error(
                        f"cycle {cycle}: upscale symmetry polish: {type(exc).__name__}: {exc}"
                    )
                    layer.record_error(exc, stage=f"cycle_{cycle}_upscale_polish")
                    store.add_layer(layer, cycle, step)
                    return wannier_nodes, layer
            if step != "wannier":
                annotate_started = time.perf_counter()
                try:
                    annotate(layer, cycle, step, resumed=False)
                    _mark(f"cycle {cycle} {step} annotate", annotate_started, timing)
                except Exception as exc:
                    log_error(f"cycle {cycle}: annotating {step}: {type(exc).__name__}: {exc}")
                    layer.record_error(exc, stage=f"cycle_{cycle}_annotate_{step}")
                    store.add_layer(layer, cycle, step)
                    return wannier_nodes, layer
            if step == "wannier":
                wannier_nodes.append((cycle, layer))
                if after_wannier is not None:
                    tail_started = time.perf_counter()
                    try:
                        after_wannier(layer)
                        _mark(f"cycle {cycle} wannier axis", tail_started, timing)
                    except Exception as exc:
                        log_error(f"cycle {cycle}: wannier axis tail: {type(exc).__name__}: {exc}")
                        layer.record(
                            "wannier_axis_error",
                            {"type": type(exc).__name__, "message": str(exc)},
                        )
            if log_step is not None:
                log_step(cycle, step, layer, started)
            store.add_layer(layer, cycle, step)
            if live_report == "step" or (live_report == "cycle" and step == "upscale"):
                try:
                    write_record(
                        store,
                        tree_root,
                        None,
                        cycles=last_cycle,
                        selected=layer,
                        quiet=True,
                    )
                except Exception as exc:
                    log_warning(f"live report update failed: {type(exc).__name__}: {exc}")
        except KeyboardInterrupt as exc:
            log_warning(f"cycle {cycle}: interrupted during {step} post-processing")
            _mark_interrupted(layer, exc, stage=f"cycle_{cycle}_{step}_interrupted")
            try:
                store.add_layer(layer, cycle, step)
            except Exception:
                pass
            return wannier_nodes, layer

        cycle, step = next_step(cycle, step)
    return wannier_nodes, None


def _run_status(error_node: Node | None) -> str:
    if error_node is None:
        return "ok"
    err = error_node.info.get("error", {})
    if isinstance(err, Mapping) and (
        err.get("interrupted") or err.get("type") == "KeyboardInterrupt"
    ):
        return "interrupted"
    return "error"


def summary_json(
    store: RunStore,
    root: Node,
    error_node: Node | None,
    *,
    cycles: int,
) -> dict[str, object]:
    layers_out: list[dict[str, object]] = []
    for key in sorted(store.layers, key=layer_sort_key):
        cycle, step = parse_layer_key(key)
        snapshot = store.layers[key]
        info = snapshot.get("info", {}) if isinstance(snapshot, Mapping) else {}
        layers_out.append(
            {
                "key": key,
                "cycle": cycle,
                "step": step,
                "path": "" if not isinstance(snapshot, Mapping) else snapshot.get("path", ""),
                "name": "" if not isinstance(snapshot, Mapping) else snapshot.get("name", ""),
                "info": dict(info) if isinstance(info, Mapping) else {},
            }
        )
    err_summary = (
        None
        if error_node is None
        else {
            "path": error_node.path() or error_node.name,
            "error": dict(error_node.info.get("error", {})),
        }
    )
    summary: dict[str, object] = {
        "status": _run_status(error_node),
        "cycles": cycles,
        "latest": store.latest,
        "resumed_from": store.config.get("resumed_from"),
        "checkpoint": str(store.checkpoint_path),
        "config": store.config,
        "error": err_summary,
        "layers": layers_out,
    }
    for key in ("rg_flow_summary", "rg_top_hoppings", "haldane_cycles", "dirac_cycles", "rubric"):
        value = root.info.get(key)
        if value is not None:
            summary[key] = value
    return summary


def write_record(
    store: RunStore,
    root: Node,
    error_node: Node | None,
    *,
    cycles: int,
    selected: Node | str | None = None,
    quiet: bool = False,
) -> None:
    target: Node | str | None = error_node if error_node is not None else (selected or root)
    report_path = store.directory / "rg.html"
    summary_path = store.directory / "summary.json"
    report = root.report(report_path, selected=target)

    tmp_summary = summary_path.with_name(summary_path.name + ".tmp")
    try:
        tmp_summary.write_text(
            json.dumps(summary_json(store, root, error_node, cycles=cycles), indent=2, default=str),
            encoding="utf-8",
        )
        os.replace(tmp_summary, summary_path)
    except Exception:
        tmp_summary.unlink(missing_ok=True)
        raise

    if not quiet:
        status = _run_status(error_node).upper()
        log(f"wrote report {report} ({report.stat().st_size / 1e6:.2f} MB) [status={status}]")
        log(f"wrote summary {summary_path}")
