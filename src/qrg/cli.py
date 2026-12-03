"""Unified ``qrg`` CLI for listing, building, opening, and serving RG reports."""

from __future__ import annotations

import argparse
import html
import http.server
import json
import os
import re
import sys
import urllib.parse
import webbrowser
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .report import render_payload_html
from .runner import (
    RunStore,
    layer_key,
    layer_sort_key,
    parse_layer_key,
    rebuild_tree_through,
    spine_wannier_nodes,
    write_record,
)

_RUN_STAMP_RE = re.compile(r"^\d{8}-\d{6}(?:-\d+)?$")
_TREE_DATA_RE = re.compile(
    r'<script id="tree-data" type="application/json">(.*?)</script>',
    re.S,
)


@dataclass(frozen=True)
class RunEntry:
    """Discovered RG run folder and its summary metadata."""

    directory: Path
    timestamp: str
    example: str
    mesh: str
    cycles: str
    latest: str
    status: str
    has_ckpt: bool
    has_html: bool
    mtime: float


def _infer_example_name(run_dir: Path) -> str:
    parts = run_dir.parts
    for idx, part in enumerate(parts):
        if part == "runs" and idx >= 2 and parts[idx - 1] == "figures":
            return parts[idx - 2]
    return run_dir.parent.name or "run"


def _read_run_metadata(run_dir: Path) -> tuple[str, str, str, str]:
    summary_path = run_dir / "summary.json"
    if summary_path.is_file():
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
            cfg = payload.get("config") or {}
            mesh_raw = cfg.get("shape") or cfg.get("mesh")
            mesh = "×".join(str(x) for x in mesh_raw) if isinstance(mesh_raw, list) else "-"
            cycles = str(payload.get("cycles") or cfg.get("cycles") or "-")
            latest_obj = payload.get("latest")
            if isinstance(latest_obj, dict) and "cycle" in latest_obj and "step" in latest_obj:
                latest = f"{latest_obj['cycle']}:{latest_obj['step']}"
            else:
                latest = "-"
            status = str(payload.get("status") or "ok")
            return mesh, cycles, latest, status
        except Exception:
            pass

    ckpt_path = run_dir / "checkpoint.pkl"
    if ckpt_path.is_file():
        try:
            store = RunStore.read(ckpt_path)
            cfg = store.config
            mesh_raw = cfg.get("shape") or cfg.get("mesh")
            mesh = "×".join(str(x) for x in mesh_raw) if isinstance(mesh_raw, list) else "-"
            cycles = str(cfg.get("cycles") or "-")
            if store.latest:
                latest = f"{store.latest['cycle']}:{store.latest['step']}"
            elif store.layers:
                latest = sorted(store.layers, key=layer_sort_key)[-1]
            else:
                latest = "-"
            return mesh, cycles, latest, "ckpt-only"
        except Exception:
            pass

    return "-", "-", "-", "unknown"


def _candidate_run_dirs(base: Path) -> list[Path]:
    if not base.exists():
        return []
    found: list[Path] = []
    # Case 1: base itself is a runs directory containing <timestamp>/
    for child in base.iterdir():
        if child.is_dir() and (
            _RUN_STAMP_RE.match(child.name)
            or (child / "checkpoint.pkl").is_file()
            or (child / "rg.html").is_file()
            or (child / "summary.json").is_file()
        ):
            found.append(child)
    # Case 2: base is workspace root or examples/ containing */figures/runs/<timestamp>/
    for pattern in ("examples/*/figures/runs/*", "*/figures/runs/*"):
        for match in base.glob(pattern):
            if match.is_dir() and match not in found:
                found.append(match)
    return found


def discover_runs(runs_dirs: Sequence[Path] | None = None) -> list[RunEntry]:
    """Scan run directories and return entries sorted newest-first by mtime."""
    roots = list(runs_dirs) if runs_dirs else [Path.cwd()]
    seen: set[Path] = set()
    candidates: list[Path] = []
    for root in roots:
        for run_dir in _candidate_run_dirs(root):
            resolved = run_dir.resolve()
            if resolved not in seen:
                seen.add(resolved)
                candidates.append(resolved)

    entries: list[RunEntry] = []
    for run_dir in candidates:
        has_ckpt = (run_dir / "checkpoint.pkl").is_file()
        has_html = (run_dir / "rg.html").is_file()
        if not has_ckpt and not has_html and not (run_dir / "summary.json").is_file():
            continue
        mesh, cycles, latest, status = _read_run_metadata(run_dir)
        mtime = run_dir.stat().st_mtime
        for marker in ("rg.html", "checkpoint.pkl", "summary.json"):
            marker_path = run_dir / marker
            if marker_path.is_file():
                mtime = max(mtime, marker_path.stat().st_mtime)
        entries.append(
            RunEntry(
                directory=run_dir,
                timestamp=run_dir.name,
                example=_infer_example_name(run_dir),
                mesh=mesh,
                cycles=cycles,
                latest=latest,
                status=status,
                has_ckpt=has_ckpt,
                has_html=has_html,
                mtime=mtime,
            )
        )
    entries.sort(key=lambda item: item.mtime, reverse=True)
    return entries


def format_run_list(entries: Sequence[RunEntry]) -> str:
    """Format discovered runs as an aligned terminal table."""
    if not entries:
        return "No qRG runs found."
    headers = ("#", "timestamp", "example", "mesh", "cycles", "latest", "status", "files")
    rows: list[tuple[str, ...]] = []
    for idx, entry in enumerate(entries, start=1):
        files = (
            "/".join(
                part
                for part, present in (("ckpt", entry.has_ckpt), ("html", entry.has_html))
                if present
            )
            or "-"
        )
        rows.append(
            (
                str(idx),
                entry.timestamp,
                entry.example,
                entry.mesh,
                entry.cycles,
                entry.latest,
                entry.status,
                files,
            )
        )
    widths = [max(len(headers[i]), *(len(r[i]) for r in rows)) for i in range(len(headers))]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    lines = [fmt.format(*headers), "  ".join("-" * w for w in widths)]
    for row in rows:
        lines.append(fmt.format(*row))
    return "\n".join(lines)


def resolve_run(target: str, runs_dirs: Sequence[Path] | None = None) -> Path:
    """Resolve ``latest``, an index, a timestamp, or a filesystem path to a run dir."""
    candidate = Path(target)
    if candidate.is_file():
        return candidate.resolve().parent
    if candidate.is_dir() and (
        (candidate / "checkpoint.pkl").is_file()
        or (candidate / "rg.html").is_file()
        or (candidate / "summary.json").is_file()
    ):
        return candidate.resolve()

    entries = discover_runs(runs_dirs)
    if target == "latest":
        if not entries:
            raise SystemExit("No qRG runs found.")
        return entries[0].directory

    if target.isdecimal():
        idx = int(target)
        if 1 <= idx <= len(entries):
            return entries[idx - 1].directory

    exact = [e for e in entries if e.timestamp == target]
    if len(exact) == 1:
        return exact[0].directory
    if len(exact) > 1:
        raise SystemExit(f"Multiple runs match timestamp {target!r}; pass an explicit path.")

    prefixed = [e for e in entries if e.timestamp.startswith(target)]
    if len(prefixed) == 1:
        return prefixed[0].directory
    if len(prefixed) > 1:
        raise SystemExit(f"Multiple runs match prefix {target!r}; pass a full timestamp or path.")

    raise SystemExit(f"Could not find qRG run matching {target!r}")


def restyle_html(html_path: Path) -> Path:
    """Extract embedded tree-data JSON from ``html_path`` and re-render with latest report.py."""
    text = html_path.read_text(encoding="utf-8")
    match = _TREE_DATA_RE.search(text)
    if match is None:
        raise SystemExit(f"{html_path} does not contain embedded tree-data JSON")
    payload = json.loads(match.group(1))
    rendered = render_payload_html(payload)
    tmp = html_path.with_name(html_path.name + ".tmp")
    try:
        tmp.write_text(rendered, encoding="utf-8")
        os.replace(tmp, html_path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return html_path


def _attach_existing_summary_fields(root: Any, run_dir: Path) -> None:
    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        return
    try:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return
    for key in ("rg_flow_summary", "rg_top_hoppings", "haldane_cycles", "dirac_cycles", "rubric"):
        if key in payload and key not in root.info:
            root.record(key, payload[key])


def _try_attach_model_plots(root: Any, run_dir: Path) -> None:
    """Best-effort attachment of model flow summary / plots when requested."""
    if "rg_flow_summary" in root.info:
        return
    wanniers = [node for _cycle, node in spine_wannier_nodes(root)]
    example = _infer_example_name(run_dir)
    if example == "haldane" or root.name == "haldane":
        try:
            from examples.haldane.analysis import (
                attach_rg_flow_summary,  # type: ignore[import-not-found]
            )

            attach_rg_flow_summary(root, wanniers, first_cycle=1, root_stage=None)
            return
        except Exception:
            pass
    if example == "diamondv3" or root.name == "diamondv3":
        try:
            from examples.diamondv3.analysis import (
                attach_rg_flow_summary,  # type: ignore[import-not-found]
            )

            attach_rg_flow_summary(root, wanniers, first_cycle=1, root_stage=None)
            return
        except Exception:
            pass


def build_report_from_run(
    run_dir: Path,
    *,
    restyle: bool = False,
    with_plots: bool = False,
) -> Path:
    """Build or restyle ``rg.html`` inside ``run_dir``."""
    html_path = run_dir / "rg.html"
    if restyle and html_path.is_file():
        return restyle_html(html_path)

    ckpt_path = run_dir / "checkpoint.pkl"
    store = RunStore.read(ckpt_path)
    if not store.layers:
        raise SystemExit(f"{ckpt_path} contains no saved layers")
    if store.latest and "cycle" in store.latest and "step" in store.latest:
        saved_key = layer_key(int(store.latest["cycle"]), str(store.latest["step"]))
        if saved_key in store.layers:
            cycle, step = parse_layer_key(saved_key)
        else:
            cycle, step = parse_layer_key(sorted(store.layers, key=layer_sort_key)[-1])
    else:
        cycle, step = parse_layer_key(sorted(store.layers, key=layer_sort_key)[-1])

    root_name = _infer_example_name(run_dir)
    root, anchor = rebuild_tree_through(
        store,
        cycle,
        step,
        root_name=root_name,
        mark_resumed=False,
    )
    _attach_existing_summary_fields(root, run_dir)
    if with_plots or anchor.failed:
        _try_attach_model_plots(root, run_dir)

    cycles = int(store.config.get("cycles") or max(cycle, 1))
    error_node = anchor if anchor.failed else (root if root.failed else None)
    write_record(store, root, error_node, cycles=cycles, selected=anchor)
    return html_path


def _is_headless() -> bool:
    if os.name == "posix" and sys.platform != "darwin":
        return not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return False


def _cmd_list(args: argparse.Namespace) -> int:
    entries = discover_runs(args.runs_dir)
    print(format_run_list(entries))
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    run_dir = resolve_run(args.target, args.runs_dir)
    out = build_report_from_run(run_dir, restyle=args.restyle, with_plots=args.with_plots)
    print(f"Built {out}")
    return 0


def _cmd_open(args: argparse.Namespace) -> int:
    if args.target is None:
        entries = discover_runs(args.runs_dir)
        if not entries:
            raise SystemExit("No qRG runs found.")
        print(format_run_list(entries))
        choice = input("Select run number: ").strip()
        if not choice.isdecimal() or not (1 <= int(choice) <= len(entries)):
            raise SystemExit(f"Invalid selection: {choice!r}")
        run_dir = entries[int(choice) - 1].directory
    else:
        run_dir = resolve_run(args.target, args.runs_dir)

    html_path = run_dir / "rg.html"
    if not html_path.is_file():
        if args.build:
            build_report_from_run(run_dir)
        else:
            answer = input(f"{html_path} does not exist. Build from checkpoint.pkl? [y/N]: ")
            if answer.strip().lower() in {"y", "yes"}:
                build_report_from_run(run_dir)
            else:
                print("Aborted (pass --build to generate rg.html automatically).")
                return 1

    uri = html_path.resolve().as_uri()
    if _is_headless():
        print(f"Headless environment detected. Open manually:\n  {uri}")
        print("Tip: run 'qrg serve --port 8765' and forward the port over SSH.")
        return 0

    opened = webbrowser.open(uri)
    if not opened:
        print(f"Could not launch browser. Open manually:\n  {uri}")
        print("Tip: run 'qrg serve --port 8765' and forward the port over SSH.")
    else:
        print(f"Opened {uri}")
    return 0


def _make_serve_handler(
    runs_dirs: Sequence[Path] | None,
) -> type[http.server.BaseHTTPRequestHandler]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            entries = discover_runs(runs_dirs)
            if path in {"/", "/index.html"}:
                rows_html = []
                for idx, e in enumerate(entries, start=1):
                    link = (
                        f'<a href="/run/{idx}/rg.html">rg.html</a>'
                        if e.has_html
                        else "(no rg.html)"
                    )
                    rows_html.append(
                        "<tr>"
                        f"<td>{idx}</td>"
                        f"<td>{html.escape(e.timestamp)}</td>"
                        f"<td>{html.escape(e.example)}</td>"
                        f"<td>{html.escape(e.mesh)}</td>"
                        f"<td>{html.escape(e.latest)}</td>"
                        f"<td>{html.escape(e.status)}</td>"
                        f"<td>{link}</td>"
                        "</tr>"
                    )
                page = (
                    "<!DOCTYPE html><html><head><meta charset='utf-8'>"
                    "<title>qRG Runs</title>"
                    "<style>body{font:14px/1.5 Georgia,serif;max-width:960px;"
                    "margin:32px auto;padding:0 16px;color:#111827}"
                    "table{border-collapse:collapse;width:100%;"
                    "border-top:2px solid #111827;border-bottom:2px solid #111827}"
                    "th,td{padding:6px 10px;border-bottom:1px solid #e5e7eb;"
                    "text-align:left;font-family:monospace;font-size:13px}"
                    "th{font-family:Arial,sans-serif;border-bottom:1px solid #111827}</style>"
                    "</head><body><h1>qRG Run Archive</h1>"
                    "<table><thead><tr><th>#</th><th>Timestamp</th><th>Example</th>"
                    "<th>Mesh</th><th>Latest</th><th>Status</th><th>Report</th></tr></thead>"
                    f"<tbody>{''.join(rows_html)}</tbody></table></body></html>"
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.end_headers()
                self.wfile.write(page)
                return

            match = re.fullmatch(r"/run/(\d+)/(rg\.html|summary\.json)", path)
            if match:
                idx = int(match.group(1))
                fname = match.group(2)
                if 1 <= idx <= len(entries):
                    file_path = entries[idx - 1].directory / fname
                    if file_path.is_file():
                        body = file_path.read_bytes()
                        ctype = (
                            "text/html; charset=utf-8"
                            if fname.endswith(".html")
                            else "application/json; charset=utf-8"
                        )
                        self.send_response(200)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return

            self.send_error(404, "Not Found")

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return Handler


def _cmd_serve(args: argparse.Namespace) -> int:
    server = http.server.ThreadingHTTPServer(
        (args.bind, args.port),
        _make_serve_handler(args.runs_dir),
    )
    print(f"Serving qRG runs at http://{args.bind}:{args.port}/ (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qrg",
        description="Inspect, build, open, and serve qRG run reports.",
    )
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument(
        "--runs-dir",
        type=Path,
        action="append",
        default=None,
        help="Root directory to scan for runs (defaults to current workspace).",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    list_p = sub.add_parser("list", parents=[shared], help="List available RG runs.")
    list_p.set_defaults(func=_cmd_list)

    build_p = sub.add_parser("build", parents=[shared], help="Build or restyle rg.html.")
    build_p.add_argument("target", help="Run timestamp, 'latest', index, or path.")
    build_p.add_argument(
        "--restyle",
        action="store_true",
        help="Re-render existing rg.html tree-data JSON with the latest report template.",
    )
    build_p.add_argument(
        "--with-plots",
        action="store_true",
        help="Attach default model flow summary/plots when rebuilding from checkpoint.",
    )
    build_p.set_defaults(func=_cmd_build)

    open_p = sub.add_parser("open", parents=[shared], help="Open rg.html in a browser.")
    open_p.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Run timestamp, 'latest', index, or path. Omit to choose interactively.",
    )
    open_p.add_argument(
        "--build",
        action="store_true",
        help="Automatically build rg.html from checkpoint.pkl if missing.",
    )
    open_p.set_defaults(func=_cmd_open)

    serve_p = sub.add_parser("serve", parents=[shared], help="Serve runs over local HTTP.")
    serve_p.add_argument(
        "--port", type=int, default=8765, help="Port to listen on (default: 8765)."
    )
    serve_p.add_argument(
        "--bind", default="127.0.0.1", help="Address to bind (default: 127.0.0.1)."
    )
    serve_p.set_defaults(func=_cmd_serve)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
