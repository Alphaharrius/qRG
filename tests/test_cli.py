"""Tests for the ``qrg`` CLI (list, build, restyle, open, serve)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest

from qrg import Node
from qrg.cli import discover_runs, main
from qrg.runner import RunStore
from qrg.tree import TensorLike


class _FakeData:
    def __init__(self, shape: tuple[int, ...]) -> None:
        self.shape = shape
        self.ndim = len(shape)


class _FakeTensor:
    def __init__(self, name: str, shape: tuple[int, ...] = (4, 2, 2)) -> None:
        self.name = name
        self.data = _FakeData(shape)
        self.dims = ()


def _make_sample_run(base: Path, example: str, stamp: str, *, with_html: bool = False) -> Path:
    run_dir = base / "examples" / example / "figures" / "runs" / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    root = Node.new(name=example, operator=cast(TensorLike, _FakeTensor("H0")))
    root.record("direct_gap", 0.42)
    root.record("chern", 1)
    store = RunStore(run_dir, config={"shape": [4, 4], "cycles": 2})
    store.add_layer(root, 0, "root")
    if with_html:
        root.report(run_dir / "rg.html")
    return run_dir


def test_cli_list_scans_timestamps(tmp_path: Path, capsys: Any) -> None:
    _make_sample_run(tmp_path, "haldane", "20261203-100000", with_html=False)
    _make_sample_run(tmp_path, "diamondv3", "20261203-110000", with_html=True)

    runs = discover_runs([tmp_path])
    assert len(runs) == 2
    assert {r.timestamp for r in runs} == {"20261203-100000", "20261203-110000"}

    rc = main(["list", "--runs-dir", str(tmp_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "20261203-100000" in out
    assert "20261203-110000" in out
    assert "haldane" in out
    assert "diamondv3" in out


def test_cli_build_from_checkpoint_and_restyle_old_html(tmp_path: Path) -> None:
    run_dir = _make_sample_run(tmp_path, "haldane", "20261203-120000", with_html=False)
    assert not (run_dir / "rg.html").is_file()

    rc = main(["build", "20261203-120000", "--runs-dir", str(tmp_path)])
    assert rc == 0
    html_path = run_dir / "rg.html"
    assert html_path.is_file()
    assert (run_dir / "summary.json").is_file()

    # Simulate an old-style rg.html wrapping valid tree-data JSON
    old_payload = {
        "nodes": [
            {
                "id": "haldane",
                "name": "haldane",
                "label": "haldane",
                "path": "haldane",
                "depth": 0,
                "cycle": 0,
                "parent": None,
                "role": "standard",
                "tensors": [],
                "badge": "C = +1",
                "error": None,
                "info": {"direct_gap": 0.42},
                "plots": [],
            }
        ],
        "selected": "haldane",
    }
    html_path.write_text(
        f"<html><body>OLD TEMPLATE"
        f'<script id="tree-data" type="application/json">{json.dumps(old_payload)}</script>'
        f"</body></html>",
        encoding="utf-8",
    )

    rc2 = main(["build", "latest", "--restyle", "--runs-dir", str(tmp_path)])
    assert rc2 == 0
    restyled = html_path.read_text(encoding="utf-8")
    assert "OLD TEMPLATE" not in restyled
    assert "Flow Overview" in restyled
    assert "C = +1" in restyled


def test_cli_open_interactive_selection_and_webbrowser_mock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
) -> None:
    run_dir = _make_sample_run(tmp_path, "haldane", "20261203-130000", with_html=False)
    opened_urls: list[str] = []

    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr("builtins.input", lambda _prompt="": "1")

    def _open(url: str) -> bool:
        opened_urls.append(url)
        return True

    monkeypatch.setattr("qrg.cli.webbrowser.open", _open)

    rc = main(["open", "--build", "--runs-dir", str(tmp_path)])
    assert rc == 0
    assert (run_dir / "rg.html").is_file()
    assert len(opened_urls) == 1
    assert opened_urls[0].endswith("rg.html")

    # Test headless fallback message
    monkeypatch.setattr("qrg.cli._is_headless", lambda: True)
    rc_headless = main(["open", "20261203-130000", "--runs-dir", str(tmp_path)])
    assert rc_headless == 0
    out = capsys.readouterr().out
    assert "qrg serve" in out
