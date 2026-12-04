"""Self-contained interactive HTML report for a renormalization tree."""

from __future__ import annotations

import base64
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .tree import OPERATOR, Node

_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root {
    --paper: #ffffff;
    --paper-alt: #fafafa;
    --ink: #111827;
    --muted: #4b5563;
    --subtle: #6b7280;
    --line: #9ca3af;
    --border: #d1d5db;
    --hairline: #e5e7eb;
    --sel-bg: #eff6ff;
    --sel-edge: #1d4ed8;
    --sel-ink: #1e3a8a;
    --err-bg: #fef2f2;
    --err-edge: #b91c1c;
    --err-ink: #7f1d1d;
    --res-bg: #fffbeb;
    --res-edge: #b45309;
    --res-ink: #78350f;
    --root-bg: #f8fafc;
    --root-edge: #334155;
    --frozen-bg: #f9fafb;
    --serif: "Times New Roman", Georgia, serif;
    --sans: Arial, Helvetica, sans-serif;
    --mono: ui-monospace, Consolas, "Courier New", monospace;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--paper);
    color: var(--ink);
    font: 14px/1.55 var(--serif);
  }
  main {
    display: grid;
    grid-template-columns: minmax(360px, 0.95fr) minmax(480px, 1.35fr);
    min-height: 100vh;
    align-items: start;
  }
  @media (max-width: 1020px) {
    main { grid-template-columns: 1fr; }
    #tree-shell { position: relative; height: auto; border-right: none; border-bottom: 1px solid var(--border); }
    #tree { height: auto; max-height: none; }
    .minimap { position: sticky; top: 8px; float: right; margin: 12px 12px 0 12px; }
  }
  #tree-shell {
    min-width: 0;
    align-self: start;
    position: sticky;
    top: 0;
    height: 100vh;
    background: var(--paper-alt);
    border-right: 1px solid var(--border);
    overflow: hidden;
  }
  #tree {
    height: 100%;
    padding: 18px 18px 48px;
    overflow: auto;
  }
  #record {
    padding: 20px 32px 56px;
    background: var(--paper);
    min-width: 0;
  }
  .tree-top {
    padding-bottom: 12px;
    padding-right: 184px;
    min-height: 58px;
    border-bottom: 1.5px solid var(--ink);
    margin-bottom: 12px;
  }
  .tree-head-text { min-width: 0; }
  h1 {
    font: 700 19px/1.2 var(--serif);
    margin: 0 0 4px;
    letter-spacing: -0.01em;
    color: var(--ink);
  }
  .subtitle {
    color: var(--muted);
    font: 12px/1.4 var(--sans);
    margin: 0;
  }
  .minimap {
    position: absolute;
    top: 12px;
    right: 18px;
    z-index: 30;
    border: 1px solid var(--border);
    background: rgba(255, 255, 255, 0.96);
    padding: 5px 6px;
    max-width: 168px;
    box-shadow: 0 2px 6px rgba(17, 24, 39, 0.1);
  }
  .minimap-title {
    font: 600 10px/1.1 var(--sans);
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--subtle);
    margin-bottom: 4px;
  }
  .minimap-track {
    display: flex;
    flex-wrap: wrap;
    gap: 3px;
    align-items: center;
  }
  .mm-dot {
    width: 10px;
    height: 10px;
    padding: 0;
    border: 1px solid var(--line);
    background: #ffffff;
    cursor: pointer;
    position: relative;
  }
  .mm-dot.mm-frozen { width: 7px; height: 7px; border-style: dashed; }
  .mm-dot.mm-in-focus { box-shadow: 0 0 0 1px #93c5fd; }
  .mm-dot.mm-resumed { background: var(--res-bg); border-color: var(--res-edge); }
  .mm-dot.mm-error { background: var(--err-edge); border-color: var(--err-ink); }
  .mm-dot.mm-selected { background: var(--sel-edge); border-color: var(--sel-ink); transform: scale(1.18); }
  .tree-controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 12px;
    font-family: var(--sans);
  }
  .seg-group {
    display: inline-flex;
    border: 1px solid var(--border);
    background: var(--paper);
  }
  .seg-btn {
    border: none;
    border-right: 1px solid var(--border);
    background: transparent;
    color: var(--muted);
    font: 600 11.5px/1.2 var(--sans);
    padding: 5px 10px;
    cursor: pointer;
  }
  .seg-btn:last-child { border-right: none; }
  .seg-btn.active {
    background: var(--ink);
    color: #ffffff;
  }
  .jump-bar {
    display: inline-flex;
    gap: 4px;
    align-items: center;
  }
  .jump-btn {
    border: 1px solid var(--border);
    background: var(--paper);
    color: var(--ink);
    font: 11.5px/1.2 var(--sans);
    padding: 4px 8px;
    cursor: pointer;
  }
  .jump-btn:disabled { opacity: 0.4; cursor: default; }
  .focus-ellipsis {
    margin: 4px 0 6px;
    padding: 4px 8px;
    border: 1px dashed var(--border);
    background: var(--paper);
    color: var(--muted);
    font: 11.5px/1.3 var(--sans);
    cursor: pointer;
    display: inline-block;
  }
  .focus-ellipsis:hover { border-color: var(--ink); color: var(--ink); }

  .node {
    display: inline-block;
    min-width: 158px;
    max-width: 280px;
    margin: 0;
    padding: 7px 10px;
    font: 13px/1.35 var(--sans);
    text-align: left;
    overflow-wrap: anywhere;
    vertical-align: top;
    border: 1px solid var(--border);
    border-left: 3px solid var(--root-edge);
    background: var(--paper);
    color: var(--ink);
    cursor: pointer;
  }
  .node:hover { border-color: var(--ink); }
  .node.root-node { background: var(--root-bg); border-left-width: 4px; border-left-color: var(--ink); }
  .node.frozen-node { background: var(--frozen-bg); border-style: dashed; border-left-style: dashed; }
  .node.resumed-node {
    background: var(--res-bg);
    border-color: var(--res-edge);
    border-left: 4px solid var(--res-edge);
    color: var(--res-ink);
  }
  .node.error-node {
    background: var(--err-bg);
    border-color: var(--err-edge);
    border-left: 4px solid var(--err-edge);
    color: var(--err-ink);
  }
  .node.selected {
    background: var(--sel-bg);
    border: 1.5px solid var(--sel-edge);
    border-left: 4px solid var(--sel-edge);
    color: var(--sel-ink);
  }
  .node.error-node.selected {
    box-shadow: 0 0 0 2px var(--sel-edge);
  }
  .node.resumed-node.selected {
    box-shadow: 0 0 0 2px var(--sel-edge);
  }
  .node .title { display: block; font-weight: 700; font-size: 13px; }
  .node .state-tag {
    display: inline-block;
    margin-left: 6px;
    padding: 0 5px;
    font: 700 10px/1.4 var(--mono);
    text-transform: uppercase;
    letter-spacing: 0.04em;
    border: 1px solid currentColor;
  }
  .node .state-tag.tag-err { background: var(--err-edge); color: #ffffff; border-color: var(--err-edge); }
  .node .state-tag.tag-res { background: var(--res-edge); color: #ffffff; border-color: var(--res-edge); }
  .node small {
    display: block;
    margin-top: 2px;
    font: 500 11px/1.3 var(--mono);
    color: var(--muted);
  }
  .node .pill {
    display: inline-block;
    margin-top: 4px;
    padding: 1px 5px;
    border: 1px solid var(--hairline);
    font: 500 10.5px/1.3 var(--mono);
    background: var(--paper-alt);
    color: var(--ink);
  }
  .node.selected .pill { background: #dbeafe; border-color: #93c5fd; color: var(--sel-ink); }
  .node.error-node .pill { background: #fee2e2; border-color: #fca5a5; color: var(--err-ink); }
  .node.resumed-node .pill { background: #fef3c7; border-color: #fcd34d; color: var(--res-ink); }

  .edge {
    margin: 5px 0 5px 14px;
    padding: 1px 0 1px 10px;
    border-left: 1.5px solid var(--line);
    color: var(--muted);
    font: 11.5px/1.35 var(--mono);
    max-width: 280px;
    overflow-wrap: anywhere;
  }
  .branch { margin-left: 6px; }
  .fork-group { margin: 4px 0 4px 4px; }
  .fork-columns {
    display: flex;
    gap: 10px;
    align-items: flex-start;
    margin-left: 10px;
    padding-top: 6px;
    border-top: 1.5px solid var(--line);
    width: max-content;
  }
  .fork-col { flex: 0 0 auto; min-width: 162px; }
  .fork-col > .edge { margin-left: 6px; margin-top: 0; }

  .top-tabs {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 2px solid var(--ink);
    margin-bottom: 18px;
    gap: 12px;
    font-family: var(--sans);
  }
  .tab-bar {
    display: flex;
    gap: 2px;
    flex-wrap: wrap;
  }
  .tab-btn {
    border: 1px solid transparent;
    border-bottom: none;
    background: transparent;
    color: var(--muted);
    font: 600 12.5px/1.2 var(--sans);
    padding: 7px 14px;
    cursor: pointer;
  }
  .tab-btn:hover { color: var(--ink); }
  .tab-btn.active {
    background: var(--ink);
    color: #ffffff;
  }
  .sub-tabs {
    display: flex;
    gap: 0;
    border-bottom: 1px solid var(--border);
    margin: 12px 0 18px;
    font-family: var(--sans);
  }
  .sub-tab-btn {
    border: none;
    border-bottom: 2px solid transparent;
    background: transparent;
    color: var(--muted);
    font: 600 12.5px/1.3 var(--sans);
    padding: 7px 14px;
    cursor: pointer;
  }
  .sub-tab-btn:hover { color: var(--ink); }
  .sub-tab-btn.active {
    color: var(--sel-edge);
    border-bottom-color: var(--sel-edge);
  }

  h2 { font: 700 22px/1.25 var(--serif); margin: 0 0 4px; color: var(--ink); }
  .path-line {
    font: 12px/1.4 var(--mono);
    color: var(--muted);
    margin-bottom: 12px;
  }
  h3 {
    font: 700 13px/1.3 var(--sans);
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--ink);
    margin: 22px 0 8px;
    padding-bottom: 3px;
    border-bottom: 1px solid var(--border);
  }

  .metric-strip {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(135px, 1fr));
    gap: 10px;
    margin: 0 0 18px;
    border-top: 2px solid var(--ink);
    border-bottom: 2px solid var(--ink);
    padding: 10px 0;
  }
  .metric-cell {
    padding: 2px 8px;
    border-right: 1px solid var(--hairline);
  }
  .metric-cell:last-child { border-right: none; }
  .metric-label {
    font: 600 10.5px/1.2 var(--sans);
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--subtle);
  }
  .metric-val {
    font: 600 15px/1.35 var(--mono);
    color: var(--ink);
    margin-top: 2px;
  }

  .table-wrap {
    overflow-x: auto;
    margin: 6px 0 16px;
    background: var(--paper);
  }
  table {
    border-collapse: collapse;
    width: 100%;
    border-top: 2px solid var(--ink);
    border-bottom: 2px solid var(--ink);
  }
  th, td {
    border-bottom: 1px solid var(--hairline);
    text-align: left;
    padding: 5px 9px;
    font: 12px/1.4 var(--mono);
    vertical-align: top;
  }
  tr:last-child th, tr:last-child td { border-bottom: none; }
  thead th {
    background: var(--paper-alt);
    color: var(--ink);
    font: 700 11.5px/1.35 var(--sans);
    border-bottom: 1px solid var(--ink);
  }
  tbody tr:hover td { background: #f9fafb; }
  tbody tr.clickable-row { cursor: pointer; }
  tbody tr.clickable-row:hover td { background: var(--sel-bg); }
  th.kv-key {
    width: 210px;
    color: var(--muted);
    font: 600 12px/1.4 var(--sans);
    background: var(--paper-alt);
  }

  details.nested-box {
    margin: 8px 0 12px;
    border: 1px solid var(--border);
    background: var(--paper);
  }
  details.nested-box > summary {
    padding: 6px 10px;
    font: 600 12.5px/1.3 var(--sans);
    cursor: pointer;
    background: var(--paper-alt);
    color: var(--ink);
  }
  details.nested-box > .nested-body {
    padding: 8px 12px;
  }

  .plot-card {
    margin: 12px 0 20px;
    padding: 8px 10px;
    border: 1px solid var(--border);
    background: var(--paper);
  }
  .plot-box { width: 100%; min-height: 410px; }
  .plot-box.plot-3d { min-height: 500px; }
  .overview-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
    gap: 16px;
    margin-bottom: 18px;
  }

  .error-card {
    margin: 8px 0 18px;
    padding: 12px 14px;
    border: 1px solid var(--err-edge);
    border-left: 4px solid var(--err-edge);
    background: var(--err-bg);
    color: var(--err-ink);
  }
  .error-card .error-head {
    display: flex;
    align-items: center;
    gap: 8px;
    font: 700 13.5px/1.3 var(--sans);
    margin-bottom: 6px;
  }
  .error-card .error-tag {
    display: inline-block;
    padding: 1px 7px;
    background: var(--err-edge);
    color: #ffffff;
    font: 700 11px/1.3 var(--mono);
    letter-spacing: 0.04em;
  }
  .error-card .error-msg {
    font: 12.5px/1.4 var(--mono);
    background: var(--paper);
    border: 1px solid #fecaca;
    padding: 7px 10px;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .error-trace {
    margin: 8px 0 0;
    padding: 10px 12px;
    background: #1f2937;
    color: #f9fafb;
    font: 11.5px/1.45 var(--mono);
    overflow-x: auto;
    max-height: 340px;
    overflow-y: auto;
  }
  .resumed-banner {
    margin: 8px 0 16px;
    padding: 8px 12px;
    border: 1px solid var(--res-edge);
    border-left: 4px solid var(--res-edge);
    background: var(--res-bg);
    color: var(--res-ink);
    font: 12.5px/1.4 var(--sans);
  }
  pre.raw-json {
    background: var(--paper-alt);
    border: 1px solid var(--border);
    padding: 12px 14px;
    font: 12px/1.45 var(--mono);
    overflow: auto;
    max-height: 680px;
    margin: 0;
  }
  img {
    max-width: 100%;
    margin-top: 10px;
    background: var(--paper);
    border: 1px solid var(--border);
  }
  .empty { color: var(--muted); font-style: italic; }
</style>
</head>
<body>
<main>
  <section id="tree-shell">
    <div class="minimap" id="minimap" title="Click to jump to any node"></div>
    <div id="tree">
      <div class="tree-top">
        <div class="tree-head-text">
          <h1>__TITLE__</h1>
          <p class="subtitle">
            Renormalization group lineage. Select any node to inspect operators, decay fits, and spectra.
          </p>
        </div>
      </div>
      <div class="tree-controls">
        <div class="seg-group" role="group" aria-label="Tree view mode">
          <button type="button" class="seg-btn active" id="mode-focus">Focus (&plusmn;2 cycles)</button>
          <button type="button" class="seg-btn" id="mode-full">Full Tree</button>
        </div>
        <div class="jump-bar" id="jump-bar">
          <button type="button" class="jump-btn" id="jump-prev">&laquo; Prev</button>
          <button type="button" class="jump-btn" id="jump-next">Next &raquo;</button>
        </div>
      </div>
      <div id="nodes"></div>
    </div>
  </section>
  <section id="record"></section>
</main>
<script>__PLOTLY__</script>
<script id="tree-data" type="application/json">__DATA__</script>
<script>
const data = JSON.parse(document.getElementById("tree-data").textContent);
const byId = Object.fromEntries(data.nodes.map((node) => [node.id, node]));
const children = {};
for (const node of data.nodes) {
  (children[node.parent] ||= []).push(node);
}
const treePane = document.getElementById("tree");
const host = document.getElementById("nodes");
const record = document.getElementById("record");
const minimap = document.getElementById("minimap");
const modeFocusBtn = document.getElementById("mode-focus");
const modeFullBtn = document.getElementById("mode-full");
const jumpBar = document.getElementById("jump-bar");
const jumpPrevBtn = document.getElementById("jump-prev");
const jumpNextBtn = document.getElementById("jump-next");

let selected = byId[data.selected] ? data.selected : data.nodes[0].id;
let treeMode = data.nodes.length > 14 ? "focus" : "full";
let mainView = "inspector"; // "inspector" | "overview"
let inspectorTab = "summary"; // "summary" | "decay" | "figures" | "raw"
let lastWindowKey = null;

const DECAY_MV_KEYS = new Set([
  "wannier_radial_decay",
  "wannier_envelopes",
  "wannier_spread",
  "wannier_localization",
  "wannier_axis_decay",
  "hopping_decay",
  "mv_diagnostics",
  "wannier_diagnostics",
  "rg_top_hoppings",
]);

function nodeCycle(node) {
  if (typeof node.cycle === "number") return node.cycle;
  const p = String(node.path || "");
  if (!p) return 0;
  return p.split(/[./]/).filter((seg) => seg === "blocking").length;
}

const maxCycle = data.nodes.reduce((acc, n) => Math.max(acc, nodeCycle(n)), 0);

function focusRange() {
  const c = nodeCycle(byId[selected] || data.nodes[0]);
  return [Math.max(0, c - 2), Math.min(maxCycle, c + 2)];
}

function isVisibleInMode(node) {
  if (treeMode === "full") return true;
  const [lo, hi] = focusRange();
  const c = nodeCycle(node);
  return c >= lo && c <= hi;
}

function formatScalar(value) {
  if (value === null || value === undefined) return "—";
  if (typeof value === "number") {
    if (Number.isInteger(value)) return String(value);
    const abs = Math.abs(value);
    if (abs !== 0 && (abs < 1e-4 || abs >= 1e5)) return value.toExponential(4);
    return Number(value.toPrecision(6)).toString();
  }
  if (typeof value === "boolean") return value ? "True" : "False";
  if (typeof value === "string") return value;
  if (Array.isArray(value)) {
    if (value.every((item) => item === null || typeof item !== "object")) {
      return "(" + value.map(formatScalar).join(", ") + ")";
    }
    return value.length + " items";
  }
  if (typeof value === "object") {
    const keys = Object.keys(value);
    if (keys.length <= 4 && keys.every((k) => value[k] === null || typeof value[k] !== "object")) {
      return keys.map((k) => k + ": " + formatScalar(value[k])).join(", ");
    }
    return keys.length + " fields";
  }
  return String(value);
}

function buttonFor(node) {
  const button = document.createElement("button");
  let cls = "node";
  if (node.parent === null) cls += " root-node";
  if (node.role === "frozen" || node.role === "frozen_sibling") cls += " frozen-node";
  if (node.resumed_anchor) cls += " resumed-node";
  if (node.error || node.role === "error") cls += " error-node";
  if (node.id === selected) cls += " selected";
  button.className = cls;
  button.type = "button";
  button.dataset.nodeId = node.id;

  const title = document.createElement("span");
  title.className = "title";
  title.textContent = node.label || node.name;
  if (node.error) {
    const tag = document.createElement("span");
    const isStop = node.error.interrupted || node.error.type === "KeyboardInterrupt";
    tag.className = "state-tag tag-err";
    tag.textContent = isStop ? "STOP" : "ERROR";
    title.appendChild(tag);
  } else if (node.resumed_anchor) {
    const tag = document.createElement("span");
    tag.className = "state-tag tag-res";
    tag.textContent = "RESUMED";
    title.appendChild(tag);
  }
  button.appendChild(title);

  if (node.tensors && node.tensors.length) {
    const shapes = document.createElement("small");
    shapes.textContent = node.tensors
      .map((item) => item.key + " " + item.shape.join("×"))
      .join(" · ");
    button.appendChild(shapes);
  } else if (node.error && node.error.message) {
    const errPreview = document.createElement("small");
    const msg = String(node.error.message);
    errPreview.textContent = msg.length > 68 ? msg.slice(0, 65) + "..." : msg;
    button.appendChild(errPreview);
  }
  if (node.badge) {
    const pill = document.createElement("span");
    pill.className = "pill";
    pill.textContent = node.badge;
    button.appendChild(pill);
  }
  button.addEventListener("click", () => selectNode(node.id, { fromTree: true }));
  return button;
}

function selectNode(nodeId, opts) {
  if (!byId[nodeId]) return;
  const fromTree = opts && opts.fromTree;
  selected = nodeId;
  mainView = "inspector";

  const [lo, hi] = focusRange();
  const windowKey = treeMode + ":" + lo + ":" + hi;
  if (treeMode === "full" || windowKey === lastWindowKey) {
    // Update selection in-place without rebuilding DOM or resetting scroll
    for (const btn of host.querySelectorAll(".node.selected")) {
      btn.classList.remove("selected");
    }
    const targetBtn = host.querySelector('.node[data-node-id="' + CSS.escape(nodeId) + '"]');
    if (targetBtn) targetBtn.classList.add("selected");
  } else {
    const prevTop = treePane.scrollTop;
    const prevLeft = treePane.scrollLeft;
    renderTree();
    if (fromTree) {
      treePane.scrollTop = prevTop;
      treePane.scrollLeft = prevLeft;
    }
  }
  renderMinimap();
  renderControls();
  renderRight();
}

function renderControls() {
  modeFocusBtn.classList.toggle("active", treeMode === "focus");
  modeFullBtn.classList.toggle("active", treeMode === "full");
  jumpBar.style.display = treeMode === "focus" ? "inline-flex" : "none";
  const [lo, hi] = focusRange();
  jumpPrevBtn.disabled = lo <= 0;
  jumpNextBtn.disabled = hi >= maxCycle;
}

function renderMinimap() {
  minimap.replaceChildren();
  const label = document.createElement("div");
  label.className = "minimap-title";
  label.textContent = "Minimap (0–" + maxCycle + ")";
  minimap.appendChild(label);

  const track = document.createElement("div");
  track.className = "minimap-track";
  const [lo, hi] = focusRange();
  for (const node of data.nodes) {
    const dot = document.createElement("button");
    dot.type = "button";
    let cls = "mm-dot";
    if (node.role === "frozen_sibling" || node.role === "frozen") cls += " mm-frozen";
    if (treeMode === "focus" && nodeCycle(node) >= lo && nodeCycle(node) <= hi) cls += " mm-in-focus";
    if (node.resumed_anchor) cls += " mm-resumed";
    if (node.error || node.role === "error") cls += " mm-error";
    if (node.id === selected) cls += " mm-selected";
    dot.className = cls;
    dot.title = (node.label || node.name) + " (cycle " + nodeCycle(node) + ")";
    dot.addEventListener("click", () => selectNode(node.id, { fromTree: false }));
    track.appendChild(dot);
  }
  minimap.appendChild(track);
}

function draw(parentId, container) {
  const kids = children[parentId] || [];
  for (const node of kids) {
    if (node.role === "frozen_sibling") continue;
    if (!isVisibleInMode(node)) {
      draw(node.id, container);
      continue;
    }
    if (node.frozen_id && byId[node.frozen_id]) {
      const frozenNode = byId[node.frozen_id];
      const group = document.createElement("div");
      group.className = "fork-group";
      if (node.step_edge) {
        const headerEdge = document.createElement("div");
        headerEdge.className = "edge";
        headerEdge.textContent = node.step_edge;
        group.appendChild(headerEdge);
      }
      const cols = document.createElement("div");
      cols.className = "fork-columns";

      const leftCol = document.createElement("div");
      leftCol.className = "fork-col";
      const leftEdge = document.createElement("div");
      leftEdge.className = "edge";
      leftEdge.textContent = frozenNode.edge || "frozen isometry";
      leftCol.append(leftEdge, buttonFor(frozenNode));

      const rightCol = document.createElement("div");
      rightCol.className = "fork-col";
      const rightEdge = document.createElement("div");
      rightEdge.className = "edge";
      rightEdge.textContent = node.edge || "courier isometry";
      rightCol.append(rightEdge, buttonFor(node));
      const nested = document.createElement("div");
      nested.className = "branch";
      rightCol.appendChild(nested);
      draw(node.id, nested);

      cols.append(leftCol, rightCol);
      group.appendChild(cols);
      container.appendChild(group);
      continue;
    }

    if (node.edge) {
      const edge = document.createElement("div");
      edge.className = "edge";
      edge.textContent = node.edge;
      container.appendChild(edge);
    }
    container.appendChild(buttonFor(node));
    const nested = document.createElement("div");
    nested.className = "branch";
    container.appendChild(nested);
    draw(node.id, nested);
  }
}

function jumpToCycle(targetCycle) {
  const clamped = Math.max(0, Math.min(maxCycle, targetCycle));
  const candidate =
    data.nodes.find((n) => nodeCycle(n) === clamped && n.role !== "frozen_sibling") ||
    data.nodes.find((n) => nodeCycle(n) === clamped);
  if (candidate) selectNode(candidate.id, { fromTree: false });
}

function renderTree() {
  host.replaceChildren();
  const [lo, hi] = focusRange();
  lastWindowKey = treeMode + ":" + lo + ":" + hi;

  if (treeMode === "focus" && lo > 0) {
    const prevEllipsis = document.createElement("button");
    prevEllipsis.type = "button";
    prevEllipsis.className = "focus-ellipsis";
    prevEllipsis.textContent = "… Cycles 0–" + (lo - 1) + " hidden (click to jump back)";
    prevEllipsis.addEventListener("click", () => jumpToCycle(Math.max(0, lo - 1)));
    host.appendChild(prevEllipsis);
  }
  draw(null, host);
  if (treeMode === "focus" && hi < maxCycle) {
    const nextEllipsis = document.createElement("button");
    nextEllipsis.type = "button";
    nextEllipsis.className = "focus-ellipsis";
    nextEllipsis.textContent = "… Cycles " + (hi + 1) + "–" + maxCycle + " hidden (click to jump forward)";
    nextEllipsis.addEventListener("click", () => jumpToCycle(Math.min(maxCycle, hi + 1)));
    host.appendChild(nextEllipsis);
  }
}

modeFocusBtn.addEventListener("click", () => {
  treeMode = "focus";
  renderTree();
  renderMinimap();
  renderControls();
});
modeFullBtn.addEventListener("click", () => {
  treeMode = "full";
  renderTree();
  renderMinimap();
  renderControls();
});
jumpPrevBtn.addEventListener("click", () => {
  const cur = nodeCycle(byId[selected] || data.nodes[0]);
  jumpToCycle(cur - 3);
});
jumpNextBtn.addEventListener("click", () => {
  const cur = nodeCycle(byId[selected] || data.nodes[0]);
  jumpToCycle(cur + 3);
});

function isRowTable(val) {
  return (
    Array.isArray(val) &&
    val.length > 0 &&
    val.every((row) => row && typeof row === "object" && !Array.isArray(row))
  );
}

function isDictOfDicts(val) {
  if (!val || typeof val !== "object" || Array.isArray(val)) return false;
  const entries = Object.values(val);
  return (
    entries.length > 0 &&
    entries.every((row) => row && typeof row === "object" && !Array.isArray(row) && !row.image)
  );
}

function renderStructuredValue(val) {
  if (val === null || val === undefined || typeof val !== "object") {
    const span = document.createElement("span");
    span.textContent = formatScalar(val);
    return span;
  }
  if (val.image) {
    const img = document.createElement("img");
    img.src = val.image;
    img.alt = val.path || "figure";
    return img;
  }
  if (isRowTable(val)) {
    return matrixTable(val.map((r, i) => [String(i), r]), null);
  }
  if (Array.isArray(val)) {
    if (val.every((item) => item === null || typeof item !== "object")) {
      const span = document.createElement("span");
      span.textContent = "(" + val.map(formatScalar).join(", ") + ")";
      return span;
    }
    const container = document.createElement("div");
    val.forEach((item, idx) => {
      const det = document.createElement("details");
      det.className = "nested-box";
      const sum = document.createElement("summary");
      sum.textContent = "Item " + idx;
      const body = document.createElement("div");
      body.className = "nested-body";
      body.appendChild(renderStructuredValue(item));
      det.append(sum, body);
      container.appendChild(det);
    });
    return container;
  }
  if (isDictOfDicts(val)) {
    return matrixTable(Object.entries(val), "key");
  }
  return kvTable(Object.entries(val));
}

function kvTable(entries) {
  const wrap = document.createElement("div");
  wrap.className = "table-wrap";
  const tbl = document.createElement("table");
  const tbody = document.createElement("tbody");
  for (const [key, val] of entries) {
    const tr = document.createElement("tr");
    const th = document.createElement("th");
    th.className = "kv-key";
    th.textContent = key;
    const td = document.createElement("td");
    if (val && typeof val === "object" && !val.image) {
      const isSimpleArray =
        Array.isArray(val) && val.every((x) => x === null || typeof x !== "object");
      const isSimpleFlatDict =
        !Array.isArray(val) &&
        Object.keys(val).length <= 3 &&
        Object.values(val).every((x) => x === null || typeof x !== "object");
      if (isSimpleArray || isSimpleFlatDict) {
        td.textContent = formatScalar(val);
      } else {
        const det = document.createElement("details");
        det.className = "nested-box";
        const sum = document.createElement("summary");
        sum.textContent = formatScalar(val);
        const body = document.createElement("div");
        body.className = "nested-body";
        body.appendChild(renderStructuredValue(val));
        det.append(sum, body);
        td.appendChild(det);
      }
    } else {
      td.textContent = formatScalar(val);
    }
    tr.append(th, td);
    tbody.appendChild(tr);
  }
  tbl.appendChild(tbody);
  wrap.appendChild(tbl);
  return wrap;
}

function matrixTable(rows, rowHeaderName) {
  const cols = [];
  for (const [, rowObj] of rows) {
    for (const k of Object.keys(rowObj)) {
      if (!cols.includes(k)) cols.push(k);
    }
  }
  const wrap = document.createElement("div");
  wrap.className = "table-wrap";
  const tbl = document.createElement("table");
  const thead = document.createElement("thead");
  const htr = document.createElement("tr");
  if (rowHeaderName !== null) {
    const th0 = document.createElement("th");
    th0.textContent = rowHeaderName;
    htr.appendChild(th0);
  }
  for (const col of cols) {
    const th = document.createElement("th");
    th.textContent = col;
    htr.appendChild(th);
  }
  thead.appendChild(htr);
  tbl.appendChild(thead);

  const tbody = document.createElement("tbody");
  for (const [rowKey, rowObj] of rows) {
    const tr = document.createElement("tr");
    if (rowHeaderName !== null) {
      const th = document.createElement("th");
      th.textContent = rowKey;
      tr.appendChild(th);
    }
    for (const col of cols) {
      const td = document.createElement("td");
      const cellVal = col in rowObj ? rowObj[col] : undefined;
      if (cellVal && typeof cellVal === "object" && !Array.isArray(cellVal)) {
        const det = document.createElement("details");
        det.className = "nested-box";
        const sum = document.createElement("summary");
        sum.textContent = formatScalar(cellVal);
        const body = document.createElement("div");
        body.className = "nested-body";
        body.appendChild(renderStructuredValue(cellVal));
        det.append(sum, body);
        td.appendChild(det);
      } else {
        td.textContent = col in rowObj ? formatScalar(cellVal) : "—";
      }
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }
  tbl.appendChild(tbody);
  wrap.appendChild(tbl);
  return wrap;
}

function has3DTrace(spec) {
  return (spec.data || []).some((t) =>
    ["scatter3d", "surface", "mesh3d", "cone", "isosurface"].includes(t.type)
  );
}

function academicLayout(baseLayout) {
  const cloned = Object.assign({}, baseLayout || {});
  delete cloned.width;
  const axisBox = {
    showline: true,
    linecolor: "#111827",
    linewidth: 1.2,
    mirror: "ticks",
    ticks: "inside",
    tickcolor: "#111827",
    gridcolor: "#e5e7eb",
    zerolinecolor: "#d1d5db",
  };
  const layout = Object.assign(
    {
      paper_bgcolor: "#ffffff",
      plot_bgcolor: "#ffffff",
      font: { family: '"Times New Roman", Georgia, serif', size: 12, color: "#111827" },
      margin: { t: 44, r: 22, l: 60, b: 48 },
      autosize: true,
    },
    cloned
  );
  if (!has3DTrace({ data: [] })) {
    layout.xaxis = Object.assign({}, axisBox, layout.xaxis || {});
    layout.yaxis = Object.assign({}, axisBox, layout.yaxis || {});
  }
  return layout;
}

function renderPlotlyCard(parent, titleText, spec) {
  const h3 = document.createElement("h3");
  h3.textContent = titleText;
  const card = document.createElement("div");
  card.className = "plot-card";
  const box = document.createElement("div");
  const is3D = has3DTrace(spec);
  box.className = "plot-box" + (is3D ? " plot-3d" : "");
  card.appendChild(box);
  parent.append(h3, card);
  if (window.Plotly) {
    const cloned = structuredClone(spec);
    const layout = is3D
      ? Object.assign(
          {
            paper_bgcolor: "#ffffff",
            plot_bgcolor: "#ffffff",
            font: { family: '"Times New Roman", Georgia, serif', size: 12, color: "#111827" },
            margin: { t: 42, r: 16, l: 16, b: 16 },
            autosize: true,
          },
          cloned.layout || {}
        )
      : academicLayout(cloned.layout);
    delete layout.width;
    layout.autosize = true;
    Plotly.newPlot(box, cloned.data || [], layout, { responsive: true });
  }
}

function findFlowSummary() {
  for (const n of data.nodes) {
    if (n.info && Array.isArray(n.info.rg_flow_summary) && n.info.rg_flow_summary.length) {
      return n.info.rg_flow_summary;
    }
  }
  return null;
}

function findNodeForCycle(cycleIdx) {
  const upscale = data.nodes.find((n) => nodeCycle(n) === cycleIdx && n.name === "upscale");
  if (upscale) return upscale;
  const wannier = data.nodes.find((n) => nodeCycle(n) === cycleIdx && n.name === "wannier");
  if (wannier) return wannier;
  return data.nodes.find((n) => nodeCycle(n) === cycleIdx) || data.nodes[0];
}

function renderFlowOverview(container) {
  const flow = findFlowSummary();
  const h2 = document.createElement("h2");
  h2.textContent = "RG Flow Overview";
  const sub = document.createElement("div");
  sub.className = "path-line";
  sub.textContent = "Global trajectory across renormalization cycles (click any table row to inspect that cycle).";
  container.append(h2, sub);

  if (!flow || !flow.length) {
    const p = document.createElement("p");
    p.className = "empty";
    p.textContent = "No rg_flow_summary recorded yet. Flow curves appear once at least one cycle completes or summary is attached.";
    container.appendChild(p);
    return;
  }

  const latest = flow[flow.length - 1];
  const anyError = data.nodes.find((n) => n.error);
  const statusLabel = anyError
    ? (anyError.error.interrupted || anyError.error.type === "KeyboardInterrupt" ? "INTERRUPTED" : "ERROR")
    : "OK";
  const topoVal = latest.courier_Z2 !== undefined && latest.courier_Z2 !== "—"
    ? formatScalar(latest.courier_Z2)
    : (latest.chern !== undefined ? formatScalar(latest.chern) : "—");
  const symVal = latest.d3d_err !== undefined ? formatScalar(latest.d3d_err) : formatScalar(latest.sym_err);

  const strip = document.createElement("div");
  strip.className = "metric-strip";
  const metrics = [
    ["Cycles", String(Math.max(0, flow.length - 1))],
    ["Latest Gap", formatScalar(latest.upscale_gap ?? latest.direct_gap)],
    ["g / bw", formatScalar(latest["gap / width"])],
    ["Topology", topoVal],
    ["Symmetry Err", symVal],
    ["Status", statusLabel],
  ];
  for (const [lbl, val] of metrics) {
    const cell = document.createElement("div");
    cell.className = "metric-cell";
    const lDiv = document.createElement("div");
    lDiv.className = "metric-label";
    lDiv.textContent = lbl;
    const vDiv = document.createElement("div");
    vDiv.className = "metric-val";
    vDiv.textContent = val;
    cell.append(lDiv, vDiv);
    strip.appendChild(cell);
  }
  container.appendChild(strip);

  const xs = flow.map((_, i) => i);
  const grid = document.createElement("div");
  grid.className = "overview-grid";
  container.appendChild(grid);

  if (window.Plotly) {
    // 1) Gap & g/bw curve
    const gapY = flow.map((r) => (typeof (r.upscale_gap ?? r.direct_gap) === "number" ? (r.upscale_gap ?? r.direct_gap) : null));
    const gbwY = flow.map((r) => (typeof r["gap / width"] === "number" ? r["gap / width"] : null));
    const card1 = document.createElement("div");
    grid.appendChild(card1);
    renderPlotlyCard(card1, "Direct Gap & Gap-to-Bandwidth", {
      data: [
        { type: "scatter", mode: "lines+markers", name: "gap", x: xs, y: gapY, line: { color: "#1d4ed8", width: 2 }, marker: { size: 6 } },
        { type: "scatter", mode: "lines+markers", name: "g/bw", x: xs, y: gbwY, yaxis: "y2", line: { color: "#b45309", width: 2, dash: "dash" }, marker: { size: 6, symbol: "square" } },
      ],
      layout: {
        xaxis: { title: { text: "RG Cycle" }, dtick: 1 },
        yaxis: { title: { text: "Direct gap" } },
        yaxis2: {
          title: { text: "g / bw" },
          overlaying: "y",
          side: "right",
          showline: true,
          linecolor: "#111827",
          ticks: "inside",
        },
        legend: { orientation: "h", y: 1.12, x: 0 },
      },
    });

    // 2) Coupling & Localization length xi_H
    const xiY = flow.map((r) => (typeof r.xi === "number" ? r.xi : null));
    const couplingKeys = ["t_111", "t_soc", "t1_nn", "t2_nnn_im", "t_perp"].filter((k) =>
      flow.some((r) => typeof r[k] === "number")
    );
    const colors = ["#111827", "#b91c1c", "#0f766e", "#6d28d9", "#be185d"];
    const traces2 = couplingKeys.map((k, idx) => ({
      type: "scatter",
      mode: "lines+markers",
      name: k,
      x: xs,
      y: flow.map((r) => (typeof r[k] === "number" ? Math.abs(r[k]) : null)),
      line: { color: colors[idx % colors.length], width: 1.8 },
      marker: { size: 5 },
    }));
    if (xiY.some((v) => v !== null)) {
      traces2.push({
        type: "scatter",
        mode: "lines+markers",
        name: "ξ_H",
        x: xs,
        y: xiY,
        yaxis: "y2",
        line: { color: "#1d4ed8", width: 2, dash: "dot" },
        marker: { size: 6, symbol: "diamond" },
      });
    }
    if (traces2.length) {
      const card2 = document.createElement("div");
      grid.appendChild(card2);
      renderPlotlyCard(card2, "Couplings & Localization Length ξ_H", {
        data: traces2,
        layout: {
          xaxis: { title: { text: "RG Cycle" }, dtick: 1 },
          yaxis: { title: { text: "|Coupling|" } },
          yaxis2: {
            title: { text: "ξ_H" },
            overlaying: "y",
            side: "right",
            showline: true,
            linecolor: "#111827",
            ticks: "inside",
          },
          legend: { orientation: "h", y: 1.14, x: 0 },
        },
      });
    }
  }

  // Clickable booktabs cycle summary table
  const h3 = document.createElement("h3");
  h3.textContent = "Cycle Summary Table";
  container.appendChild(h3);

  const tblWrap = matrixTable(flow.map((r, idx) => [String(idx), r]), "cycle");
  const trs = tblWrap.querySelectorAll("tbody tr");
  trs.forEach((tr, idx) => {
    tr.className = "clickable-row";
    tr.title = "Click to inspect Cycle " + idx;
    tr.addEventListener("click", () => {
      const target = findNodeForCycle(idx);
      selectNode(target.id, { fromTree: false });
    });
  });
  container.appendChild(tblWrap);
}

function renderInspector(container, node) {
  const title = document.createElement("h2");
  title.textContent = node.label || node.name;
  const pathLine = document.createElement("div");
  pathLine.className = "path-line";
  pathLine.textContent = "path: " + (node.path || node.name) + " · cycle " + nodeCycle(node) + " · depth " + node.depth;
  container.append(title, pathLine);

  const subTabs = document.createElement("div");
  subTabs.className = "sub-tabs";
  const tabDefs = [
    ["summary", "Summary"],
    ["decay", "Decay & MV"],
    ["figures", "Figures" + (node.plots && node.plots.length ? " (" + node.plots.length + ")" : "")],
    ["raw", "Raw"],
  ];
  for (const [id, label] of tabDefs) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "sub-tab-btn" + (inspectorTab === id ? " active" : "");
    btn.textContent = label;
    btn.addEventListener("click", () => {
      inspectorTab = id;
      renderRight();
    });
    subTabs.appendChild(btn);
  }
  container.appendChild(subTabs);

  if (inspectorTab === "summary") {
    renderSummaryTab(container, node);
  } else if (inspectorTab === "decay") {
    renderDecayTab(container, node);
  } else if (inspectorTab === "figures") {
    renderFiguresTab(container, node);
  } else {
    const pre = document.createElement("pre");
    pre.className = "raw-json";
    pre.textContent = JSON.stringify(
      { id: node.id, path: node.path, cycle: nodeCycle(node), step: node.step, tensors: node.tensors, error: node.error, info: node.info },
      null,
      2
    );
    container.appendChild(pre);
  }
}

function renderSummaryTab(container, node) {
  if (node.error) {
    const isStop = node.error.interrupted || node.error.type === "KeyboardInterrupt";
    const card = document.createElement("div");
    card.className = "error-card";
    const head = document.createElement("div");
    head.className = "error-head";
    const tag = document.createElement("span");
    tag.className = "error-tag";
    tag.textContent = isStop ? "STOP / INTERRUPTED" : "ERROR";
    const errType = document.createElement("span");
    const stageSuffix = node.error.stage ? "  (stage: " + node.error.stage + ")" : "";
    errType.textContent = (node.error.type || "Exception") + stageSuffix;
    head.append(tag, errType);
    card.appendChild(head);

    const msg = document.createElement("div");
    msg.className = "error-msg";
    msg.textContent = node.error.message || (isStop ? "Interrupted by user." : "Unknown error");
    card.appendChild(msg);

    if (node.error.traceback) {
      const pre = document.createElement("pre");
      pre.className = "error-trace";
      pre.textContent = node.error.traceback;
      card.appendChild(pre);
    }
    container.appendChild(card);
  }

  if (node.resumed_anchor) {
    const banner = document.createElement("div");
    banner.className = "resumed-banner";
    const fromStep = node.info && node.info.resumed_from_step ? node.info.resumed_from_step : "saved layer";
    const fromPath = node.info && node.info.resumed_from ? " from " + node.info.resumed_from : "";
    banner.textContent = "Resumed Anchor — execution continued after " + fromStep + fromPath + ".";
    container.appendChild(banner);
  }

  const overview = [];
  if (node.step) {
    overview.push(["step", node.step.method + " · " + node.step.impl]);
    overview.push(["kind", node.step.kind]);
    overview.push(["parameters", node.step.params]);
  }
  for (const item of node.tensors || []) {
    const spaces = item.dims && item.dims.length ? "  (" + item.dims.join(", ") + ")" : "";
    overview.push(["tensor " + item.key, item.shape.join(" × ") + spaces]);
  }
  if (overview.length) {
    const h3 = document.createElement("h3");
    h3.textContent = "Block & Tensors";
    container.append(h3, kvTable(overview));
  }

  const scalars = [];
  const tables = [];
  for (const [key, value] of Object.entries(node.info || {})) {
    if (DECAY_MV_KEYS.has(key)) continue;
    if (value && typeof value === "object" && value.image) continue;
    if (isRowTable(value)) {
      tables.push([key, matrixTable(value.map((r, i) => [String(i), r]), null)]);
    } else if (isDictOfDicts(value)) {
      tables.push([key, matrixTable(Object.entries(value), "key")]);
    } else if (value && typeof value === "object" && !Array.isArray(value)) {
      tables.push([key, kvTable(Object.entries(value))]);
    } else {
      scalars.push([key, value]);
    }
  }

  if (scalars.length) {
    const h3 = document.createElement("h3");
    h3.textContent = "Recorded Summary";
    container.append(h3, kvTable(scalars));
  }
  for (const [name, tblElem] of tables) {
    const h3 = document.createElement("h3");
    h3.textContent = name.replace(/_/g, " ");
    container.append(h3, tblElem);
  }
}

function renderDecayTab(container, node) {
  const info = node.info || {};
  const entries = Object.entries(info).filter(([key]) => DECAY_MV_KEYS.has(key));
  if (!entries.length) {
    const p = document.createElement("p");
    p.className = "empty";
    p.textContent = "No Decay or Wannier MV diagnostics recorded on this node.";
    container.appendChild(p);
    return;
  }
  for (const [key, value] of entries) {
    const h3 = document.createElement("h3");
    h3.textContent = key.replace(/_/g, " ");
    container.appendChild(h3);
    if (value && typeof value === "object" && !Array.isArray(value) && key === "hopping_decay") {
      const scalars = [];
      const subSections = [];
      for (const [subKey, subVal] of Object.entries(value)) {
        if (subVal && typeof subVal === "object") {
          subSections.push([subKey, subVal]);
        } else {
          scalars.push([subKey, subVal]);
        }
      }
      if (scalars.length) container.appendChild(kvTable(scalars));
      for (const [subKey, subVal] of subSections) {
        const det = document.createElement("details");
        det.className = "nested-box";
        det.open = subKey === "bonds" || subKey === "shells";
        const sum = document.createElement("summary");
        sum.textContent = subKey.replace(/_/g, " ") + " (" + formatScalar(subVal) + ")";
        const body = document.createElement("div");
        body.className = "nested-body";
        body.appendChild(renderStructuredValue(subVal));
        det.append(sum, body);
        container.appendChild(det);
      }
    } else {
      container.appendChild(renderStructuredValue(value));
    }
  }
}

function renderFiguresTab(container, node) {
  const images = [];
  for (const [key, value] of Object.entries(node.info || {})) {
    if (value && typeof value === "object" && value.image) {
      images.push([key, value]);
    }
  }
  const plots = node.plots || [];
  if (!images.length && !plots.length) {
    const p = document.createElement("p");
    p.className = "empty";
    p.textContent = "No figures recorded on this node.";
    container.appendChild(p);
    return;
  }
  for (const [name, value] of images) {
    const h3 = document.createElement("h3");
    h3.textContent = name.replace(/_/g, " ");
    const image = document.createElement("img");
    image.src = value.image;
    image.alt = value.path || name;
    container.append(h3, image);
  }
  for (const item of plots) {
    renderPlotlyCard(container, item.title, item.spec);
  }
}

function renderRight() {
  record.replaceChildren();

  const topTabs = document.createElement("div");
  topTabs.className = "top-tabs";
  const bar = document.createElement("div");
  bar.className = "tab-bar";

  const inspBtn = document.createElement("button");
  inspBtn.type = "button";
  inspBtn.className = "tab-btn" + (mainView === "inspector" ? " active" : "");
  inspBtn.textContent = "Node Inspector";
  inspBtn.addEventListener("click", () => {
    mainView = "inspector";
    renderRight();
  });

  const ovBtn = document.createElement("button");
  ovBtn.type = "button";
  ovBtn.className = "tab-btn" + (mainView === "overview" ? " active" : "");
  ovBtn.textContent = "Flow Overview";
  ovBtn.addEventListener("click", () => {
    mainView = "overview";
    renderRight();
  });

  bar.append(inspBtn, ovBtn);
  topTabs.appendChild(bar);
  record.appendChild(topTabs);

  if (mainView === "overview") {
    renderFlowOverview(record);
  } else {
    renderInspector(record, byId[selected] || data.nodes[0]);
  }
}

renderTree();
renderMinimap();
renderControls();
renderRight();
</script>
</body>
</html>
"""


def render_payload_html(payload: Mapping[str, Any], *, title: str | None = None) -> str:
    """Render a serialized ``tree-data`` payload dict into a self-contained HTML string."""
    nodes = payload.get("nodes", [])
    root_name = "report"
    if isinstance(nodes, list) and nodes:
        first = nodes[0]
        if isinstance(first, Mapping):
            root_name = str(first.get("name") or "report")
    page_title = title or f"qRG · {root_name}"
    data = json.dumps(payload).replace("</", "<\\/")
    has_plots = False
    if isinstance(nodes, list):
        for item in nodes:
            if not isinstance(item, Mapping):
                continue
            if item.get("plots"):
                has_plots = True
                break
            info = item.get("info")
            if isinstance(info, Mapping) and info.get("rg_flow_summary"):
                has_plots = True
                break
    plotly = _plotly_js() if has_plots else ""
    return (
        _PAGE.replace("__TITLE__", page_title)
        .replace("__DATA__", data)
        .replace("__PLOTLY__", plotly)
    )


def write_report(
    node: Node,
    path: str | Path,
    *,
    selected: Node | str | None = None,
) -> Path:
    """
    Write a self-contained HTML view of the tree rooted at `node` atomically.

    Links show the step that produced each layer, Wannier layers fork into
    ``frozen`` and ``courier`` branches, numerical records are rendered as
    tables, and Plotly figures (both 2D and 3D) are embedded interactively.
    """
    root = node.root()
    nodes = list(_nodes(root))
    if isinstance(selected, Node):
        chosen = _node_id(selected)
    elif isinstance(selected, str) and selected:
        chosen = selected
    else:
        err_entry = next((item["id"] for item in nodes if item.get("error")), None)
        chosen = err_entry or (_latest_leaf(root) if node is root else _node_id(node))
    payload = {"nodes": nodes, "selected": chosen}
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    html_text = render_payload_html(payload, title=f"qRG · {root.name}")
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        temporary.write_text(html_text, encoding="utf-8")
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    root._remember(
        {
            "kind": "export",
            "plot": "report",
            "backend": "html",
            "file": str(destination),
            "path": root.path(),
            "depth": root.depth(),
        }
    )
    return destination


def _nodes(root: Node) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []

    def visit(node: Node, cycle_num: int) -> None:
        step = node.step
        node_id = _node_id(node)
        parent_id = None if node.is_root() else _node_id(node.parent())
        is_wannier_split = "frozen" in node and "courier" in node
        current_cycle = (
            cycle_num + 1 if (not node.is_root() and node._key == "blocking") else cycle_num
        )

        raw_info = dict(node.info)
        error_obj = _normalize_error(raw_info.pop("error", None), step)
        frozen_raw = raw_info.pop("frozen", None) if is_wannier_split else None
        courier_raw = raw_info.pop("courier", None) if is_wannier_split else None

        if is_wannier_split and isinstance(courier_raw, Mapping):
            merged_courier: dict[str, Any] = {**dict(courier_raw), **raw_info}
        else:
            merged_courier = raw_info

        clean_info, plots = _extract_info_and_plots(merged_courier)
        if not plots and error_obj is None and _is_hamiltonian(node):
            fallback = _default_hamiltonian_plot(node.operator(), title=f"{node.name} bands")
            if fallback is not None:
                plots.append(fallback)

        resumed_anchor = bool(clean_info.get("resumed_anchor")) and error_obj is None

        step_dict = (
            None
            if step is None
            else {
                "method": step.method,
                "impl": step.impl,
                "kind": step.kind,
                "params": _plain(dict(step.params)),
            }
        )

        if is_wannier_split:
            frozen_id = f"{node_id}/frozen"
            found.append(
                _frozen_branch_entry(node, parent_id, frozen_id, frozen_raw, current_cycle)
            )
            courier_tensors = [
                item for item in _tensors(node) if item["key"] in {OPERATOR, "courier"}
            ]
            c_label = f"ERROR · courier ({node.name})" if error_obj else f"courier ({node.name})"
            found.append(
                {
                    "id": node_id,
                    "name": node.name,
                    "label": c_label,
                    "path": node.path() or node.name,
                    "depth": node.depth(),
                    "cycle": current_cycle,
                    "parent": parent_id,
                    "role": "error" if error_obj else "courier",
                    "resumed_anchor": resumed_anchor,
                    "frozen_id": frozen_id,
                    "step_edge": None if step is None else _edge_text(step),
                    "edge": _sub_edge("courier", step),
                    "step": step_dict,
                    "tensors": courier_tensors,
                    "badge": _badge(clean_info, error_obj),
                    "error": error_obj,
                    "info": clean_info,
                    "plots": plots,
                }
            )
        else:
            if error_obj is not None:
                is_stop = (
                    bool(error_obj.get("interrupted"))
                    or error_obj.get("type") == "KeyboardInterrupt"
                )
                s_label = f"STOP ({node.name})" if is_stop else f"ERROR ({node.name})"
            else:
                s_label = node.name
            found.append(
                {
                    "id": node_id,
                    "name": node.name,
                    "label": s_label,
                    "path": node.path() or node.name,
                    "depth": node.depth(),
                    "cycle": current_cycle,
                    "parent": parent_id,
                    "role": "error" if error_obj else "standard",
                    "resumed_anchor": resumed_anchor,
                    "frozen_id": None,
                    "step_edge": None,
                    "edge": None if step is None else _edge_text(step),
                    "step": step_dict,
                    "tensors": _tensors(node),
                    "badge": _badge(clean_info, error_obj),
                    "error": error_obj,
                    "info": clean_info,
                    "plots": plots,
                }
            )

        for child in node.children.values():
            visit(child, current_cycle)

    visit(root, 0)
    return found


def _frozen_branch_entry(
    node: Node,
    parent_id: str | None,
    frozen_id: str,
    frozen_raw: Any,
    cycle_num: int,
) -> dict[str, Any]:
    step = node.step
    mapping = dict(frozen_raw) if isinstance(frozen_raw, Mapping) else {}
    if frozen_raw is not None and not isinstance(frozen_raw, Mapping):
        mapping["value"] = frozen_raw
    clean_info, plots = _extract_info_and_plots(mapping)

    frozen_op = _frozen_operator(node)
    tensors: list[dict[str, Any]] = []
    if frozen_op is not None:
        op_shape = _shape(frozen_op)
        if op_shape is not None:
            tensors.append({"key": "H_frozen", "shape": op_shape, "dims": _dim_names(frozen_op)})
    tensors.append(
        {
            "key": "W_frozen",
            "shape": _shape(node["frozen"]) or [],
            "dims": _dim_names(node["frozen"]),
        }
    )

    if not plots and frozen_op is not None:
        fallback = _default_hamiltonian_plot(frozen_op, title="Frozen Wannier bands")
        if fallback is not None:
            plots.append(fallback)

    return {
        "id": frozen_id,
        "name": "frozen",
        "label": f"frozen ({node.name})",
        "path": f"{node.path() or node.name}/frozen",
        "depth": node.depth(),
        "cycle": cycle_num,
        "parent": parent_id,
        "role": "frozen_sibling",
        "resumed_anchor": False,
        "frozen_id": None,
        "step_edge": None,
        "edge": _sub_edge("frozen", step),
        "step": None
        if step is None
        else {
            "method": step.method,
            "impl": step.impl,
            "kind": "frozen subspace",
            "params": _plain(dict(step.params)),
        },
        "tensors": tensors,
        "badge": _badge(clean_info, None),
        "error": None,
        "info": clean_info,
        "plots": plots,
    }


def _normalize_error(raw_err: Any, step: Any) -> dict[str, Any] | None:
    if isinstance(raw_err, Mapping):
        return {
            "type": str(raw_err.get("type", "Exception")),
            "message": str(raw_err.get("message", "")),
            "stage": str(raw_err["stage"]) if raw_err.get("stage") else None,
            "traceback": str(raw_err["traceback"]) if raw_err.get("traceback") else None,
            "interrupted": bool(raw_err.get("interrupted"))
            or str(raw_err.get("type", "")) == "KeyboardInterrupt",
        }
    if raw_err is not None:
        return {
            "type": "Error",
            "message": str(raw_err),
            "stage": None,
            "traceback": None,
            "interrupted": False,
        }
    if step is not None and getattr(step, "kind", None) == "error":
        return {
            "type": "StepError",
            "message": f"Step {step.method!r} ({step.impl}) failed.",
            "stage": None,
            "traceback": None,
            "interrupted": False,
        }
    return None


def _sub_edge(role: str, step: Any) -> str:
    if step is not None:
        recipe = step.params.get(role)
        if isinstance(recipe, str) and recipe:
            return f"{role} isometry ({recipe})"
    return f"{role} isometry"


def _format_chern_badge(value: Any) -> str | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return f"C = {value:+d}" if value != 0 else "C = 0"
    if isinstance(value, float):
        rounded = round(value)
        if abs(value - rounded) < 1e-4:
            return f"C = {rounded:+d}" if rounded != 0 else "C = 0"
        return f"C = {value:.3f}"
    return None


def _badge(info: Mapping[str, Any], error_obj: Mapping[str, Any] | None = None) -> str | None:
    if error_obj is not None:
        err_type = error_obj.get("type") or "Exception"
        if error_obj.get("interrupted") or err_type == "KeyboardInterrupt":
            return f"STOP · {err_type}"
        return f"ERROR · {err_type}"
    parts: list[str] = []
    for key in ("z2", "Z2", "z2_indices"):
        if key in info:
            val = info[key]
            if isinstance(val, list):
                parts.append("Z2 (" + ",".join(str(x) for x in val) + ")")
            else:
                parts.append(f"Z2 {val}")
            break
    if "chern" in info:
        chern_text = _format_chern_badge(info["chern"])
        if chern_text is not None:
            parts.append(chern_text)
    elif "chern_raw" in info:
        chern_text = _format_chern_badge(info["chern_raw"])
        if chern_text is not None:
            parts.append(chern_text)
    gap = info.get("direct_gap")
    if isinstance(gap, (int, float)):
        parts.append(f"gap {gap:.3f}")
    return " · ".join(parts) if parts else None


def _extract_info_and_plots(
    raw: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    clean: dict[str, Any] = {}
    plots: list[dict[str, Any]] = []
    for key, value in raw.items():
        spec = _as_plotly_spec(value)
        if spec is not None:
            plots.append({"title": str(key), "spec": spec})
            continue
        if key == "plots" and isinstance(value, Mapping):
            for plot_title, plot_obj in value.items():
                sub_spec = _as_plotly_spec(plot_obj)
                if sub_spec is not None:
                    plots.append({"title": str(plot_title), "spec": sub_spec})
            continue
        clean[str(key)] = _plain(value)
    return clean, plots


def _as_plotly_spec(value: Any) -> dict[str, Any] | None:
    to_json = getattr(value, "to_json", None)
    to_plotly_json = getattr(value, "to_plotly_json", None)
    if callable(to_json) and callable(to_plotly_json):
        loaded = json.loads(str(to_json()))
        if isinstance(loaded, dict):
            return loaded
    if isinstance(value, Mapping) and "__plotly__" in value:
        inner = value["__plotly__"]
        if isinstance(inner, dict):
            return inner
    return None


def _node_id(node: Node) -> str:
    return node.path() or node.name


def _latest_leaf(root: Node) -> str:
    found = root
    while found.children:
        found = list(found.children.values())[-1]
    return _node_id(found)


def _edge_text(step: Any) -> str:
    pieces = [f"{key} {value}" for key, value in step.params.items() if _short(value)]
    detail = ", ".join(pieces)
    if detail:
        return f"{step.impl}  {detail}"
    return str(step.impl)


def _short(value: Any) -> bool:
    return isinstance(value, (str, int, float)) and not isinstance(value, bool)


def _tensors(node: Node) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for key in node:
        tensor = node[key]
        shape = _shape(tensor)
        items.append(
            {
                "key": key,
                "shape": shape if shape is not None else [],
                "dims": _dim_names(tensor),
            }
        )
    return items


def _dim_names(value: Any) -> list[str]:
    dims = getattr(value, "dims", None)
    if not isinstance(dims, tuple):
        return []
    return [type(dim).__name__ for dim in dims]


def _shape(value: Any) -> list[int] | None:
    data = getattr(value, "data", None)
    shape = getattr(data, "shape", None)
    if shape is None:
        return None
    return [int(size) for size in shape]


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, Path):
        return _file(value)
    if isinstance(value, str):
        candidate = Path(value)
        if candidate.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"} and candidate.is_file():
            return _file(candidate)
        return value
    if isinstance(value, bool) or value is None or isinstance(value, (int, float)):
        return value
    return str(value)


def _is_hamiltonian(node: Node) -> bool:
    try:
        operator = node.operator()
    except Exception:
        return False
    data = getattr(operator, "data", None)
    return getattr(data, "ndim", None) == 3


def _frozen_operator(node: Node) -> Any:
    if node.is_root() or not _is_hamiltonian(node.parent()):
        return None
    try:
        from .rg import project

        return project(node.parent().operator(), node["frozen"])
    except Exception:
        return None


def _default_hamiltonian_plot(operator: Any, *, title: str) -> dict[str, Any] | None:
    plot_fn = getattr(operator, "plot", None)
    if callable(plot_fn):
        try:
            fig = plot_fn("bandstructure", backend="plotly", show=False, title=title)
            update = getattr(fig, "update_layout", None)
            if callable(update):
                update(showlegend=False)
            spec = _as_plotly_spec(fig)
            if spec is not None:
                return {"title": title, "spec": spec}
        except Exception:
            pass
    return _fallback_line_cut(operator, title=title)


def _fallback_line_cut(operator: Any, *, title: str) -> dict[str, Any] | None:
    data = getattr(operator, "data", None)
    dims = getattr(operator, "dims", None)
    if data is None or getattr(data, "ndim", None) != 3 or not dims:
        return None
    try:
        elements = list(dims[0].elements())
    except Exception:
        return None
    coordinates: list[tuple[int, list[float]]] = []
    for index, momentum in enumerate(elements):
        rep = momentum.rep
        fractional: list[float] = []
        for row in range(int(rep.rows)):
            value = float(rep[row, 0]) % 1.0
            fractional.append(0.0 if value > 1.0 - 1e-8 else value)
        coordinates.append((index, fractional))
    if len(coordinates) < 2:
        return None
    dimension = len(coordinates[0][1])

    def on_axis(axis: int) -> list[tuple[int, list[float]]]:
        kept = []
        for index, fractional in coordinates:
            others = (fractional[i] for i in range(dimension) if i != axis)
            if all(min(value, 1.0 - value) < 1e-6 for value in others):
                kept.append((index, fractional))
        kept.sort(key=lambda item: item[1][axis])
        return kept

    axis = max(range(dimension), key=lambda number: len(on_axis(number)))
    chosen = on_axis(axis)
    if len(chosen) < 2:
        return None
    import qten

    spectrum = qten.linalg.eigvalsh(operator).data.real.detach().cpu()
    values = spectrum[[item[0] for item in chosen]]
    names = ("kx", "ky", "kz")
    xlabel = names[axis] if axis < len(names) else f"k{axis}"
    traces = [
        {
            "type": "scatter",
            "mode": "lines",
            "x": [item[1][axis] for item in chosen],
            "y": band,
            "line": {"color": "#111827", "width": 1.4},
        }
        for band in values.transpose(0, 1).tolist()
    ]
    return {
        "title": title,
        "spec": {
            "data": traces,
            "layout": {
                "title": {"text": title},
                "xaxis": {"title": {"text": xlabel}},
                "yaxis": {"title": {"text": "Energy"}},
                "showlegend": False,
            },
        },
    }


def _plotly_js() -> str:
    try:
        import plotly
    except ImportError:
        return ""
    script = Path(plotly.__file__).resolve().parent / "package_data" / "plotly.min.js"
    if not script.is_file():
        return ""
    return script.read_text(encoding="utf-8")


def _file(path: Path) -> dict[str, str]:
    suffix = path.suffix.lower()
    if suffix == ".png":
        media = "image/png"
    elif suffix in {".jpg", ".jpeg"}:
        media = "image/jpeg"
    elif suffix == ".webp":
        media = "image/webp"
    else:
        return {"path": str(path)}
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"path": str(path), "image": f"data:{media};base64,{encoded}"}
