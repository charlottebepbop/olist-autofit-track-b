"""FastAPI triggerable service + single-page web UI for Olist late-delivery risk scoring."""
from __future__ import annotations

import io
import json
import os
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse

from app.model import (
    FEATURE_COLUMNS,
    MODEL_METADATA,
    SAMPLE_CSV,
    THRESHOLDS,
    InferenceError,
    InferenceTimeoutError,
    MissingTokenError,
    load_saved_demo,
    score_dataframe,
)

app = FastAPI(
    title="Olist Late-Delivery Risk Scorer (Autofit Track B)",
    description="Triggerable SLA risk API & UI powered by Prior Labs Autofit + TabPFN-4.",
    version="1.0.0",
)

INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Olist Late-Delivery Risk Scorer · Autofit + TabPFN-4</title>
<style>
  :root { --bg:#0f172a; --card:#1e293b; --border:#334155; --text:#f1f5f9; --muted:#94a3b8;
          --high:#ef4444; --med:#f59e0b; --low:#10b981; --accent:#38bdf8; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:Inter,system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); line-height:1.45; }
  .wrap { max-width:1160px; margin:0 auto; padding:28px 20px 60px; }
  header { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:flex-end; gap:12px; margin-bottom:22px; border-bottom:1px solid var(--border); padding-bottom:16px; }
  h1 { margin:0; font-size:22px; letter-spacing:-0.02em; }
  .sub { color:var(--muted); font-size:13px; margin-top:4px; }
  .pill { background:#0b2538; color:var(--accent); border:1px solid #164e63; padding:5px 10px; border-radius:999px; font-size:12px; font-family:ui-monospace,monospace; }
  .controls { display:grid; grid-template-columns:1fr auto auto; gap:12px; align-items:stretch; margin-bottom:20px; }
  @media (max-width:860px){ .controls{ grid-template-columns:1fr; } }
  .drop { border:2px dashed var(--border); border-radius:12px; padding:16px 18px; background:var(--card); cursor:pointer; transition:.15s; display:flex; align-items:center; justify-content:space-between; gap:12px; }
  .drop.drag { border-color:var(--accent); background:#172554; }
  .drop input { display:none; }
  .btn { background:var(--accent); color:#082f49; border:0; border-radius:10px; padding:12px 16px; font-weight:700; font-size:14px; cursor:pointer; transition:.15s; }
  .btn:hover { filter:brightness(1.08); }
  .btn:disabled { opacity:.5; cursor:wait; }
  .btn-demo { background:#10b981; color:#052e16; border:0; border-radius:10px; padding:12px 16px; font-weight:700; font-size:14px; cursor:pointer; transition:.15s; }
  .btn-demo:hover { filter:brightness(1.08); }
  .btn-demo:disabled { opacity:.5; cursor:wait; }
  .btn-sec { background:transparent; color:var(--text); border:1px solid var(--border); padding:8px 12px; font-size:13px; font-weight:600; border-radius:8px; cursor:pointer; }
  .btn-sec.active { border-color:var(--accent); color:var(--accent); }
  .status { margin-bottom:16px; font-size:13px; color:var(--muted); min-height:20px; }
  .status.err { color:#fca5a5; }
  .kpis { display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-bottom:18px; }
  @media (max-width:720px){ .kpis{ grid-template-columns:repeat(2,1fr); } }
  .kpi { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px 16px; }
  .kpi .lbl { color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.04em; }
  .kpi .val { font-size:26px; font-weight:700; margin-top:4px; }
  .kpi.high .val { color:var(--high); } .kpi.med .val { color:var(--med); }
  .alert-box { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px 16px; margin-bottom:18px; }
  .alert-head { display:flex; justify-content:space-between; align-items:center; margin-bottom:8px; font-size:13px; color:var(--muted); }
  pre { margin:0; white-space:pre-wrap; font-family:ui-monospace,SFMono-Regular,monospace; font-size:12.5px; color:#e2e8f0; }
  .toolbar { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; margin-bottom:10px; }
  .filters { display:flex; gap:6px; flex-wrap:wrap; }
  .tbl-wrap { background:var(--card); border:1px solid var(--border); border-radius:10px; overflow:auto; max-height:540px; }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th,td { padding:10px 12px; text-align:left; border-bottom:1px solid var(--border); }
  th { position:sticky; top:0; background:#162032; color:var(--muted); font-weight:600; font-size:12px; text-transform:uppercase; }
  .badge { display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; text-transform:uppercase; }
  .badge.high { background:rgba(239,68,68,.18); color:#fca5a5; }
  .badge.medium { background:rgba(245,158,11,.18); color:#fcd34d; }
  .badge.low { background:rgba(16,185,129,.18); color:#6ee7b7; }
  .bar { width:72px; height:6px; background:#0f172a; border-radius:4px; overflow:hidden; display:inline-block; vertical-align:middle; margin-right:6px; }
  .bar > i { display:block; height:100%; background:var(--accent); }
  .bar.high > i { background:var(--high); } .bar.medium > i { background:var(--med); } .bar.low > i { background:var(--low); }
  .mono { font-family:ui-monospace,monospace; font-size:12px; }
  .hidden { display:none; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Olist Late-Delivery Risk Scorer</h1>
      <div class="sub">Predict late e-commerce deliveries at order approval · Triggerable API + n8n SLA alerts without Claude Code</div>
    </div>
    <div class="pill" id="model-pill">Autofit 15ae99 · 002_structural_feats · ROC-AUC 0.8154 · Top-10% Recall 42.98%</div>
  </header>

  <div class="controls">
    <label class="drop" id="dropzone">
      <div>
        <strong>Drop a 25-feature Olist CSV here</strong> or click to browse
        <div class="sub">Requires the 25 approval-time feature columns listed in README.md (optional order_id)</div>
      </div>
      <span class="btn-sec">Choose CSV</span>
      <input type="file" id="file-input" accept=".csv,text/csv" />
    </label>
    <button class="btn-demo" id="demo-btn">Replay saved demo (no API key required)</button>
    <button class="btn" id="sample-btn">Live score 100 sample orders</button>
  </div>

  <div class="status" id="status">Ready. Click "Replay saved demo (no API key required)" to inspect the saved 100-order output offline, or run live scoring with a local Autofit session and TABPFN_TOKEN.</div>

  <div id="results" class="hidden">
    <div class="kpis">
      <div class="kpi"><div class="lbl">Orders scored</div><div class="val" id="k-total">0</div></div>
      <div class="kpi high"><div class="lbl">High risk (&ge; 19.2%)</div><div class="val" id="k-high">0</div></div>
      <div class="kpi med"><div class="lbl">Medium risk (9.8-19.2%)</div><div class="val" id="k-med">0</div></div>
      <div class="kpi"><div class="lbl">Mean late prob</div><div class="val" id="k-mean">0%</div></div>
    </div>

    <div class="alert-box">
      <div class="alert-head">
        <span>Slack / Webhook Alert Preview (n8n-ready <code>alert_summary</code>)</span>
        <button class="btn-sec" id="copy-alert">Copy Slack text</button>
      </div>
      <pre id="alert-pre"></pre>
    </div>

    <div class="toolbar">
      <div class="filters">
        <button class="btn-sec active" data-tier="all">All</button>
        <button class="btn-sec" data-tier="high">High</button>
        <button class="btn-sec" data-tier="medium">Medium</button>
        <button class="btn-sec" data-tier="low">Low</button>
      </div>
      <button class="btn-sec" id="dl-csv">Download scored CSV</button>
    </div>

    <div class="tbl-wrap">
      <table>
        <thead>
          <tr><th>Order ID</th><th>Late Prob</th><th>Tier</th><th>Route</th><th>Est. Lead</th><th>Category</th><th>Operational Flags</th></tr>
        </thead>
        <tbody id="tbody"></tbody>
      </table>
    </div>
  </div>
</div>
<script>
var lastData = null, activeTier = "all";
function esc(s) {
  return String(s === null || s === undefined ? "" : s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}
function el(id) { return document.getElementById(id); }
function setStatus(msg, isErr) { el("status").textContent = msg; el("status").className = "status" + (isErr ? " err" : ""); }

function getFlags(r) {
  return r.operational_flags || r.risk_drivers || [];
}

function render(data) {
  lastData = data;
  el("results").classList.remove("hidden");
  el("k-total").textContent = data.summary.total_orders;
  el("k-high").textContent = data.summary.high_risk_count;
  el("k-med").textContent = data.summary.medium_risk_count;
  el("k-mean").textContent = (data.summary.mean_late_probability * 100).toFixed(1) + "%";
  el("alert-pre").textContent = data.alert_summary;
  renderTable();
}

function renderTable() {
  if (!lastData) return;
  var rows = activeTier === "all" ? lastData.predictions : lastData.predictions.filter(function(r) { return r.risk_tier === activeTier; });
  el("tbody").innerHTML = rows.map(function(r) {
    var pct = (r.late_probability * 100).toFixed(1);
    var w = Math.min(100, Math.round(r.late_probability * 100));
    var lead = r.estimated_lead_days !== null ? r.estimated_lead_days + "d" : "-";
    return '<tr>' +
      '<td class="mono">' + esc(String(r.order_id).slice(0, 12)) + '</td>' +
      '<td class="mono"><span class="bar ' + esc(r.risk_tier) + '"><i style="width:' + w + '%"></i></span>' + pct + '%</td>' +
      '<td><span class="badge ' + esc(r.risk_tier) + '">' + esc(r.risk_tier) + '</span></td>' +
      '<td class="mono">' + esc(r.seller_state) + '&rarr;' + esc(r.customer_state) + '</td>' +
      '<td>' + esc(lead) + '</td>' +
      '<td>' + esc(r.product_category) + '</td>' +
      '<td>' + esc(getFlags(r).join(" · ")) + '</td>' +
      '</tr>';
  }).join("");
}

async function runScore(fetchPromise, label, isReplay) {
  el("sample-btn").disabled = true;
  el("demo-btn").disabled = true;
  setStatus(isReplay ? "Loading saved 100-order demo from reports/sample-score-response.json..." : "Scoring " + label + " via Autofit session 15ae99 (TabPFN-4 API)...");
  try {
    var res = await fetchPromise;
    var body = await res.json();
    if (!res.ok) throw new Error(body.detail || ("HTTP " + res.status));
    render(body);
    var prefix = isReplay ? "Replayed saved demo (" : "Scored ";
    var suffix = isReplay ? " orders, offline): " : " orders: ";
    setStatus(prefix + body.summary.total_orders + suffix + body.summary.high_risk_count + " high-risk, " + body.summary.medium_risk_count + " medium-risk.");
  } catch (e) {
    setStatus("Error: " + e.message, true);
  } finally {
    el("sample-btn").disabled = false;
    el("demo-btn").disabled = false;
  }
}

el("demo-btn").onclick = function() { runScore(fetch("/demo-saved"), "saved demo", true); };
el("sample-btn").onclick = function() { runScore(fetch("/score-sample", { method: "POST" }), "100 sample Olist orders", false); };

function uploadFile(file) {
  if (!file) return;
  var fd = new FormData();
  fd.append("file", file);
  runScore(fetch("/score", { method: "POST", body: fd }), file.name, false);
}

el("file-input").onchange = function(e) { uploadFile(e.target.files[0]); };
var dz = el("dropzone");
dz.ondragover = function(e) { e.preventDefault(); dz.classList.add("drag"); };
dz.ondragleave = function() { dz.classList.remove("drag"); };
dz.ondrop = function(e) { e.preventDefault(); dz.classList.remove("drag"); uploadFile(e.dataTransfer.files[0]); };

document.querySelectorAll(".filters button").forEach(function(btn) {
  btn.onclick = function() {
    document.querySelectorAll(".filters button").forEach(function(b) { b.classList.remove("active"); });
    btn.classList.add("active");
    activeTier = btn.dataset.tier;
    renderTable();
  };
});

el("copy-alert").onclick = function() {
  if (!lastData) return;
  navigator.clipboard.writeText(lastData.alert_summary);
  el("copy-alert").textContent = "Copied!";
  setTimeout(function() { el("copy-alert").textContent = "Copy Slack text"; }, 1500);
};

el("dl-csv").onclick = function() {
  if (!lastData) return;
  var cols = ["order_id","late_probability","risk_tier","seller_state","customer_state","estimated_lead_days","product_category","operational_flags"];
  var lines = [cols.join(",")].concat(lastData.predictions.map(function(r) {
    return cols.map(function(c) { return JSON.stringify(c === "operational_flags" ? getFlags(r).join("; ") : (r[c] == null ? "" : r[c])); }).join(",");
  }));
  var blob = new Blob([lines.join("\\n")], { type: "text/csv" });
  var a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "olist_scored_orders.csv";
  a.click();
};
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return INDEX_HTML


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        # Reports only whether a token is set (never its value). Remove if /health is exposed publicly.
        "token_configured": bool(os.environ.get("TABPFN_TOKEN", "").strip()),
        "model": MODEL_METADATA,
        "thresholds": THRESHOLDS,
        "required_feature_columns": FEATURE_COLUMNS,
    }


@app.get("/demo-saved")
def demo_saved() -> dict[str, Any]:
    try:
        return load_saved_demo()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _handle_score(df: pd.DataFrame) -> dict[str, Any]:
    try:
        return score_dataframe(df)
    except MissingTokenError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except InferenceTimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except InferenceError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


MAX_BODY_BYTES = 5 * 1024 * 1024  # 5 MB


def _check_size(n: int) -> None:
    if n > MAX_BODY_BYTES:
        raise HTTPException(status_code=413, detail=f"Request body too large (limit {MAX_BODY_BYTES} bytes).")


@app.post("/score")
async def score(request: Request) -> dict[str, Any]:
    declared = request.headers.get("content-length")
    if declared and declared.isdigit():
        _check_size(int(declared))
    content_type = (request.headers.get("content-type") or "").lower()
    if "multipart/form-data" in content_type:
        form = await request.form()
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(status_code=400, detail="Expected multipart field 'file' with a CSV upload.")
        raw = await upload.read()
        _check_size(len(raw))
        try:
            df = pd.read_csv(io.BytesIO(raw))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid CSV: {exc}") from exc
    elif "text/csv" in content_type:
        raw = await request.body()
        _check_size(len(raw))
        try:
            df = pd.read_csv(io.BytesIO(raw))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid CSV: {exc}") from exc
    else:
        try:
            body = await request.body()
            _check_size(len(body))
            payload = json.loads(body)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Expected multipart CSV or JSON body: {exc}") from exc
        rows = payload.get("orders") if isinstance(payload, dict) else payload
        if not isinstance(rows, list) or not rows:
            raise HTTPException(status_code=400, detail="JSON body must be a non-empty list or {'orders': [...]}.")
        df = pd.DataFrame(rows)

    return _handle_score(df)


@app.post("/score-sample")
def score_sample() -> dict[str, Any]:
    if not SAMPLE_CSV.exists():
        raise HTTPException(status_code=404, detail="Sample CSV not found.")
    df = pd.read_csv(SAMPLE_CSV)
    return _handle_score(df)
