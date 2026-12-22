"""Inference wrapper around the selected Autofit CLI session (15ae99, 002_structural_feats).

Invokes Autofit's saved model via the 'autofit predict' CLI without opening Claude Code.
Live inference requires TABPFN_TOKEN and a local fitted Autofit session.
Saved demo replay reads reports/sample-score-response.json with zero API calls.
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import tempfile
from typing import Any

import pandas as pd

SCORING_TIMEOUT_S = 180  # keep below the n8n HTTP timeout (200000 ms)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SAMPLE_CSV = REPO_ROOT / "data" / "sample_incoming_orders.csv"
SAVED_DEMO_JSON = REPO_ROOT / "reports" / "sample-score-response.json"

SESSION_ID = os.environ.get("AUTOFIT_SESSION_ID", "15ae99")
EXPERIMENT_NUMBER = os.environ.get("AUTOFIT_EXPERIMENT", "2")
_EXPERIMENT_NAMES = {"2": "002_structural_feats"}
EXPERIMENT_NAME = _EXPERIMENT_NAMES.get(EXPERIMENT_NUMBER, f"experiment_{EXPERIMENT_NUMBER}")

# Verified holdout metrics on data/test_temporal.csv (18,603 June-Aug 2018 orders, 1,019 late)
MODEL_METADATA: dict[str, Any] = {
    "session_id": SESSION_ID,
    "experiment_number": int(EXPERIMENT_NUMBER),
    "experiment_name": EXPERIMENT_NAME,
    "autofit_interface": "CLI (autofit 0.1.2)",
    "holdout_rows": 18603,
    "holdout_late_orders": 1019,
    "holdout_base_rate": 0.0548,
    "holdout_average_precision": 0.2192,
    "holdout_roc_auc": 0.8154,
    "top_10pct_recall": 0.4298,
    "top_10pct_positives_caught": 438,
    "top_10pct_lift": 4.30,
}

# Fixed probability thresholds derived from holdout percentiles (p90 = 0.1918, p70 = 0.0980)
THRESHOLDS: dict[str, float] = {
    "high_min_proba": 0.1918,
    "medium_min_proba": 0.0980,
}

FEATURE_COLUMNS: list[str] = [
    "purchase_month",
    "purchase_dow",
    "purchase_hour",
    "approval_delay_hours",
    "estimated_lead_days",
    "shipping_limit_days",
    "n_items",
    "n_products",
    "n_sellers",
    "total_price",
    "total_freight",
    "freight_to_price",
    "total_weight_g",
    "total_volume_cm3",
    "max_item_weight_g",
    "avg_photos_qty",
    "product_category",
    "customer_state",
    "customer_zip3",
    "seller_state",
    "seller_zip3",
    "same_state",
    "payment_type",
    "payment_installments",
    "n_payments",
]

REMOTE_STATES = {"AM", "AP", "AC", "RO", "RR", "PA", "TO", "MA", "PI", "CE", "RN", "PB", "PE", "AL", "SE", "BA"}


class MissingTokenError(RuntimeError):
    """Raised when TABPFN_TOKEN is not set in the runtime environment."""


class InferenceError(RuntimeError):
    """Raised when Autofit prediction fails."""


class InferenceTimeoutError(InferenceError):
    """Raised when autofit predict exceeds the scoring timeout."""


def _find_autofit_bin() -> str:
    venv_bin = REPO_ROOT / ".venv" / "bin" / "autofit"
    if venv_bin.exists():
        return str(venv_bin)
    found = shutil.which("autofit")
    if found:
        return found
    raise InferenceError("autofit CLI binary not found in .venv/bin or PATH")


def classify_tier(prob: float) -> str:
    if prob >= THRESHOLDS["high_min_proba"]:
        return "high"
    if prob >= THRESHOLDS["medium_min_proba"]:
        return "medium"
    return "low"


def extract_operational_flags(row: pd.Series) -> list[str]:
    """Return rule-based operational flags for ops triage (separate from model attributions)."""
    flags: list[str] = []
    s_state = str(row.get("seller_state") or "").upper()
    c_state = str(row.get("customer_state") or "").upper()
    if s_state and c_state and s_state != c_state:
        if c_state in REMOTE_STATES:
            flags.append(f"Remote cross-state route ({s_state}->{c_state})")
        else:
            flags.append(f"Cross-state route ({s_state}->{c_state})")
    lead = row.get("estimated_lead_days")
    if pd.notna(lead) and float(lead) < 12.0:
        flags.append(f"Tight promised lead ({float(lead):.1f}d)")
    ftp = row.get("freight_to_price")
    if pd.notna(ftp) and float(ftp) >= 0.35:
        flags.append(f"High freight ratio ({float(ftp):.0%})")
    wt = row.get("total_weight_g")
    if pd.notna(wt) and float(wt) >= 5000.0:
        flags.append(f"Heavy parcel ({float(wt)/1000:.1f} kg)")
    delay = row.get("approval_delay_hours")
    if pd.notna(delay) and float(delay) >= 24.0:
        flags.append(f"Slow approval ({float(delay):.0f}h)")
    n_items = row.get("n_items")
    if pd.notna(n_items) and int(n_items) >= 3:
        flags.append(f"Multi-item order ({int(n_items)} items)")
    if not flags:
        flags.append("Standard route & package profile")
    return flags[:3]


def format_alert_summary(summary: dict[str, Any], top_high: list[dict[str, Any]]) -> str:
    high_n = summary["high_risk_count"]
    med_n = summary["medium_risk_count"]
    total = summary["total_orders"]
    if high_n == 0:
        return (
            f":white_check_mark: *Olist SLA Risk Check*: {total} orders scored "
            f"(0 high-risk, {med_n} medium-risk; mean late prob {summary['mean_late_probability']:.1%})."
        )
    bt = chr(96)
    lines = [
        f":rotating_light: *Olist Late-Delivery SLA Alert*: *{high_n} high-risk* "
        f"of {total} orders ({med_n} medium-risk, threshold >= {THRESHOLDS['high_min_proba']:.1%})",
        f"_Model: Autofit session {bt}{SESSION_ID}{bt} ({bt}{EXPERIMENT_NAME}{bt}, holdout ROC-AUC {MODEL_METADATA['holdout_roc_auc']:.4f})_",
        "",
        "*Top orders to intervene on:*",
    ]
    for item in top_high[:5]:
        route = f"{item['seller_state']}->{item['customer_state']}"
        flags = "; ".join(item["operational_flags"][:2])
        lead_str = f"{item['estimated_lead_days']:.0f}d" if item["estimated_lead_days"] is not None else "n/a"
        lines.append(
            f"- {bt}{item['order_id']}{bt}: *{item['late_probability']:.1%}* ({route}, "
            f"est. {lead_str}) | {flags}"
        )
    if high_n > 5:
        lines.append(f"_...and {high_n - 5} more high-risk orders in the scored batch._")
    return "\n".join(lines)


def load_saved_demo() -> dict[str, Any]:
    """Load the saved 100-order response for offline UI replay without API credentials."""
    if not SAVED_DEMO_JSON.exists():
        raise FileNotFoundError(f"Saved demo artifact not found: {SAVED_DEMO_JSON}")
    with SAVED_DEMO_JSON.open() as f:
        data = json.load(f)
    normalized_preds: list[dict[str, Any]] = []
    for row in data.get("predictions", []):
        item = dict(row)
        if "operational_flags" not in item:
            item["operational_flags"] = item.pop("risk_drivers", [])
        normalized_preds.append(item)
    return {
        "demo_mode": True,
        "source": "reports/sample-score-response.json",
        "summary": data["summary"],
        "alert_summary": data["alert_summary"],
        "predictions": normalized_preds,
    }


def score_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        raise ValueError("Input contains 0 rows.")

    token = os.environ.get("TABPFN_TOKEN", "").strip()
    if not token:
        raise MissingTokenError(
            "TABPFN_TOKEN is not set. Export TABPFN_TOKEN before starting the API to run TabPFN-4 inference."
        )

    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {', '.join(missing)}")

    work = df.copy().reset_index(drop=True)
    if "order_id" in work.columns:
        order_ids = work["order_id"].astype(str).tolist()
    else:
        order_ids = [f"order_{i+1:04d}" for i in range(len(work))]

    features_df = work[FEATURE_COLUMNS].copy()
    autofit_bin = _find_autofit_bin()

    with tempfile.TemporaryDirectory(prefix="olist_score_") as tmp:
        in_csv = pathlib.Path(tmp) / "input.csv"
        out_csv = pathlib.Path(tmp) / "preds.csv"
        features_df.to_csv(in_csv, index=False)

        cmd = [
            autofit_bin,
            "predict",
            "-s",
            SESSION_ID,
            "--experiment",
            EXPERIMENT_NUMBER,
            str(in_csv),
            "-o",
            str(out_csv),
            "--json",
        ]
        sub_env = {
            "HOME": os.environ.get("HOME", ""),
            "PATH": os.environ.get("PATH", ""),
            "TABPFN_TOKEN": token,
        }
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, env=sub_env, timeout=SCORING_TIMEOUT_S)
        except subprocess.TimeoutExpired as exc:
            raise InferenceTimeoutError(f"autofit predict timed out after {SCORING_TIMEOUT_S}s") from exc
        if proc.returncode != 0 or not out_csv.exists():
            err = (proc.stderr or proc.stdout or "unknown error").strip()
            raise InferenceError(f"autofit predict failed (exit {proc.returncode}): {err[:400]}")
        preds = pd.read_csv(out_csv)

    if "proba_1" not in preds.columns:
        raise InferenceError(f"autofit predict output is missing 'proba_1' (columns: {list(preds.columns)})")
    if len(preds) != len(work):
        raise InferenceError(
            f"autofit predict returned {len(preds)} rows for {len(work)} input rows; refusing to match by position"
        )
    probs = preds["proba_1"].astype(float).tolist()
    records: list[dict[str, Any]] = []
    for idx, prob in enumerate(probs):
        row = work.iloc[idx]
        tier = classify_tier(prob)
        records.append(
            {
                "order_id": order_ids[idx],
                "late_probability": round(prob, 4),
                "risk_tier": tier,
                "seller_state": str(row.get("seller_state") or ""),
                "customer_state": str(row.get("customer_state") or ""),
                "product_category": str(row.get("product_category") or "unknown"),
                "estimated_lead_days": round(float(row["estimated_lead_days"]), 1)
                if pd.notna(row.get("estimated_lead_days"))
                else None,
                "total_price": round(float(row["total_price"]), 2) if pd.notna(row.get("total_price")) else None,
                "total_freight": round(float(row["total_freight"]), 2) if pd.notna(row.get("total_freight")) else None,
                "operational_flags": extract_operational_flags(row),
            }
        )

    records.sort(key=lambda r: r["late_probability"], reverse=True)
    high_list = [r for r in records if r["risk_tier"] == "high"]
    med_list = [r for r in records if r["risk_tier"] == "medium"]
    low_list = [r for r in records if r["risk_tier"] == "low"]

    summary = {
        "total_orders": len(records),
        "high_risk_count": len(high_list),
        "medium_risk_count": len(med_list),
        "low_risk_count": len(low_list),
        "mean_late_probability": round(sum(probs) / len(probs), 4),
        "max_late_probability": round(max(probs), 4),
        "thresholds": THRESHOLDS,
        "model": {
            "session_id": SESSION_ID,
            "experiment_name": EXPERIMENT_NAME,
            "holdout_average_precision": MODEL_METADATA["holdout_average_precision"],
            "holdout_roc_auc": MODEL_METADATA["holdout_roc_auc"],
            "top_10pct_recall": MODEL_METADATA["top_10pct_recall"],
        },
    }

    return {
        "summary": summary,
        "alert_summary": format_alert_summary(summary, high_list),
        "predictions": records,
    }
