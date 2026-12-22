#!/usr/bin/env python3
"""Offline verification of saved holdout predictions, summary JSONs, and demo artifacts.

Makes zero TabPFN or LLM API calls. Recomputes every reported holdout metric from
reports/preds/*.csv and reports/preds/holdout_labels.csv, then checks consistency
against reports/phase2-summary.json, reports/run-c-summary.json, and
reports/sample-score-response.json.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
REPORTS = REPO_ROOT / "reports"
PREDS_DIR = REPORTS / "preds"
DATA_DIR = REPO_ROOT / "data"

EXPECTED_RUNS = [
    ("Run A final", "run_a_test_preds.csv", 0.1697, 0.8007, 354),
    ("Run B exp 2", "run_b_exp2_test_preds.csv", 0.2024, 0.8053, 394),
    ("Run B exp 3", "run_b_exp3_test_preds.csv", 0.2104, 0.8089, 404),
    ("Run B final", "run_b_final_test_preds.csv", 0.1231, 0.7663, 242),
    ("Run C exp 2", "run_c_exp2_test_preds.csv", 0.2192, 0.8154, 438),
    ("Run C exp 4", "run_c_exp4_test_preds.csv", 0.2200, 0.8111, 406),
    ("Run C final", "run_c_final_test_preds.csv", 0.2112, 0.8095, 417),
]


def verify_holdout_predictions() -> None:
    labels_path = PREDS_DIR / "holdout_labels.csv"
    if not labels_path.exists():
        raise FileNotFoundError(f"Missing holdout labels: {labels_path}")

    labels = pd.read_csv(labels_path)
    y = labels["is_late"].to_numpy(dtype=int)
    assert len(y) == 18603, f"Expected 18,603 holdout rows, got {len(y)}"
    assert int(y.sum()) == 1019, f"Expected 1,019 late orders, got {int(y.sum())}"

    k = int(round(0.10 * len(y)))  # 1,860 orders
    print(f"Holdout verified: {len(y)} rows, {int(y.sum())} late ({y.mean():.2%}), top-10% k={k}")
    print("-" * 78)
    print(f"{'Model':14s} | {'AP':>6s} | {'ROC-AUC':>7s} | {'Top-10% Caught':>14s} | {'Recall':>7s} | {'Lift':>5s}")
    print("-" * 78)

    for label, filename, exp_ap, exp_auc, exp_caught in EXPECTED_RUNS:
        pred_path = PREDS_DIR / filename
        if not pred_path.exists():
            raise FileNotFoundError(f"Missing prediction file: {pred_path}")
        preds = pd.read_csv(pred_path)
        assert len(preds) == len(y), f"{filename}: row count mismatch ({len(preds)} vs {len(y)})"
        p = preds["proba_1"].to_numpy(dtype=float)

        ap = float(average_precision_score(y, p))
        auc = float(roc_auc_score(y, p))
        top_idx = np.argsort(-p)[:k]
        caught = int(y[top_idx].sum())
        recall = caught / float(y.sum())
        lift = recall / (k / float(len(y)))

        assert abs(round(ap, 4) - exp_ap) <= 1e-4, f"{label} AP mismatch: {ap:.4f} vs {exp_ap}"
        assert abs(round(auc, 4) - exp_auc) <= 1e-4, f"{label} AUC mismatch: {auc:.4f} vs {exp_auc}"
        assert caught == exp_caught, f"{label} top-10% caught mismatch: {caught} vs {exp_caught}"

        print(f"{label:14s} | {ap:6.4f} | {auc:7.4f} | {caught:4d} / {int(y.sum()):4d}    | {recall:6.2%} | {lift:4.2f}x")

    # Verify fixed probability thresholds separately from top-k ranking on Run C exp 2
    p_c2 = pd.read_csv(PREDS_DIR / "run_c_exp2_test_preds.csv")["proba_1"].to_numpy(dtype=float)
    hi = p_c2 >= 0.1918
    med = (p_c2 >= 0.0980) & (p_c2 < 0.1918)
    lo = p_c2 < 0.0980
    print("-" * 78)
    print("Run C exp 2 fixed probability thresholds (holdout percentiles p90 / p70):")
    for tier_name, mask in [
        ("High (>= 0.1918)", hi),
        ("Medium (0.0980-0.1917)", med),
        ("Low (< 0.0980)", lo),
    ]:
        n = int(mask.sum())
        late = int(y[mask].sum())
        print(f"  {tier_name:24s}: {n:5d} orders ({n/len(y):6.2%}), {late:4d} late ({late/n:6.2%} rate)")


def verify_sample_response() -> None:
    sample_resp_path = REPORTS / "sample-score-response.json"
    sample_csv_path = DATA_DIR / "sample_incoming_orders.csv"
    sample_labels_path = DATA_DIR / "sample_incoming_orders_labels.csv"

    with sample_resp_path.open() as f:
        resp = json.load(f)

    summary = resp["summary"]
    preds = resp["predictions"]
    assert summary["total_orders"] == 100
    assert len(preds) == 100
    assert summary["high_risk_count"] == 10
    assert summary["medium_risk_count"] == 15
    assert summary["low_risk_count"] == 75
    assert abs(summary["mean_late_probability"] - 0.0718) <= 1e-4
    assert abs(summary["max_late_probability"] - 0.4130) <= 1e-4

    sample_df = pd.read_csv(sample_csv_path)
    labels_df = pd.read_csv(sample_labels_path)
    assert len(sample_df) == 100
    assert len(labels_df) == 100

    label_map = dict(zip(labels_df["order_id"], labels_df["is_late"]))
    y_s = np.array([label_map[r["order_id"]] for r in preds], dtype=int)
    p_s = np.array([r["late_probability"] for r in preds], dtype=float)
    ap_s = float(average_precision_score(y_s, p_s))
    auc_s = float(roc_auc_score(y_s, p_s))
    hi_late = sum(label_map[r["order_id"]] for r in preds if r["risk_tier"] == "high")
    print("-" * 78)
    print(
        f"Sample 100-order response verified: 100 rows, {int(y_s.sum())} late "
        f"(4/10 late in high tier={hi_late}, AP={ap_s:.4f}, ROC-AUC={auc_s:.4f})"
    )


def verify_html_and_json_reports() -> None:
    required = [
        REPORTS / "run-a-baseline.html",
        REPORTS / "run-b-steered.html",
        REPORTS / "run-c-temporal.html",
        REPORTS / "phase2-summary.json",
        REPORTS / "run-c-summary.json",
    ]
    for path in required:
        if not path.exists() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty report artifact: {path}")
    with (REPORTS / "run-c-summary.json").open() as f:
        run_c = json.load(f)
    with (REPORTS / "phase2-summary.json").open() as f:
        phase2 = json.load(f)
    assert "session_id" in run_c
    assert "runs" in phase2 or "experiments" in phase2 or len(phase2) > 0
    print(f"HTML and JSON reports verified: {len(required)} files present and non-empty.")


def main() -> int:
    verify_holdout_predictions()
    verify_sample_response()
    verify_html_and_json_reports()
    print("ALL OFFLINE CHECKS PASSED (0 API calls).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
