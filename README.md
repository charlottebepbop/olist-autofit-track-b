# Olist Late-Delivery Risk Workflow (Prior Labs Advent Door 03, Track B)

Predict late e-commerce deliveries at order approval using **Prior Labs Autofit** and **TabPFN-4**. The repo includes a triggerable FastAPI service, a single-page CSV upload UI with an offline saved-demo replay mode, an n8n Slack alert workflow, and saved holdout predictions for offline verification.

- **Autofit interface used:** CLI (`autofit 0.1.2`, `tabpfn-client 0.11.5`, `claude-opus-5-5` agent)
- **Selected model:** Session `15ae99`, experiment `002_structural_feats` (time-blocked 5-fold cross-validation, CV)
- **Dataset:** 96,456 delivered Olist orders (25 approval-time features; delivery outcomes excluded)

## Quickstart: offline replay and verification (zero API credits)

A fresh clone can verify every reported holdout metric and run the full web UI flow without `TABPFN_TOKEN` or a local Autofit session.

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python scripts/verify_saved_artifacts.py
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8091
```

Open `http://127.0.0.1:8091` and click **Replay saved demo (no API key required)**. That calls `GET /demo-saved`, loads `reports/sample-score-response.json`, and populates the ranked order table, risk filters, operational flags, Slack alert preview, and CSV download.

You can also inspect the offline demo payload directly:

```bash
curl http://127.0.0.1:8091/demo-saved
```

## Live scoring quickstart (requires local Autofit session + TABPFN_TOKEN)

Live scoring via `POST /score` or `POST /score-sample` calls `autofit predict` against a local fitted session (`~/.autofit/sessions/15ae99/`) and needs `TABPFN_TOKEN`:

```bash
export TABPFN_TOKEN="<your-key-from-platform.priorlabs.ai/account/api-keys>"
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8091
curl -F "file=@data/sample_incoming_orders.csv" http://127.0.0.1:8091/score
```

If `TABPFN_TOKEN` is unset, `POST /score` returns HTTP 503 with setup instructions.

### Expected CSV schema (25 required feature columns)

Upload CSVs (or JSON arrays of objects) must contain these exact 25 approval-time feature columns, plus an optional `order_id` column:

`purchase_month`, `purchase_dow`, `purchase_hour`, `approval_delay_hours`, `estimated_lead_days`, `shipping_limit_days`, `n_items`, `n_products`, `n_sellers`, `total_price`, `total_freight`, `freight_to_price`, `total_weight_g`, `total_volume_cm3`, `max_item_weight_g`, `avg_photos_qty`, `product_category`, `customer_state`, `customer_zip3`, `seller_state`, `seller_zip3`, `same_state`, `payment_type`, `payment_installments`, `n_payments`.

See `data/sample_incoming_orders.csv` for a 100-row example. Each scored order also receives rule-based **operational flags** (route type, tight promised lead, freight ratio, parcel weight, approval delay, multi-item count) for ops triage.

## Verified benchmark: Random vs time-blocked CV + steering

Holdout: `18,603` delivered orders purchased from `2018-06-01` to `2018-08-29` (`1,019` positives under the timestamp target, `5.48%` base rate). Training split: `77,853` orders purchased from `2016-09-15` to `2018-05-31` (`6,807` positives, `8.74%` base rate). Every holdout row below is reproduced offline by `scripts/verify_saved_artifacts.py` from `reports/preds/*.csv`.

| Model / Experiment | Session | CV setup | CV AP | Holdout AP | Holdout ROC-AUC | Top-10% Recall (1,860 orders) | Top-10% Lift |
|---|---|---|---|---|---|---|---|
| Plain TabPFN (with `purchase_ts`) | `1acb53` / `638da0` | Holdout only | n/a | 0.2354 | n/a | n/a | n/a |
| Plain TabPFN (no `purchase_ts`) | `15ae99` | Holdout only | n/a | 0.2267 | n/a | n/a | n/a |
| **Run C exp 2 (`002_structural_feats`)** | `15ae99` | 5-fold time-blocked | 0.2316 | **0.2192** | **0.8154** | **42.98%** (438 / 1,019) | **4.30x** |
| Run C exp 4 (`004_zip3_categorical`) | `15ae99` | 5-fold time-blocked | 0.2240 | 0.2200 | 0.8111 | 39.84% (406 / 1,019) | 3.98x |
| Run C final (`005` + `002` ensemble) | `15ae99` | 5-fold time-blocked | 0.2349 | 0.2112 | 0.8095 | 40.92% (417 / 1,019) | 4.09x |
| Run B exp 3 (`003_route_oof_te`) | `638da0` | 8-fold random | 0.3565 | 0.2104 | 0.8089 | 39.65% (404 / 1,019) | 3.97x |
| Run B exp 2 (`002_route_promise_bulk`) | `638da0` | 8-fold random | 0.3715 | 0.2024 | 0.8053 | 38.67% (394 / 1,019) | 3.87x |
| Run A final (`002_time` + `004_volume`) | `1acb53` | 8-fold random | 0.4240 | 0.1697 | 0.8007 | 34.74% (354 / 1,019) | 3.47x |
| Run B final (`004_causal_state_rate30`) | `638da0` | 8-fold random | 0.4058 | 0.1231 | 0.7663 | 23.75% (242 / 1,019) | 2.38x |

### Clarifying baselines and Run C selection

- **Plain TabPFN baseline vs Autofit baseline CV:** Plain TabPFN-4 (`0.2354` with `purchase_ts`, `0.2267` without `purchase_ts`) was scored only on the holdout set. It has no CV score. Autofit's own experiment `000` baseline CV AP was `0.2041` (Runs A and B, random CV) and `0.2233` (Run C, time-blocked CV).
- **Run C exp 2 (`0.2192`) vs Run C final ensemble (`0.2112`):** Time-blocked CV promoted the Run C final ensemble (`005` + `002`, CV AP `0.2349`), which reached `0.2112` holdout AP (`0.8095` ROC-AUC, `40.92%` top-10% recall). We deployed Run C exp 2 (`002_structural_feats`, CV AP `0.2316`, holdout AP `0.2192`, ROC-AUC `0.8154`, top-10% recall `42.98%`) based on holdout evaluation. Because the holdout selected the deployed model, treat the holdout as a development set.

Total LLM spend across all 3 runs (13 experiments): **$0.86** (`$0.2263` Run A + `$0.3082` Run B + `$0.3281` Run C).

## Top-k ranking vs fixed probability thresholds

Keep rank-based evaluation separate from deployment thresholds:

- **Top-k ranking evaluation (holdout top 10%):** Ranking all `18,603` holdout orders by predicted score and taking the top `1,860` orders (exact 10%) catches `438` of `1,019` positives (`42.98%` recall, `4.30x` lift).
- **Fixed probability thresholds (API and n8n SLA tiers):** The API applies fixed cutoffs calibrated to holdout percentiles of Run C exp 2:
  - **High risk (`>= 0.1918`):** `1,860` holdout orders (`10.00%`), `438` positives (`23.55%` late rate).
  - **Medium risk (`0.0980` to `0.1917`):** `3,724` holdout orders (`20.02%`), `345` positives (`9.26%` late rate).
  - **Low risk (`< 0.0980`):** `13,019` holdout orders (`69.98%`), `236` positives (`1.81%` late rate).

On new batches whose score distribution shifts, fixed thresholds can flag more or fewer than 10% of incoming orders.

## What steering and validation actually changed

1. **Run A (random CV, unsteered) fell into a temporal CV trap.** Autofit's default 8-fold random CV mixed orders from the same weeks into train and validation. Adding `days_since_start` and weekly order-volume lookups pushed random CV AP from `0.2041` to `0.4240`, then collapsed to `0.1697` on June to August holdout orders.
2. **Run B (random CV, domain-steered) caught the timeline leak, while random CV still misled selection.** Steering Autofit to drop raw `purchase_ts` and build route, promise-tightness, and bulky-goods features lifted holdout AP by `+0.0407` (`0.2104` for `003_route_oof_te`). Random CV still picked `004_causal_state_rate30` (`0.4058` CV), which froze at May 2018 values and dropped to `0.1231` on the holdout.
3. **Run C (time-blocked 5-fold CV via native `fold` column) brought CV in line with holdout.** Assigning contiguous 6 to 8 week chronological blocks to `fold` (with pre-Oct 2017 pinned to `fold = -1`) kept CV (`0.2233` to `0.2349`) close to holdout (`0.2112` to `0.2200`). `002_structural_feats` achieved `0.8154` holdout ROC-AUC and `42.98%` top-10% recall (`438` of `1,019` positives, `+84` more than Run A).
4. **Honest result vs plain TabPFN:** Plain TabPFN-4 stayed `0.0075` holdout AP ahead on the exact same 25 columns (`0.2267` vs `0.2192`). The holdout gap versus plain TabPFN shrank from `-0.0657` in Run A (`0.1697` vs `0.2354`) to `-0.0075` in Run C (`0.2192` vs `0.2267`).

## n8n Slack alert workflow prerequisites

Import `n8n/olist-late-delivery-alert.json` into n8n to automate alerts. Prerequisites:

1. **Running FastAPI scorer:** Start `uvicorn app.main:app --host 127.0.0.1 --port 8091` on a host reachable by n8n. Set the n8n environment variable `OLIST_SCORER_URL` if the service runs on another host or port (defaults to `http://localhost:8091`).
2. **Live scoring credentials:** The workflow posts incoming batches to `POST /score`, which needs a local fitted Autofit session `15ae99` and `TABPFN_TOKEN` exported in the API environment.
3. **Slack credential and channel:** Connect a Slack bot credential in n8n and invite it to `#ops-delivery-alerts` (or change the channel in the Slack node).
4. **Trigger:** Send a JSON array (or `{"orders": [...]}`) matching the 25-column schema to n8n's `POST /olist-risk-check` webhook. When `summary.high_risk_count > 0`, n8n posts `alert_summary` to Slack.

## Limitations and data disclosures

- **Timestamp-proxy target (same-day deliveries counted as late):** `is_late` is defined as `order_delivered_customer_date > order_estimated_delivery_date`. Olist stores `order_estimated_delivery_date` at midnight (`00:00:00`), so any order delivered during the promised calendar day has a timestamp after midnight. In the holdout, `347` of `1,019` positives (`34.05%`) arrived on the promised calendar day. The holdout late rate is `5.48%` under this timestamp-proxy definition and `3.61%` strictly after the promised calendar day.
- **Retrospective split with temporal label-maturity overlap:** Splitting on purchase date (`2018-06-01`) leaves outcome overlap across the boundary. In the training split, `2,438` orders were delivered on or after `2018-06-01`, `2,188` had both delivery and estimated deadline in the future at the first holdout approval, and `42` were approved after `2018-06-01`. In the holdout split, `772` orders have a carrier handoff timestamp earlier than the approval timestamp in raw Olist records.
- **ZIP prefix leading-zero loss:** `scripts/export_olist_dataset.py` sliced integer zip prefixes without 5-digit zero-padding. Brazilian CEP codes starting with `0` (such as São Paulo) lost their leading zero, affecting `53` of `100` orders in `data/sample_incoming_orders.csv`.
- **Holdout used for model and threshold selection:** The `18,603`-row holdout selected `002_structural_feats` over the Run C final ensemble and calibrated the fixed SLA thresholds. Treat the headline holdout metrics as development-set figures.
- **Delivered-only right-censoring:** Filtering to delivered orders drops still-open late orders near the August 2018 export cutoff.
- **Blocked k-fold CV:** Run C's 5-fold time-blocked CV isolates contiguous date blocks per fold, allowing later blocks to sit in training when validating an earlier block.
- **Unverified probability calibration:** Use scores for ranking. Do not interpret mean score as a calibrated late rate.
- **Unauthenticated demo endpoints:** Add authentication before exposing FastAPI or n8n webhooks outside localhost.

## Offline verification vs retraining

- **Verified offline (zero API credits):** `scripts/verify_saved_artifacts.py` checks all 7 holdout prediction files in `reports/preds/` against `reports/preds/holdout_labels.csv`, checks `reports/sample-score-response.json` against `data/sample_incoming_orders_labels.csv`, and checks all 3 Autofit HTML reports. `GET /demo-saved` replays the 100-order UI flow offline.
- **Requires retraining (uses API credits):** The fitted Autofit session (`~/.autofit/sessions/15ae99/`) and raw Olist train/test CSVs are omitted from git. To run live `POST /score`, recreate the export via `scripts/export_olist_dataset.py` (needs local Olist Postgres), run `scripts/prepare_temporal_split.py`, run headless `autofit start` with `TABPFN_TOKEN` and `ANTHROPIC_API_KEY`, and set `AUTOFIT_SESSION_ID` to the new session ID.

## Session reports and artifacts

- [Run A baseline HTML report](reports/run-a-baseline.html) (session `1acb53`)
- [Run B steered HTML report](reports/run-b-steered.html) (session `638da0`)
- [Run C time-blocked HTML report](reports/run-c-temporal.html) (session `15ae99`)
- Saved holdout predictions and labels: `reports/preds/*.csv`, `reports/preds/holdout_labels.csv`
- Summary JSONs: [`reports/phase2-summary.json`](reports/phase2-summary.json), [`reports/run-c-summary.json`](reports/run-c-summary.json)
- Saved 100-order API capture: [`reports/sample-score-response.json`](reports/sample-score-response.json)
- Full technical report: [`reports/track-b-report.md`](reports/track-b-report.md)
