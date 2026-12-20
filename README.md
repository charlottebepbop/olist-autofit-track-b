# Olist Late-Delivery Risk Workflow (Prior Labs Advent Door 03, Track B)

Predict late e-commerce deliveries at order approval using **Prior Labs Autofit** and **TabPFN-4**, wrapped in a triggerable FastAPI service, single-page CSV upload UI, and n8n Slack alert workflow. Scoring incoming orders and firing SLA alerts does not need Claude Code, but it does need a local fitted Autofit session (see below) and a `TABPFN_TOKEN`.

- **Autofit interface used:** CLI (`autofit 0.1.2`, `tabpfn-client 0.11.5`, `claude-opus-5-5` agent)
- **Active model:** Session `15ae99`, experiment `002_structural_feats` (time-blocked 5-fold cross-validation, CV)
- **Dataset:** 96,456 delivered Olist orders (25 approval-time features, no direct delivery-outcome features)

## 3-command quickstart

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
export TABPFN_TOKEN="<your-key-from-platform.priorlabs.ai/account/api-keys>"
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8091
```

Open `http://127.0.0.1:8091` and click **Try 100 sample Olist orders** (or drop any Olist CSV). You can also trigger scoring directly via HTTP:

```bash
curl -F "file=@data/sample_incoming_orders.csv" http://127.0.0.1:8091/score
```

*Note: TabPFN-4 inference uses `TABPFN_TOKEN` at runtime. If `TABPFN_TOKEN` is missing, `POST /score` returns HTTP 503 with setup instructions.*

## Verified benchmark: Random vs temporal cross-validation (CV) + steering

Holdout: `18,603` unseen delivered orders from `2018-06-01` to `2018-08-29` (`1,019` late, `5.48%` base rate). Training split: `77,853` orders from `2016-09-15` to `2018-05-31` (`6,807` late, `8.74%` base rate).

| Model / Experiment | Session | CV setup | CV AP | Holdout AP | Holdout ROC-AUC | Top-10% Recall (1,860 orders) | Top-10% Lift |
|---|---|---|---|---|---|---|---|
| Plain TabPFN (with `purchase_ts`) | `1acb53` / `638da0` | — | — | 0.2354 | — | — | — |
| Plain TabPFN (no `purchase_ts`) | `15ae99` | — | — | 0.2267 | — | — | — |
| **Run C exp 2 (`002_structural_feats`)** | `15ae99` | 5-fold time-blocked | 0.2316 | **0.2192** | **0.8154** | **42.98%** (438 / 1,019) | **4.30x** |
| Run C exp 4 (`004_zip3_categorical`) | `15ae99` | 5-fold time-blocked | 0.2240 | 0.2200 | 0.8111 | 39.84% (406 / 1,019) | 3.98x |
| Run C final (`005` + `002` ensemble) | `15ae99` | 5-fold time-blocked | 0.2349 | 0.2112 | 0.8095 | 40.92% (417 / 1,019) | 4.09x |
| Run B exp 3 (`003_route_oof_te`) | `638da0` | 8-fold random | 0.3565 | 0.2104 | 0.8089 | 39.65% (404 / 1,019) | 3.97x |
| Run B exp 2 (`002_route_promise_bulk`) | `638da0` | 8-fold random | 0.3715 | 0.2024 | 0.8053 | 38.67% (394 / 1,019) | 3.87x |
| Run A final (`002_time` + `004_volume`) | `1acb53` | 8-fold random | 0.4240 | 0.1697 | 0.8007 | 34.74% (354 / 1,019) | 3.47x |
| Run B final (`004_causal_state_rate30`) | `638da0` | 8-fold random | 0.4058 | 0.1231 | 0.7663 | 23.75% (242 / 1,019) | 2.38x |

> Note: the CV AP values for the plain TabPFN rows are Autofit baseline CV scores, not plain TabPFN CV scores. Autofit baseline CV AP was 0.2041 (Runs A and B, random CV) and 0.2233 (Run C, time-blocked CV). The plain TabPFN rows have no CV result.

Total LLM spend across all 3 runs (13 experiments): **$0.86** (`$0.2263` Run A + `$0.3082` Run B + `$0.3281` Run C).

## What steering and validation actually changed

1. **Run A (random CV, unsteered) fell into a temporal CV trap.** Autofit's default 8-fold random CV mixed orders from the same weeks into train and validation. Adding `days_since_start` and weekly order-volume lookups pushed random CV AP from `0.2041` to `0.4240`, then collapsed to `0.1697` on June–August holdout orders.
2. **Run B (random CV, domain-steered) caught the timeline leak, while showing why random CV still misleads selection.** Steering Autofit to drop raw `purchase_ts` and build route, promise-tightness, and bulky-goods features lifted holdout AP by `+0.0407` (`0.2104` for `003_route_oof_te`). However, random CV still picked `004_causal_state_rate30` (`0.4058` CV), which froze at May 2018 values and dropped to `0.1231` on the holdout. Both agents explicitly flagged this random-CV caveat in their closing notes.
3. **Run C (time-blocked 5-fold CV via native `fold` column) substantially reduced the CV-to-holdout discrepancy.** Assigning contiguous 6–8 week chronological blocks to `fold` (with pre-Oct 2017 pinned to `fold = -1`) brought CV (`0.2233` -> `0.2349`) in line with the holdout (`0.2112`–`0.2200`). `002_structural_feats` achieved the highest holdout ROC-AUC (`0.8154`) and top-10% recall (`42.98%`, catching `438` of `1,019` late orders, `+84` more than Run A).
4. **Honest result vs plain TabPFN:** Plain TabPFN-4 remained slightly ahead on holdout AP (`0.2267` on the exact same 25 columns). TabPFN-4 is already strong on clean approval-time tabular features, and the gap between holdout AP and plain TabPFN holdout AP shrank from `-0.0657` in Run A (`0.1697` vs `0.2354`) to `-0.0075` in Run C (`0.2192` vs `0.2267`). This is a holdout-vs-plain-TabPFN gap, not a CV-vs-holdout gap.

## Session reports & artifacts

- [Run A baseline HTML report](reports/run-a-baseline.html) (session `1acb53`)
- [Run B steered HTML report](reports/run-b-steered.html) (session `638da0`)
- [Run C time-blocked HTML report](reports/run-c-temporal.html) (session `15ae99`)
- Verified metrics JSON: [`reports/phase2-summary.json`](reports/phase2-summary.json), [`reports/run-c-summary.json`](reports/run-c-summary.json)
- Verified sample API response: [`reports/sample-score-response.json`](reports/sample-score-response.json)

**Headline:** 438 of 1,019 late orders in the top 10% of the historical holdout, 4.30x lift, routed to Slack.

## Limitations

- **The holdout is a development set, not a clean test.** The 18,603-row holdout also picked the model (experiment `002_structural_feats`) and set the risk thresholds. The headline numbers are optimistic for that reason.
- **Delivered-only filtering adds selection bias.** Orders that were not yet delivered at export time are dropped, so late orders near the cutoff are under-represented (right-censoring).
- **"Time-blocked CV" is blocked k-fold, not expanding-window.** Each fold is a contiguous date block, but a fold can be validated by a model trained on later rows.
- **No calibration is shown.** Probabilities are used for ranking. Do not read the mean score as a late rate.
- **Score thresholds are fixed.** They come from holdout percentiles and do not adapt to drift.
- **Alert workflow is a demo.** The endpoints have no authentication.

## Fitted session is not in this repo

Scoring needs the fitted Autofit session `15ae99` (experiment `002_structural_feats`). It lives in Autofit's local session folder (`~/.autofit/sessions/15ae99/`) and is not committed. The train and test CSVs are also gitignored. A fresh clone cannot score until you recreate it: run `scripts/export_olist_dataset.py` (needs the local Olist Postgres database), then `scripts/prepare_temporal_split.py` to write the time-blocked `fold` column, then a headless `autofit start` on the temporal training file (see `PLAN.md` and `reports/track-b-report.md` for the run settings). Scoring also needs `TABPFN_TOKEN`.

## Operational integration (API + UI + n8n)

- **Risk tiers** (thresholds derived from holdout percentiles of `002_structural_feats`; calibration not established):
  - `high`: `late_probability >= 0.1918` (top 10%, `23.55%` actual holdout late rate, `4.30x` lift)
  - `medium`: `0.0980 <= late_probability < 0.1918` (p70–p90)
  - `low`: `late_probability < 0.0980`
- **Endpoints:** `GET /` (single-page UI), `GET /health`, `POST /score` (multipart CSV, raw CSV, or JSON array), `POST /score-sample` (scores `data/sample_incoming_orders.csv`).
- **n8n workflow:** Import [`n8n/olist-late-delivery-alert.json`](n8n/olist-late-delivery-alert.json) into n8n. It exposes a `POST /olist-risk-check` webhook, forwards the batch to `POST /score`, checks `summary.high_risk_count > 0`, and posts `alert_summary` to Slack (`#ops-delivery-alerts`).
