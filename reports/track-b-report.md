# Time-blocked cross-validation turned a leaking Autofit model into a 4.3x-lift delivery alert workflow

**Project:** Prior Labs Advent of TabPFN-4, Door 03 (Track B)  
**Date:** 19 Dec 2026  
**Repo path:** `/workspace/prior-labs-track-b`  
**Autofit interface:** CLI (`autofit 0.1.2`, `tabpfn-client 0.11.5`, `claude-opus-5-5` agent)  
**Active production model:** Session `15ae99`, experiment `002_structural_feats`

## Summary: $0.86 in Autofit runs produced a live alert workflow and caught a validation trap

We built a triggerable late-delivery risk workflow for Olist e-commerce orders on top of Prior Labs Autofit and TabPFN-4. With a local fitted session and a `TABPFN_TOKEN`, anyone on an operations team can upload a CSV of newly approved orders, see a ranked risk table, and trigger a Slack SLA alert via n8n without opening Claude Code.

The main modeling finding came from comparing three Autofit runs across 13 experiments (`$0.86` total LLM spend):

- **Default random cross-validation (CV) hid temporal overfitting.** Run A jumped from `0.2041` to `0.4240` random CV average precision (AP), then collapsed to `0.1697` on unseen June to August 2018 orders.
- **Domain steering helped, while random CV still picked the wrong final model.** Run B (`003_route_oof_te`) lifted holdout AP to `0.2104`, while random CV promoted a rolling 30-day rate feature (`004_causal_state_rate30`) that fell to `0.1231` on the holdout.
- **Native time-blocked CV substantially reduced the CV-to-holdout discrepancy.** Run C used Autofit's built-in `fold` column with 5 contiguous 6 to 8 week blocks and dropped raw `purchase_ts`. Its best pipeline (`002_structural_feats`) reached `0.8154` holdout ROC-AUC, `0.2192` holdout AP, and `42.98%` recall in the top 10% riskiest orders (`438` of `1,019` late orders caught, `4.30x` lift, `+84` more late orders caught than Run A).
- **Plain TabPFN-4 stayed `0.0075` AP ahead on the exact same 25 columns (`0.2267` vs `0.2192`).** The gap between holdout AP and plain TabPFN holdout AP shrank from `-0.0657` in Run A (`0.1697` vs `0.2354`) to `-0.0075` in Run C (`0.2192` vs `0.2267`). This is a holdout-vs-plain-TabPFN gap, not a CV-vs-holdout gap.

## Dataset: 96,456 delivered Olist orders with no direct delivery-outcome features

All rows were exported from the local Olist Postgres database via `scripts/export_olist_dataset.py`. The binary target is `is_late` (`order_delivered_customer_date > order_estimated_delivery_date`). Every feature is known at order approval time. Carrier handoff timestamps, actual delivery dates, order status, and customer review scores are excluded.

| Split | Rows | Purchase dates | Late orders | Base rate |
|---|---|---|---|---|
| Full delivered export | 96,456 | 2016-09-15 to 2018-08-29 | 7,826 | 8.11% |
| Training set (`train.csv`) | 77,853 | 2016-09-15 to 2018-05-31 | 6,807 | 8.74% |
| Unseen holdout (`test.csv`) | 18,603 | 2018-06-01 to 2018-08-29 | 1,019 | 5.48% |
| Demo trigger batch (`sample_incoming_orders.csv`) | 100 | Holdout sample (labels held aside) | — | — |

**Known data caveat:** The June to August 2018 holdout has a lower late rate (`5.48%` vs `8.74%` in train). Two factors explain this: the Feb to Mar 2018 carrier backlog sits inside the training window, and delivered-only filtering near the August 2018 dataset cutoff drops still-open late orders.

## Experiments: Random CV inverted selection while 5-fold time-blocked CV recovered +84 caught late orders

All three sessions ran headless through `autofit start` in a stripped environment (`env -i` with only `ANTHROPIC_API_KEY` and `TABPFN_TOKEN`), targeting `average_precision` with `--max-cost 5 --effort medium`. We intentionally omitted `--test-set` after confirming in Autofit's source (`core/unlabeled.py`) that `--test-set` exposes a fixed competition file to `fit()`. Keeping `data/test.csv` completely unseen guarantees a clean future holdout and lets the production app score arbitrary new CSVs.

| Model / Experiment | Session | CV setup | CV AP | Holdout AP | Holdout ROC-AUC | Top-10% Recall (1,860 orders) | Top-10% Lift | LLM cost |
|---|---|---|---|---|---|---|---|---|
| Plain TabPFN (with `purchase_ts`) | `1acb53` / `638da0` | None | — | 0.2354 | — | — | — | — |
| Plain TabPFN (no `purchase_ts`) | `15ae99` | None | — | 0.2267 | — | — | — | — |
| **Run C exp 2 (`002_structural_feats`)** | `15ae99` | 5-fold time-blocked | 0.2316 | **0.2192** | **0.8154** | **42.98%** (438 / 1,019) | **4.30x** | $0.3281 (5 exps) |
| Run C exp 4 (`004_zip3_categorical`) | `15ae99` | 5-fold time-blocked | 0.2240 | 0.2200 | 0.8111 | 39.84% (406 / 1,019) | 3.98x | (incl. above) |
| Run C final (`005` + `002` ensemble) | `15ae99` | 5-fold time-blocked | 0.2349 | 0.2112 | 0.8095 | 40.92% (417 / 1,019) | 4.09x | (incl. above) |
| Run B exp 3 (`003_route_oof_te`) | `638da0` | 8-fold random | 0.3565 | 0.2104 | 0.8089 | 39.65% (404 / 1,019) | 3.97x | $0.3082 (4 exps) |
| Run B exp 2 (`002_route_promise_bulk`) | `638da0` | 8-fold random | 0.3715 | 0.2024 | 0.8053 | 38.67% (394 / 1,019) | 3.87x | (incl. above) |
| Run A final (`002_time` + `004_volume`) | `1acb53` | 8-fold random | 0.4240 | 0.1697 | 0.8007 | 34.74% (354 / 1,019) | 3.47x | $0.2263 (4 exps) |
| Run B final (`004_causal_state_rate30`) | `638da0` | 8-fold random | 0.4058 | 0.1231 | 0.7663 | 23.75% (242 / 1,019) | 2.38x | (incl. above) |

Total LLM spend across all 13 experiments: **`$0.8626`**. Daily TabPFN tokens remaining after Run C: **`2,813,434`** of `5,000,000`.

### What changed across the three runs

1. **Run A (baseline, session `1acb53`):** With no domain steering and default 8-fold random CV, Autofit added `days_since_start` and weekly order-volume counts. Those features fit past backlog spikes inside random folds (`0.4240` CV AP) and broke on future orders (`0.1697` holdout AP).
2. **Run B (domain-steered, session `638da0`):** We steered Autofit toward shipping routes (`seller_state -> customer_state`), promised lead time relative to the route median, and bulky-item proxies (`freight_to_price`, weight, volume). The agent paused on `data_issue` when it spotted `purchase_ts` acting as an ordinal timeline. Removing timeline features lifted holdout AP to `0.2104` (`003_route_oof_te`), while the final experiment's rolling 30-day state late rate froze at May 2018 values and dropped to `0.1231`.
3. **Run C (time-blocked CV, session `15ae99`):** Inspecting `autofit/core/evaluate.py` showed native support for a `fold` column where negative values stay pinned to training. `scripts/prepare_temporal_split.py` dropped `purchase_ts` and assigned 5 contiguous chronological blocks (`fold 0..4`, pre-Oct 2017 pinned to `-1`). CV scores (`0.2233` to `0.2349`) now tracked holdout performance (`0.2112` to `0.2200`). We selected `002_structural_feats` for production because it achieved the highest ROC-AUC (`0.8154`), the highest top-10% recall (`42.98%`), and runs pre-fitted out of session `15ae99`.

## Operational workflow: Scoring a CSV and firing Slack alerts needs a local fitted session and a TABPFN_TOKEN

The active model (`15ae99` / `002_structural_feats`) is wrapped in a lightweight FastAPI app (`app/main.py`, `app/model.py`) that shells out cleanly to `autofit predict` and applies SLA thresholds derived from holdout percentiles (calibration not established):

- **High risk (`>= 0.1918`):** Top 10% of orders (`23.55%` actual holdout late rate, `4.30x` lift). Triggers immediate ops intervention.
- **Medium risk (`0.0980` to `0.1917`):** Watchlist tier (p70 to p90, `9.27%` holdout late rate). High plus medium tiers together capture `76.84%` of all late orders.
- **Low risk (`< 0.0980`):** Standard fulfillment (`1.81%` holdout late rate).

### Verified live test on 100 unseen orders

Tested live on `127.0.0.1:8091` against `data/sample_incoming_orders.csv` (full response saved in `reports/sample-score-response.json`):

- `GET /health` returned HTTP `200` with active model metadata and `token_configured: true`.
- `GET /` returned HTTP `200` (`11,131` bytes single-page UI with drag-and-drop CSV upload, a one-click sample demo button, risk filters, Slack alert preview, and CSV download).
- `POST /score` returned HTTP `200` with `100` scored orders: **`10` high-risk**, **`15` medium-risk**, **`75` low-risk** (mean late probability `0.0718`, max `0.4130`).
- **Sample generated Slack alert:**

```text
:rotating_light: *Olist Late-Delivery SLA Alert* — *10 high-risk* of 100 orders (15 medium-risk, threshold >= 19.2%)
_Model: Autofit session `15ae99` (`002_structural_feats`, holdout ROC-AUC 0.8154)_

*Top orders to intervene on:*
- `48db59db0fa80043cb67ca9990c96b4b` — *41.3%* (MA->GO, est. 20d) — Cross-state route (MA->GO)
- `8accd50880b882387ddd4a36d0b1b7d4` — *29.2%* (SP->SP, est. 5d) — Tight promised lead (5.1d); Slow approval (56h)
- `fe850e3531d2e102d8d58b4403fe8069` — *28.6%* (SP->SE, est. 19d) — Remote cross-state route (SP->SE)
- `31f6ff8aa036e65dcd7e8c1e224a5b91` — *24.4%* (SP->PR, est. 12d) — Cross-state route (SP->PR); Slow approval (31h)
- `0725532304d0cfa92301860fe3075a28` — *22.7%* (SP->SP, est. 6d) — Tight promised lead (6.5d)
```

An importable n8n workflow (`n8n/olist-late-delivery-alert.json`) exposes a `POST /olist-risk-check` webhook, forwards batches to `POST /score`, checks `summary.high_risk_count > 0`, and posts `alert_summary` to Slack (`#ops-delivery-alerts`).

## Limitations

- **The holdout is a development set, not a clean test.** The 18,603-row holdout also picked the model (experiment `002_structural_feats`) and set the risk thresholds. The headline numbers are optimistic for that reason.
- **Delivered-only filtering adds selection bias.** Orders that were not yet delivered at export time are dropped, so late orders near the cutoff are under-represented (right-censoring).
- **"Time-blocked CV" is blocked k-fold, not expanding-window.** Each fold is a contiguous date block, but a fold can be validated by a model trained on later rows.
- **No calibration is shown.** Probabilities are used for ranking. Do not read the mean score as a late rate.
- **Score thresholds are fixed.** They come from holdout percentiles and do not adapt to drift.
- **Alert workflow is a demo.** The endpoints have no authentication.

> Note: the CV AP values for the plain TabPFN rows are Autofit baseline CV scores, not plain TabPFN CV scores. Autofit baseline CV AP was 0.2041 (Runs A and B, random CV) and 0.2233 (Run C, time-blocked CV). The plain TabPFN rows have no CV result.

The fitted session `15ae99` is not in the repo (see README, "Fitted session is not in this repo").

## Honest limits and what did not work

- **Plain TabPFN-4 is hard to beat on clean tabular features.** On the exact same 25 approval-time columns, plain TabPFN-4 scored `0.2267` holdout AP versus `0.2192` for `002_structural_feats` and `0.2200` for `004_zip3_categorical`. Adding heavy target-encoding or seller-route aggregates (`003_route_te` at `0.1920`, `005_seller_route_aggs` at `0.2047`) slightly hurt future generalization.
- **Autofit defaults to random CV unless you supply a `fold` column.** For any time-ordered business table, passing a chronological `fold` column up front is essential so experiment selection does not chase calendar waves.
- **Runtime dependency on `TABPFN_TOKEN`.** Live inference calls the TabPFN-4 API, so `POST /score` returns a clear HTTP `503` setup message when `TABPFN_TOKEN` is unset.

## Artifacts in `/workspace/prior-labs-track-b`

- `README.md` (3-command quickstart, benchmark table, n8n instructions)
- `app/main.py`, `app/model.py` (FastAPI service + single-page upload UI)
- `n8n/olist-late-delivery-alert.json` (importable Slack alert workflow)
- `scripts/export_olist_dataset.py`, `scripts/prepare_temporal_split.py` (reproducible data pipeline)
- `reports/run-a-baseline.html`, `reports/run-b-steered.html`, `reports/run-c-temporal.html` (all 3 Autofit HTML session reports)
- `reports/phase2-summary.json`, `reports/run-c-summary.json`, `reports/sample-score-response.json` (verified metrics & live API output)

## Next steps before Thu 24 Dec 23:59 CET (~30 min)

1. Push `/workspace/prior-labs-track-b` to a public GitHub repo.
2. Record a 2-minute walkthrough video (click the sample 100-order button in the UI, show the ranked high-risk table and Slack alert preview, and walk through the random-CV vs time-blocked CV catch).
3. Submit the repo URL and video on https://platform.priorlabs.ai/advent/day/3 (target Wed 23 Dec ahead of your Thu 24 Dec 10:42 train).
