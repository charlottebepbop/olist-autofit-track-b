# Time-blocked cross-validation turned a leaking Autofit model into a 4.30x-lift delivery alert workflow

**Project:** Prior Labs Advent of TabPFN-4, Door 03 (Track B)  
**Date:** 19 Dec 2026 (updated 22 Dec 2026 with audit disclosures and offline verification)  
**Autofit interface:** CLI (`autofit 0.1.2`, `tabpfn-client 0.11.5`, `claude-opus-5-5` agent)  
**Selected model:** Session `15ae99`, experiment `002_structural_feats`

## Summary: $0.86 in Autofit runs built an alert workflow and exposed a validation trap

We built a triggerable late-delivery risk workflow for Olist e-commerce orders on top of Prior Labs Autofit and TabPFN-4. Anyone can inspect the full UI offline via the **Replay saved demo (no API key required)** button (`GET /demo-saved`) and verify every reported holdout metric offline via `scripts/verify_saved_artifacts.py`. With a local fitted session and `TABPFN_TOKEN`, an operations team can score new 25-column CSV batches and trigger Slack SLA alerts via n8n without opening Claude Code.

The main modeling finding came from comparing three Autofit runs across 13 experiments (`$0.86` total LLM spend):

- **Default random cross-validation (CV) hid temporal overfitting.** Run A jumped from `0.2041` to `0.4240` random CV average precision (AP), then collapsed to `0.1697` on June to August 2018 holdout orders.
- **Domain steering helped, while random CV still picked a weak final model.** Run B (`003_route_oof_te`) lifted holdout AP to `0.2104`, while random CV promoted a rolling 30-day rate feature (`004_causal_state_rate30`) that fell to `0.1231` on the holdout.
- **Native time-blocked CV aligned CV with holdout.** Run C used Autofit's built-in `fold` column with 5 contiguous 6 to 8 week blocks and dropped raw `purchase_ts`. Experiment `002_structural_feats` reached `0.8154` holdout ROC-AUC, `0.2192` holdout AP, and `42.98%` recall in the top 10% riskiest orders (`438` of `1,019` positives caught, `4.30x` lift, `+84` more positives caught than Run A).
- **Plain TabPFN-4 stayed `0.0075` holdout AP ahead on the exact same 25 columns (`0.2267` vs `0.2192`).** The holdout gap versus plain TabPFN shrank from `-0.0657` in Run A (`0.1697` vs `0.2354`) to `-0.0075` in Run C (`0.2192` vs `0.2267`).

## Dataset: 96,456 delivered Olist orders and key data disclosures

All rows were exported from the local Olist Postgres database via `scripts/export_olist_dataset.py`. The binary target is `is_late` (`order_delivered_customer_date > order_estimated_delivery_date`). Direct delivery-outcome columns (carrier handoff timestamps, actual delivery dates, order status, and customer review scores) are excluded from the 25 input features.

| Split | Rows | Purchase dates | Positives (`is_late`) | Base rate |
|---|---|---|---|---|
| Full delivered export | 96,456 | 2016-09-15 to 2018-08-29 | 7,826 | 8.11% |
| Training set (`train.csv`) | 77,853 | 2016-09-15 to 2018-05-31 | 6,807 | 8.74% |
| Retrospective holdout (`test.csv`) | 18,603 | 2018-06-01 to 2018-08-29 | 1,019 | 5.48% |
| Demo trigger batch (`sample_incoming_orders.csv`) | 100 | Holdout sample (labels held aside) | 7 | 7.00% |

### Critical data disclosures

1. **Timestamp-proxy target (same-day deliveries counted as late):** `order_delivered_customer_date > order_estimated_delivery_date` compares delivery timestamps against Olist's midnight (`00:00:00`) estimated timestamps. As a result, `347` of `1,019` holdout positives (`34.05%`) actually arrived on the promised calendar day. The holdout positive rate is `5.48%` under this timestamp-proxy definition and `3.61%` strictly after the promised calendar day. Saved metrics are reported unchanged for transparency.
2. **Retrospective split with temporal label-maturity overlap:** Splitting strictly on purchase timestamp (`2018-06-01`) leaves label-maturity overlap across the boundary. In the training split, `2,438` orders were delivered on or after `2018-06-01`, `2,188` had both delivery and estimated deadline in the future at the first holdout approval, and `42` were approved after `2018-06-01`. In the holdout split, `772` orders have a carrier handoff timestamp earlier than the approval timestamp in raw Olist data.
3. **ZIP prefix leading-zero loss:** `scripts/export_olist_dataset.py` sliced integer zip prefixes without zero-padding to 5 digits. Brazilian CEP prefixes starting with `0` (such as São Paulo) lost their leading zero, affecting `53` of `100` orders in `data/sample_incoming_orders.csv`.
4. **Lower holdout base rate:** The June to August 2018 holdout has a lower positive rate (`5.48%` vs `8.74%` in train) due to the Feb to Mar 2018 carrier backlog sitting in train and delivered-only right-censoring near the August 2018 cutoff.

## Experiments: Random CV inverted selection while 5-fold time-blocked CV recovered +84 caught positives

All three sessions ran headless through `autofit start` in a stripped environment (`env -i` with only `ANTHROPIC_API_KEY` and `TABPFN_TOKEN`), targeting `average_precision` with `--max-cost 5 --effort medium`. We omitted `--test-set` after confirming in Autofit's source (`core/unlabeled.py`) that `--test-set` passes a fixed file into `fit()`. Omitting `--test-set` keeps `data/test.csv` out of training and lets the production app score arbitrary new 25-column CSVs, though the split remains a retrospective evaluation with the label-maturity overlap noted above.

| Model / Experiment | Session | CV setup | CV AP | Holdout AP | Holdout ROC-AUC | Top-10% Recall (1,860 orders) | Top-10% Lift | LLM cost |
|---|---|---|---|---|---|---|---|---|
| Plain TabPFN (with `purchase_ts`) | `1acb53` / `638da0` | Holdout only | n/a | 0.2354 | n/a | n/a | n/a | n/a |
| Plain TabPFN (no `purchase_ts`) | `15ae99` | Holdout only | n/a | 0.2267 | n/a | n/a | n/a | n/a |
| **Run C exp 2 (`002_structural_feats`)** | `15ae99` | 5-fold time-blocked | 0.2316 | **0.2192** | **0.8154** | **42.98%** (438 / 1,019) | **4.30x** | $0.3281 (5 exps) |
| Run C exp 4 (`004_zip3_categorical`) | `15ae99` | 5-fold time-blocked | 0.2240 | 0.2200 | 0.8111 | 39.84% (406 / 1,019) | 3.98x | (incl. above) |
| Run C final (`005` + `002` ensemble) | `15ae99` | 5-fold time-blocked | 0.2349 | 0.2112 | 0.8095 | 40.92% (417 / 1,019) | 4.09x | (incl. above) |
| Run B exp 3 (`003_route_oof_te`) | `638da0` | 8-fold random | 0.3565 | 0.2104 | 0.8089 | 39.65% (404 / 1,019) | 3.97x | $0.3082 (4 exps) |
| Run B exp 2 (`002_route_promise_bulk`) | `638da0` | 8-fold random | 0.3715 | 0.2024 | 0.8053 | 38.67% (394 / 1,019) | 3.87x | (incl. above) |
| Run A final (`002_time` + `004_volume`) | `1acb53` | 8-fold random | 0.4240 | 0.1697 | 0.8007 | 34.74% (354 / 1,019) | 3.47x | $0.2263 (4 exps) |
| Run B final (`004_causal_state_rate30`) | `638da0` | 8-fold random | 0.4058 | 0.1231 | 0.7663 | 23.75% (242 / 1,019) | 2.38x | (incl. above) |

Total LLM spend across all 13 experiments: **`$0.8626`**. Daily TabPFN tokens remaining after Run C: **`2,813,434`** of `5,000,000`.

### Baseline and selection notes

- **Plain TabPFN CV vs holdout:** Plain TabPFN-4 was evaluated only on the holdout set (`0.2354` with `purchase_ts`, `0.2267` without `purchase_ts`). Autofit's experiment `000` baseline CV AP was `0.2041` (Runs A and B, random CV) and `0.2233` (Run C, time-blocked CV).
- **Run C exp 2 (`0.2192`) vs Run C final ensemble (`0.2112`):** Time-blocked CV favored the Run C final ensemble (`005` + `002`, CV AP `0.2349`), which scored `0.2112` holdout AP (`0.8095` ROC-AUC, `40.92%` top-10% recall). We deployed `002_structural_feats` (`0.2316` CV AP, `0.2192` holdout AP, `0.8154` ROC-AUC, `42.98%` top-10% recall) after comparing holdout results. This makes the holdout a development set for final model selection.

### What changed across the three runs

1. **Run A (baseline, session `1acb53`):** With no domain steering and default 8-fold random CV, Autofit added `days_since_start` and weekly order-volume counts. Those features fit past backlog spikes inside random folds (`0.4240` CV AP) and broke on future orders (`0.1697` holdout AP).
2. **Run B (domain-steered, session `638da0`):** We steered Autofit toward shipping routes (`seller_state -> customer_state`), promised lead time relative to route medians, and bulky-item proxies (`freight_to_price`, weight, volume). The agent paused on `data_issue` when it spotted `purchase_ts` acting as an ordinal timeline. Removing timeline features lifted holdout AP to `0.2104` (`003_route_oof_te`), while the final experiment's rolling 30-day state late rate froze at May 2018 values and dropped to `0.1231`.
3. **Run C (time-blocked CV, session `15ae99`):** Inspecting `autofit/core/evaluate.py` showed native support for a `fold` column where negative values stay pinned to training. `scripts/prepare_temporal_split.py` dropped `purchase_ts` and assigned 5 contiguous chronological blocks (`fold 0..4`, pre-Oct 2017 pinned to `-1`). CV scores (`0.2233` to `0.2349`) tracked holdout performance (`0.2112` to `0.2200`).

## Operational workflow: Top-k evaluation vs fixed SLA thresholds

The selected model (`15ae99` / `002_structural_feats`) is wrapped in a FastAPI app (`app/main.py`, `app/model.py`). It serves an offline saved-demo replay endpoint (`GET /demo-saved`) and live scoring endpoints (`POST /score`, `POST /score-sample`) that shell out to `autofit predict` and attach rule-based **operational flags** to each order.

Keep the two evaluation schemes distinct:

- **Top-k ranking evaluation (rank-based):** Taking the top 10% (`1,860` orders) of the `18,603`-row holdout catches `438` of `1,019` positives (`42.98%` recall, `4.30x` lift).
- **Fixed probability thresholds (deployment SLA tiers, derived from holdout percentiles):**
  - **High risk (`>= 0.1918`):** `1,860` holdout orders (`10.00%`), `438` positives (`23.55%` late rate). Triggers immediate ops intervention.
  - **Medium risk (`0.0980` to `0.1917`):** `3,724` holdout orders (`20.02%`), `345` positives (`9.26%` late rate). High plus medium tiers together capture `76.84%` (`783` / `1,019`) of holdout positives.
  - **Low risk (`< 0.0980`):** `13,019` holdout orders (`69.98%`), `236` positives (`1.81%` late rate).

### Verified live capture on 100 unseen orders

Saved in `reports/sample-score-response.json` and replayable offline via `GET /demo-saved`:

- `POST /score` returned HTTP `200` with `100` scored orders: **`10` high-risk**, **`15` medium-risk**, **`75` low-risk** (mean late probability `0.0718`, max `0.4130`).
- Against `data/sample_incoming_orders_labels.csv` (`7` late orders total): `4` of `10` high-risk orders were late, `1` of `15` medium-risk orders was late, and `2` of `75` low-risk orders were late (sample AP `0.3653`, ROC-AUC `0.8034`).
- An importable n8n workflow (`n8n/olist-late-delivery-alert.json`) exposes a `POST /olist-risk-check` webhook, forwards 25-column batches to `POST /score`, checks `summary.high_risk_count > 0`, and posts `alert_summary` to Slack (`#ops-delivery-alerts`).

## Limitations

- **Holdout acts as a development set.** The `18,603`-row holdout picked `002_structural_feats` over the Run C final ensemble and calibrated the fixed thresholds.
- **Delivered-only filtering adds right-censoring.** Orders still undelivered at export time are excluded, under-representing late orders near the August 2018 cutoff.
- **Blocked k-fold CV differs from expanding-window CV.** Each fold is a contiguous date block, while later blocks can sit in training when validating an earlier block.
- **No probability calibration is claimed.** Use predicted scores for ranking.
- **Fixed thresholds do not adapt to drift.** Volume in the high-risk tier can move away from 10% on new batches.
- **Alert workflow is an unauthenticated demo.** Add authentication before deploying beyond localhost.

## Honest limits and what did not work

- **Plain TabPFN-4 is strong on clean tabular features.** On the exact same 25 approval-time columns, plain TabPFN-4 scored `0.2267` holdout AP versus `0.2192` for `002_structural_feats` and `0.2200` for `004_zip3_categorical`. Heavy target-encoding or seller-route aggregates (`003_route_te` at `0.1920`, `005_seller_route_aggs` at `0.2047`) hurt future generalization.
- **Autofit defaults to random CV unless you supply a `fold` column.** Passing a chronological `fold` column up front prevents experiment selection from chasing calendar waves.
- **Live scoring depends on a local session and `TABPFN_TOKEN`.** Use `GET /demo-saved` and `scripts/verify_saved_artifacts.py` for zero-credit offline inspection.

## Repo artifacts

- `README.md` (offline replay, 25-column schema, benchmark table, n8n prerequisites, limitations)
- `app/main.py`, `app/model.py` (FastAPI service, single-page UI with offline saved-demo replay, operational flags)
- `scripts/verify_saved_artifacts.py` (offline verification of all 7 holdout prediction files, sample response, and reports)
- `scripts/export_olist_dataset.py`, `scripts/prepare_temporal_split.py` (data export and time-blocked fold prep)
- `n8n/olist-late-delivery-alert.json` (importable Slack alert workflow)
- `reports/preds/*.csv`, `reports/preds/holdout_labels.csv` (saved holdout predictions and ground-truth labels)
- `reports/run-a-baseline.html`, `reports/run-b-steered.html`, `reports/run-c-temporal.html` (Autofit HTML session reports)
- `reports/phase2-summary.json`, `reports/run-c-summary.json`, `reports/sample-score-response.json` (saved metrics and live API capture)
