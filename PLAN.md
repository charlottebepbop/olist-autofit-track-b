# Olist late-delivery risk: Autofit Track B build notes

Archived build notes for Prior Labs Advent Door 03 (Track B). See `README.md` and `reports/track-b-report.md` for final verified metrics, disclosures, and offline verification commands.

## Interface: Autofit CLI (autofit 0.1.2)
- `autofit start / wait / steer / results / score / predict` drove all three sessions headless without an interactive Claude Code session.
- Sessions launched from a stripped environment (`env -i`) with only `ANTHROPIC_API_KEY` and `TABPFN_TOKEN` set.
- Budget guard per run: `--max-cost 5`, `--effort medium`. Total spend across Runs A, B, and C: `$0.86`.

## Data pipeline (`scripts/export_olist_dataset.py`, `scripts/prepare_temporal_split.py`)
- One row per delivered order, 25 approval-time features plus `is_late`. Delivery timestamps, order status, and reviews excluded.
- Training split: `77,853` rows (`2016-09-15` to `2018-05-31`, `8.74%` positive rate).
- Retrospective holdout: `18,603` rows (`2018-06-01` to `2018-08-29`, `5.48%` positive rate).
- Known data caveats (documented in full in `README.md` and `reports/track-b-report.md`): midnight timestamp-proxy target (`347/1,019` holdout positives arrived on the promised calendar day), temporal label-maturity overlap across `2018-06-01`, and ZIP prefix leading-zero loss (`53/100` sample orders).

## Runs completed
1. **Run A (session `1acb53`, 8-fold random CV, unsteered):** Hit a temporal CV trap (`0.4240` random CV AP, `0.1697` holdout AP).
2. **Run B (session `638da0`, 8-fold random CV, domain-steered):** Route and promise-tightness steering lifted exp 3 to `0.2104` holdout AP, while random CV promoted a rolling 30-day rate feature (`0.1231` holdout AP).
3. **Run C (session `15ae99`, 5-fold time-blocked CV via native `fold` column):** Dropped `purchase_ts` and pinned pre-Oct 2017 rows to `fold = -1`. Selected `002_structural_feats` (`0.2192` holdout AP, `0.8154` ROC-AUC, `42.98%` top-10% recall) over the Run C final ensemble (`0.2112` holdout AP).

## Triggerable wrapper and offline verification
- FastAPI service (`app/main.py`, `app/model.py`): `GET /demo-saved` replays `reports/sample-score-response.json` offline, `POST /score` and `POST /score-sample` run live scoring with a local Autofit session and `TABPFN_TOKEN`.
- Single-page UI (`GET /`): offline saved-demo replay button, 25-column CSV upload, ranked table with operational flags, Slack alert preview, and CSV download.
- n8n workflow (`n8n/olist-late-delivery-alert.json`): `POST /olist-risk-check` webhook -> `POST /score` -> Slack alert on `#ops-delivery-alerts`.
- Offline verification script (`scripts/verify_saved_artifacts.py`): recomputes all 7 holdout runs from `reports/preds/*.csv` with zero API calls.
