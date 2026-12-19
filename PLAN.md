# Olist late-delivery risk: Autofit Track B build plan

Door 03 (Track B), entries close Thu 24 Dec 2026 23:59 CET. Target submit: Wed 23 Dec.

## Interface: Autofit CLI (autofit 0.1.2)
- `autofit start / wait / steer / results / score / predict` drives the run headless from this box. The agent still runs as a `claude -p` process, billed to `ANTHROPIC_API_KEY` when set. TabPFN token via `TABPFN_TOKEN`.
- Why the CLI: no interactive Claude Code session needed, scriptable, and the wrapper can shell out to `autofit predict`. README will say "CLI".
- Gotcha: the agent runs unsandboxed with our env. Launch it from a shell with only `ANTHROPIC_API_KEY` and `TABPFN_TOKEN` set (`env -i`).
- Spend guard: `--max-cost 5`, `--max-iterations 8`, `--effort medium`.

## Data (scripts/export_olist_dataset.py)
- One row per delivered order, 28 columns, target `is_late`. Only approval-time features. No carrier/delivery dates, status, or reviews.
- Train: 77,853 rows (2016-09-15 to 2018-05-31), 8.74% late. Test: 18,603 rows (2018-06-01 to 2018-08-29), 5.48% late.
- Within TabPFN-4 API limits (10M training rows, 23,000 columns), so no subsampling.
- Caveat: the test window has a lower late rate (survivor effect near the data cutoff and seasonality). Report it plainly.

## Experiment: baseline vs steered
1. Run A (baseline): `autofit start data/train.csv --target is_late --metric average_precision --test-set data/test.csv --max-iterations 4 --context "Olist orders, one row each, ordered in time by purchase_ts"`.
2. Run B (steered): same budget plus `--context` and `autofit steer` notes:
   - Cross-state routes and remote North/Northeast customer states drive delays. Try route (seller_state to customer_state) features.
   - Tight promises are risky: try estimated_lead_days relative to the typical lead days for that route.
   - Freight-to-price and weight/volume per item proxy bulky goods.
   - Late-Nov (Black Friday) and Feb-Mar 2018 had carrier backlogs. Try a rolling 30-day prior late rate by customer_state (computed from earlier rows only).
3. Compare with `autofit score data/test.csv` for both sessions (Autofit vs plain TabPFN on the holdout). Headline: holdout average precision A vs B, plus recall in the top 10% riskiest orders.

## Triggerable wrapper
- FastAPI service (`app/`): `POST /score` takes CSV or JSON orders, runs the session model, returns per order `late_probability`, `risk_tier` (high/medium/low by holdout thresholds) and a Slack-ready `alert_summary` text.
- `GET /` single page: drop a CSV, see a ranked table, download results.
- n8n: webhook node posts to `/score` and forwards high-risk orders to Slack. Export the workflow JSON into the repo.
- Test with `data/sample_incoming_orders.csv` (100 holdout rows, labels kept apart).

## Submission checklist
- [ ] Autofit session(s) run on Olist, session report HTML in `reports/`. Verify: file opens and shows baseline to ensemble scores.
- [ ] Integration triggerable without Claude Code (API + page, n8n webhook). Verify: curl on sample CSV returns 100 scored rows.
- [ ] Public repo with README: what it does, how to run, interface = CLI, steering notes and what changed. Verify: fresh clone runs.
- [ ] 2-min walkthrough video (Charlotte).
- [ ] Submit on https://platform.priorlabs.ai/advent/day/3. Verify: confirmation page.
