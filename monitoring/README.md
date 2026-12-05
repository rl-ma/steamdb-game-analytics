# Drift monitoring

Miles (`mileskv2`). This part checks whether the games sent to the API look different from the training data, shows it in Grafana, and starts retraining when they do.

## How it works

1. The API saves every prediction (13 inputs, probability, label) in `predictions`. The simulator saves true labels in `ground_truth`
2. Every minute the monitoring job takes the latest 200 predictions and compares them to the reference data with Evidently
3. It writes one row to `drift_metrics`: columns drifted, share drifted, p-values, and PR-AUC/F1 when labels exist
4. Grafana reads that table (and Prometheus for API traffic) and shows it on the dashboard
5. On drift, the Grafana alert fires and the job starts the Prefect `steam-training/retrain` deployment (at most once every 30 min)

## Files

| File | What it does |
|---|---|
| `src/steam_mlops/drift.py` | Drift check on the 13 API input fields, plus `inject_drift()` for testing |
| `monitoring/job.py` | The monitoring loop: Postgres -> Evidently -> `drift_metrics` -> Prefect |
| `monitoring/decision.py` | When to skip, alert and retrain, and PR-AUC/F1. No Evidently, so it's tested in normal CI |
| `monitoring/Dockerfile` | Monitoring container (only place with Evidently and `pandas<3`) |
| `monitoring/prototype_drift.py` | Runs the check on the real data, or on the sample CSV with `--sample` |
| `docker/grafana/provisioning/` | Grafana as code: data sources, dashboard, drift alert |
| `tests/test_drift.py`, `tests/test_monitoring.py` | Drift check tests and the alert/retrain/metric tests |

## Run it

With the rest of the stack in docker compose:

```bash
docker compose up -d --build monitoring grafana
docker compose logs -f monitoring   # one line per run
```

Grafana is at http://localhost:3000 (admin / `GF_SECURITY_ADMIN_PASSWORD` from `.env`), dashboard "Steam MLOps: drift and API health". Turn drift on in the simulator (`DRIFT=on`) and the drift panels go red within a couple of runs.

Settings (env vars):

| Variable | Default | What |
|---|---|---|
| `DATABASE_URL` | none | Postgres, `postgresql://user:pw@postgres:5432/db` |
| `PREFECT_API_URL` | none | e.g. `http://prefect:4200/api` |
| `MONITOR_INTERVAL_SEC` | 60 | time between runs |
| `MONITOR_WINDOW` | 200 | latest predictions checked per run (skips under 50) |
| `DRIFT_SHARE_THRESHOLD` | 0.05 | retrain when share of drifted columns is above this |

Locally, without Docker:

```bash
pip install -r requirements-dev.txt -r monitoring/requirements.txt
pytest tests/test_drift.py tests/test_monitoring.py
python monitoring/prototype_drift.py --sample   # quick, uses the sample CSV
python monitoring/prototype_drift.py            # full data, downloads it the first time
```

Evidently 0.7.23 is the latest version and breaks on pandas 3, so it needs `pandas<3`. That's why it has its own requirements file and its own CI job (`drift-tests`).

## What gets compared

The 13 input fields turned into 19 columns:

- numbers: price, required age, achievements, languages, audio languages, screenshots, number of genres, number of categories
- categories: mac, linux, content notes, and a 0/1 flag for 8 common genres

`name` and `release_date` are left out. Names are unique and new games always have newer dates, so they'd always look like drift.

The reference is `tests/data/sample_games.csv` (300 games from the training data), the same file the simulator replays.

## Drift rule

- KS test for number columns, chi-square for category columns
- a column drifts if p < 0.05 / 19 (Bonferroni, since we test 19 columns at once)
- a batch drifts if at least one column drifts, so the threshold on share drifted is 0.05 (1 of 19 columns is 0.053)

I tried Evidently's defaults first. With 3,000+ reference rows it uses distance measures and only flags a batch when half the columns drift. That gave a lot of false alarms on small batches, and the injected drift only moves 2 or 3 of 19 columns, so it was never flagged. Same reason the threshold isn't 0.3: the simulator's drift gives a share of about 0.11, so 0.3 would never fire.

## Results

Prototype on the full data. Reference is the training set (3,293 games). Fake drift is prices x3 and half the non-Action games tagged Action.

| Compared with | Columns drifted | Alert |
|---|---|---|
| test set (824 games) | 0 / 19 | no |
| test set with fake drift | 3 / 19 (price, Action, number of genres) | yes |

Random batches of test games, 40 tries each:

| Batch size | False alarms (no drift) | Caught (with drift) |
|---|---|---|
| 50 | 5% | 100% |
| 100 | 2.5% | 100% |
| 200 | 0% | 100% |

That's why each run checks the latest 200.

End to end in Docker (Postgres, monitoring job, Grafana, a fake Prefect API), 200 normal predictions then 200 with the simulator's `moderate` drift:

| Batch | Columns drifted | Share | Grafana alert | Retrain |
|---|---|---|---|---|
| normal | 0 / 19 | 0.00 | ok | no |
| drift on | 2 / 19 (price, Action) | 0.11 | firing | one Prefect run, then cooldown |

## Still to do

- [ ] run it against Ishaan's real Prefect deployment once it's in compose
- [ ] before/after drift screenshots for the main README
