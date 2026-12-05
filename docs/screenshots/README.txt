Group 3 MLOps demo screenshots (taken 4 Dec 2026 from one local `docker compose up --build` run)

01  docker compose ps: all 9 services up (api, mlflow, postgres, prefect healthy)
02  trainer log: initial Prefect training run registers steam-staying-power v1 (random_forest_tuned)
03  API /health: model_ready true, serving v1
04  Prefect dashboard: initial training flow run completed
05  MLflow: the 7 candidate runs in experiment steam-staying-power
06  MLflow registry: v1 with @champion alias and tags (CV PR-AUC 0.598, threshold 0.28)
07  Grafana BEFORE drift: "No drift", 0 drifted columns, alert Normal
08  Grafana API panels from Prometheus: request rate, latency p50/p95, errors
09  Grafana AFTER drift (simulator DRIFT=on): DRIFT, 2 of 19 columns drifted, alert Firing,
    PR-AUC/F1 drop on labelled predictions
10  Prefect: second flow run, started automatically by monitoring after the drift alert
11  MLflow registry: v2 registered by the retrain, @champion moved to it
12  API /health: switched to v2 without a restart

Note: PR-AUC near 0.99 on the dashboard is because the simulator replays games the model saw
in training; the honest held-out score is test PR-AUC 0.586 (screenshot 06).
v2 has the same metrics as v1 because retraining uses the same pinned dataset: the demo shows
the detect -> retrain -> redeploy mechanism.
