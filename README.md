# Which Steam Hits Keep Their Players?

INSY 684 (Enterprise Data Science), McGill, Fall 2026: final group project
**Team:** Group 3

| Member | GitHub ID |
|---|---|
| Montserrat Balleza Velazquez | dev-Montsebllza |
| Mohamed Guessous | guessous-mohamed |
| Ishaan Khanna | ishaankhanna1998 |
| Miles Koseleci-Vieira | mileskv2 |
| Ruilei Ma | rl-ma |
| Irene Wang | icecomfort |




Among Steam games that became hits (500+ reviews, released 2019–2023), we predict which ones still have **more players than expected for their size and age** years after launch, using only information available on launch day, and identify what drives staying power.

## Repository contents

| Path | What it is |
|---|---|
| `steam_staying_power.ipynb` | The full data science notebook (all five checklist sections, with outputs) |
| `Steam_Staying_Power.pptx` | Presentation slides |
| `src/steam_mlops/` | Training package and the Prefect training flow |
| `api/` | FastAPI model service |
| `frontend/` | Streamlit prediction form |
| `simulator/` | Traffic simulator with the drift switch |
| `monitoring/` | Evidently drift monitoring job |
| `docker/` | Dockerfiles and config for MLflow, Postgres, Prometheus, Grafana and Prefect |
| `docker-compose.yml` | Starts the whole system |
| `docs/` | Training notes and demo screenshots |
| `tests/` | Unit and integration tests |
| `.github/workflows/` | CI and CD pipelines |

## How to run

1. Open `steam_staying_power.ipynb` in Google Colab or Jupyter.
2. *Run all*. The first cell downloads the two data files (about 190 MB parquet + 400 MB CSV) from Hugging Face.
3. A full run takes about 5 minutes plus download time.

Libraries: pandas, numpy, scikit-learn, matplotlib (all preinstalled in Colab).

**Data:** FronkonGames, *Steam Games Dataset*, https://huggingface.co/datasets/FronkonGames/steam-games-dataset. We use the version at Hugging Face commit `ba4e26785af33bee500e96597068c6e77f4edea9` (last updated 2 October 2026); the notebook downloads exactly this version. The parquet file is the main data; the CSV adds `Discount` (to recover regular prices) and player `Tags` (used only to remove idle games). The raw data isn't committed because it exceeds GitHub's file-size limit.

## Problem

Among Steam games that became hits, we predict which ones still have more players than expected for their size and age years after launch, using only launch-day information. This repository turns that model into a small production-style system: a prediction form, a model API, experiment tracking, drift monitoring, and automatic retraining, all started with one `docker compose up`.

## Architecture

```mermaid
flowchart LR
    user([User]) --> frontend["frontend<br/>Streamlit :8501"]
    frontend -->|POST /predict| api["api<br/>FastAPI :8000"]
    api -->|load champion model| mlflow["mlflow :5000"]
    api -->|log predictions| postgres[("postgres :5432")]
    mlflow -->|backend store| postgres
    simulator["simulator"] -->|send test games| api
    simulator -->|true labels| postgres
    monitoring["monitoring<br/>Evidently"] -->|read predictions and labels| postgres
    monitoring -->|write drift_metrics| postgres
    monitoring -->|drift detected: start retrain| prefect["prefect :4200"]
    trainer["trainer<br/>training flow"] -->|serves steam-training/retrain| prefect
    trainer -->|register new champion| mlflow
    prometheus["prometheus :9090"] -->|scrape /metrics| api
    grafana["grafana :3000"] --> prometheus
    grafana --> postgres
    gh["GitHub Actions<br/>CI and CD"] -->|lint, tests, build images| ghcr["GHCR images"]
```

### Services

| Service | Port | What it does |
|---|---|---|
| frontend | 8501 | Streamlit form: enter a game, get the chance it keeps its players |
| api | 8000 | `POST /predict`, `GET /health`, `GET /metrics`; serves the `@champion` model and logs every prediction to Postgres |
| mlflow | 5000 | Experiment tracking and model registry (`steam-staying-power@champion`) |
| prefect | 4200 | Runs the training and retraining flow |
| trainer | none | Serves the flow as `steam-training/retrain` and trains once on first start if no champion exists |
| postgres | 5432 | Tables `predictions`, `ground_truth` and `drift_metrics` (also MLflow's backend store) |
| simulator | none | Replays test games against the API; `DRIFT=on` shifts the inputs and true labels are stored |
| monitoring | none | Evidently drift check on recent predictions every minute; starts a retrain when drift is high |
| prometheus | 9090 | Scrapes the API's `/metrics` |
| grafana | 3000 | Dashboards and the drift alert, provisioned from code |

## Setup

**You need:** Git and Docker Desktop (with Docker Compose). The first start downloads the training dataset (about 600 MB), so allow a few minutes and some disk space.

1. Clone the repository and open it:

   ```
   git clone https://github.com/rl-ma/steamdb-game-analytics.git
   cd steamdb-game-analytics
   ```

2. Create your settings file and choose real passwords inside it (`.env` is ignored by Git):

   ```
   cp .env.example .env
   ```

   On Windows PowerShell use `Copy-Item .env.example .env`.

3. Build and start everything:

   ```
   docker compose up --build -d
   ```

4. Check the services:

   ```
   docker compose ps
   ```

5. On the first start, the `trainer` service trains the model and registers it as `@champion`. Follow it with:

   ```
   docker compose logs -f trainer
   ```

   Until it finishes, the API reports `model_ready: false` and the frontend says the model is not loaded yet. Check progress at http://localhost:8000/health.

6. Open the tools:

   | Tool | Address |
   |---|---|
   | Prediction form | http://localhost:8501 |
   | API docs and health | http://localhost:8000/docs, http://localhost:8000/health |
   | MLflow | http://localhost:5000 |
   | Prefect | http://localhost:4200 |
   | Grafana | http://localhost:3000 (user `admin`, password from `GF_SECURITY_ADMIN_PASSWORD` in `.env`) |
   | Prometheus | http://localhost:9090 |

## Drift demo

The simulator sends normal traffic by default. Turning drift on shifts its inputs so the monitoring job should notice.

1. **Before drift.** Leave the stack running for about 5 minutes and open the Grafana drift dashboard. It should show no drift and the alert as Normal.

2. **Turn drift on.**

   Mac, Linux or Git Bash:

   ```
   DRIFT=on docker compose up -d --force-recreate simulator
   ```

   Windows PowerShell:

   ```
   $env:DRIFT="on"; docker compose up -d --force-recreate simulator
   ```

3. **After drift.** Wait a few minutes. In Grafana the drifted columns rise and the alert fires. The monitoring job then starts a retraining run in Prefect, which registers a new model version in MLflow and moves `@champion` to it. The API picks it up without a restart (check `/health` for the new `model_version`).

4. **Turn drift off again** by repeating step 2 with `DRIFT=off`.

The drift threshold and check interval are set by `DRIFT_SHARE_THRESHOLD` and `MONITOR_INTERVAL_SEC` in `docker-compose.yml`.

## Teardown

Stop everything and delete all stored data (databases, model files, dashboards, the cached dataset):

```
docker compose down -v
```

To stop but keep the data, use `docker compose down`.

## Tools

| Tool | What we use it for |
|---|---|
| MLflow | Tracks the 7 candidate training runs and holds the registered model with its `@champion` alias |
| Prefect | Runs the training flow, and the retraining run that monitoring starts |
| FastAPI | Serves predictions, validates the input and exposes request metrics |
| Streamlit | The prediction form |
| PostgreSQL | Stores predictions, true labels and drift results |
| Evidently | Measures data drift and model performance on recent traffic |
| Prometheus | Collects API request, latency and error metrics |
| Grafana | Dashboards and the drift alert, defined as code |
| Docker Compose | Starts the whole system with one command |
| GitHub Actions | Lint, tests and Docker image builds on every change (CI/CD) |

## Demo screenshots

All screenshots come from one local `docker compose up --build` run on 4 December 2026.

### The running stack

![All services up](docs/screenshots/01-docker-compose-ps-all-services-up.png)

*`docker compose ps`: every service is up.*

![Prediction form](docs/screenshots/00-frontend-prediction.jpeg)

*The frontend returns a real prediction from the running stack (here served by model version 2, after the drift-triggered retrain).*

### Training and model registry

![Initial training](docs/screenshots/02-trainer-log-initial-training-champion-v1.png)

*The trainer's first run registers `steam-staying-power` version 1.*

![Prefect training run](docs/screenshots/04-prefect-initial-training-run.png)

*Prefect: the initial training flow run completed.*

![MLflow runs](docs/screenshots/05-mlflow-7-experiment-runs.png)

*MLflow: the 7 candidate runs in the `steam-staying-power` experiment.*

![MLflow registry v1](docs/screenshots/06-mlflow-registry-v1-champion.png)

*MLflow registry: version 1 carries the `@champion` alias and its tags (CV PR-AUC 0.598, decision threshold 0.28).*

![API serving v1](docs/screenshots/03-api-health-model-v1.png)

*The API's `/health` reports `model_ready: true` and serves version 1.*

### Monitoring before and after drift

![Grafana before drift](docs/screenshots/07-grafana-before-drift.png)

*Grafana before drift: no drift, 0 drifted columns, alert Normal.*

![Grafana API panels](docs/screenshots/08-grafana-api-prometheus-panels.png)

*Grafana panels fed by Prometheus: request rate, latency (p50 and p95) and errors.*

![Grafana after drift](docs/screenshots/09-grafana-after-drift-alert-firing.png)

*Grafana after switching the simulator to `DRIFT=on`: drift detected (2 of 19 columns), alert firing, and PR-AUC and F1 fall on labelled predictions.*

### Automatic retraining

![Prefect retrain](docs/screenshots/10-prefect-drift-triggered-retrain.png)

*Prefect: a second flow run, started automatically by the monitoring job after the drift alert.*

![MLflow registry v2](docs/screenshots/11-mlflow-registry-v2-champion-after-retrain.png)

*MLflow registry: the retrain registered version 2 and moved `@champion` to it.*

![API serving v2](docs/screenshots/12-api-health-model-v2-after-retrain.png)

*The API now serves version 2 without a restart.*

### Notes on these numbers

- The PR-AUC close to 0.99 on the dashboard is high because the simulator replays games the model saw during training. The honest held-out score is the test PR-AUC of 0.586 shown in the MLflow registry screenshot.
- Version 2 has the same metrics as version 1 because retraining uses the same pinned dataset. The demo shows the mechanism: detect drift, retrain, and redeploy.

## 1. Frame the problem
- **Objective:** help developers and publishers understand which launch-day characteristics predict that a successful game keeps its players. That informs design choices and decisions about funding updates, DLC and sequels.
- **Framing:** supervised binary classification, offline (batch) learning.
- **Target, "lasting":** more current players than expected for a game of the same size (total reviews) and release year, in the top 25% of its year. Expected players come from a linear regression fitted on the training set only.
- **Metric:** PR-AUC (random guessing = 0.25), plus ROC-AUC, F1, precision and recall.

## 2. Explore the data
- After reviewing the pricing historical data we noticed that about 66% of games were on sale on the snapshot day, so the price had to be corrected to the regular price.
- Bigger hits keep proportionally more players (about 17 times the average). The biggest games also have 10 times more reviews. A simple "players per review" target was too biased toward big games, so we size-adjusted it with a regression residual. Instead of dividing players by reviews, we asked how many players a game has compared with what’s typical for a game of its size and release year.
- Replayable genres (sports, strategy, MMO, simulation) last; action and adventure don't. Online and community features (multiplayer, Workshop, level editors) go with lasting games.
- Accessibility labels added to store pages years after launch are leakage.

## 3. Prepare the data
- **Leakage audit:** dropped all post-launch columns (reviews, owners, playtime, scores, DLC count, tags, discount) and leaky category values.
- **Feature engineering:** regular price, counts (languages, screenshots, achievements, social features), description lengths, release timing, sequel flag, multi-hot genres and categories, developer/publisher history from earlier games only.
- **Pipeline:** a single scikit-learn `ColumnTransformer`, fitted on training data only. 80/20 split stratified by release year.

## 4. Measure and compare models
9 model families compared with 5-fold CV. The best defaults were random forest (PR-AUC 0.588), logistic regression (0.565) and gradient boosting (0.562), which made up the shortlist. Feature selection dropped 7 uninformative features (including release year, as the target design intended).

## 5. Fine-tune the system
- **Tuning:** randomized search with preparation choices tuned as hyperparameters.
- **Ensemble:** soft voting of the three tuned models (CV PR-AUC 0.603).
- **Test set:** PR-AUC 0.578 vs. 0.258 for random guessing and 0.552 for an untuned logistic regression. 48% of the games flagged as lasting really were (1.9× the base rate).
- **Top drivers:** genre, regular price, store categories, developer experience.
- **Robustness:** removing the language features changes nothing; an alternative "50+ players" target gives the same main conclusions.

## Assumptions and limitations
See Section 7 of the notebook: one-day player counts, reviews as a size proxy, store features that can change after launch, only hits studied, and no post-launch update or community data.
