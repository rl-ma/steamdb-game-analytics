<p align="center">
  <img src="./assets/readme/hero.svg" width="100%" alt="steam-staying-power: predict which Steam hits keep their players years after launch">
</p>

<h3 align="center">Predict which Steam hits still hold their players years after launch</h3>

<p align="center">
  Size-adjusted player retention predicted purely from launch-day metadata — shipped as a full 10-service MLOps stack.<br>
  MLflow · Prefect · FastAPI · Streamlit · PostgreSQL · Evidently · Prometheus · Grafana · Docker Compose
</p>

<br>

<p align="center">
  <img src="./assets/readme/section-what.svg" width="100%" alt="01 What it does: launch-day metadata in, size-adjusted player retention out">
</p>

<p align="center">
  <img src="./docs/screenshots/00-frontend-prediction.jpeg" width="100%" alt="Streamlit prediction form returning live model predictions from the running stack">
</p>

- **Zero launch-day leakage.** Drops all post-launch columns (reviews, owners, playtime, scores, DLC counts, tags, sale discounts) and recovers regular launch prices for the `66%` of games discounted on snapshot day.
- **Size- and age-adjusted target.** Defines *"lasting"* via a training-only regression residual (top `25%` of current players given review count and release year), removing mega-hit size bias.
- **Outperforms baselines cleanly.** A soft-voting ensemble of Random Forest, Logistic Regression, and Gradient Boosting reaches **`0.578` test PR-AUC** (vs. `0.258` random; **`48%`** of flagged games truly last — `1.9×` the base rate).
- **Self-healing MLOps loop.** Switch `DRIFT=on` to watch Evidently detect feature drift, Grafana fire an alert, Prefect trigger retraining, MLflow promote `@champion` v2, and FastAPI hot-reload with zero downtime.

<br>

<p align="center">
  <img src="./assets/readme/section-how.svg" width="100%" alt="02 How it works: drift detection triggers automatic retraining and live redeployment">
</p>

1. **Frame & clean the data.** Load FronkonGames' Steam Games Dataset (500+ reviews, released 2019–2023), drop idle games and post-launch leakage, and build a single training-only `ColumnTransformer` (80/20 split stratified by release year).
2. **Train & register the champion.** Compare 9 model families with 5-fold CV, tune the top 3 via randomized search, and register the soft-voting ensemble (`CV PR-AUC 0.603`, threshold `0.28`) as `steam-staying-power@champion` in MLflow.
3. **Serve & log live traffic.** FastAPI (`:8000`) serves predictions to the Streamlit form (`:8501`) and logs every request + ground truth to PostgreSQL (`:5432`) while Prometheus (`:9090`) scrapes latency and error metrics.
4. **Detect drift & retrain automatically.** Evidently scans recent traffic every minute; when drift crosses `DRIFT_SHARE_THRESHOLD`, Grafana (`:3000`) alerts and Prefect (`:4200`) launches `steam-training/retrain` to register and promote a fresh `@champion`.

```mermaid
flowchart LR
    user([User]) --> frontend["Streamlit :8501"] --> api["FastAPI :8000"]
    api --> mlflow["MLflow :5000"]
    api --> postgres[("Postgres :5432")]
    simulator["Simulator (DRIFT=on/off)"] --> api
    simulator --> postgres
    monitoring["Evidently Monitor"] --> postgres
    monitoring -->|drift alert| prefect["Prefect :4200"] --> trainer["Trainer"] --> mlflow
    prometheus["Prometheus :9090"] --> api
    grafana["Grafana :3000"] --> prometheus
    grafana --> postgres
```

<br>

<p align="center">
  <img src="./assets/readme/section-start.svg" width="100%" alt="03 Get started: boot the full 10-service MLOps stack with one docker compose up">
</p>

### Option 1 · Run the full MLOps stack (Docker)

Requires Git and Docker Desktop (first start downloads ~600 MB of pinned Steam data from Hugging Face).

```bash
git clone https://github.com/rl-ma/steamdb-game-analytics.git
cd steamdb-game-analytics
cp .env.example .env
docker compose up --build -d
docker compose logs -f trainer
```

Open **Streamlit** at <http://localhost:8501>, **API docs** at <http://localhost:8000/docs>, **MLflow** at <http://localhost:5000>, **Prefect** at <http://localhost:4200>, and **Grafana** at <http://localhost:3000>.

**Trigger the live drift & auto-retrain demo:**

```bash
DRIFT=on  docker compose up -d --force-recreate simulator   # Watch Grafana alert & Prefect promote v2
DRIFT=off docker compose up -d --force-recreate simulator   # Return to normal traffic
docker compose down -v                                      # Full teardown & volume cleanup
```

### Option 2 · Run the standalone notebook

Open [`steam_staying_power.ipynb`](steam_staying_power.ipynb) in Google Colab or Jupyter and click **Run all** (~5 minutes plus dataset download).

<details>
<summary><strong>Demo screenshots (full end-to-end drift &amp; retrain run)</strong></summary>
<br>

- **Stack healthy:** `docs/screenshots/01-docker-compose-ps-all-services-up.png`
- **Training & MLflow v1 `@champion`:** `docs/screenshots/02-trainer-log-initial-training-champion-v1.png` · `04-prefect-initial-training-run.png` · `05-mlflow-7-experiment-runs.png` · `06-mlflow-registry-v1-champion.png` · `03-api-health-model-v1.png`
- **Monitoring before & after drift:** `docs/screenshots/07-grafana-before-drift.png` · `08-grafana-api-prometheus-panels.png` · `09-grafana-after-drift-alert-firing.png`
- **Auto-retrain & v2 live hot-reload:** `docs/screenshots/10-prefect-drift-triggered-retrain.png` · `11-mlflow-registry-v2-champion-after-retrain.png` · `12-api-health-model-v2-after-retrain.png`

*Note: On the live simulator dashboard, PR-AUC approaches 0.99 because the simulator replays training games; the honest held-out test PR-AUC is `0.578` (`0.586` in MLflow registry).*

</details>

<details>
<summary><strong>Services, files &amp; team</strong></summary>
<br>

```text
steam_staying_power.ipynb    full 5-stage data science notebook (with outputs)
Steam_Staying_Power.pptx     final presentation slides
src/steam_mlops/             training package & Prefect retraining flow
api/                         FastAPI model service (/predict, /health, /metrics)
frontend/                    Streamlit prediction form
simulator/                   live traffic replay with DRIFT=on/off switch
monitoring/                  Evidently data & performance drift monitor
docker/ & docker-compose.yml 10-service stack (MLflow, Postgres, Prometheus, Grafana, Prefect)
tests/ & .github/workflows/  unit/integration tests & CI/CD pipelines
```

**INSY 684 (Enterprise Data Science) · McGill Desautels MMA · Group 3:**  
Montserrat Balleza Velazquez (`dev-Montsebllza`) · Mohamed Guessous (`guessous-mohamed`) · Ishaan Khanna (`ishaankhanna1998`) · Miles Koseleci-Vieira (`mileskv2`) · Ruilei Ma (`rl-ma`) · Irene Wang (`icecomfort`)

</details>

<br>

<p align="center">
  INSY 684 · McGill Desautels MMA · Built with scikit-learn, MLflow, Prefect, Evidently &amp; Docker
</p>
