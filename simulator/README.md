# Traffic Simulator

Replays held-out Steam games against the FastAPI model service (`POST /predict`), writes ground-truth labels to PostgreSQL (`ground_truth`), and supports switching data drift on/off (`DRIFT=on` or live toggle without restarting).

## Quick start (local)

```bash
pip install -r simulator/requirements.txt

# 1. Start the API in another terminal
uvicorn api.main:app --port 8000

# 2. Replay 100 normal games
python -m simulator --api-url http://localhost:8000 --count 100 --interval 0.05 --drift off

# 3. Replay 100 drifted games (triggers Evidently drift alert)
DRIFT=on python -m simulator --api-url http://localhost:8000 --count 100 --interval 0.05
```

## Drift switch options

1. **Environment variable (README default):**
   ```bash
   DRIFT=on docker compose up -d --force-recreate simulator
   ```
2. **Zero-restart flag file (`DRIFT_FLAG_FILE=/tmp/drift.flag`):**
   ```bash
   docker compose exec simulator sh -c 'echo on > /tmp/drift.flag'
   docker compose exec simulator sh -c 'echo on:severe > /tmp/drift.flag'
   docker compose exec simulator sh -c 'echo off > /tmp/drift.flag'
   ```
3. **Zero-restart HTTP control endpoint (opt-in via `CONTROL_PORT=8081`):**
   ```bash
   curl -X POST http://localhost:8081/drift -H 'Content-Type: application/json' \
     -d '{"mode": "on", "profile": "severe"}'
   curl http://localhost:8081/status
   ```

## Drift profiles

Aligned with `src/steam_mlops/drift.py` (KS test on 8 numeric columns + chi-square on 11 categorical columns, Bonferroni `p < 0.05 / 19`):

- **`moderate` (default):** `regular_price * 3.0`, 50% of non-Action games tagged `Action` (2/19 columns drifted).
- **`severe`:** `regular_price * 4.0`, 70% of non-Action games tagged `Action`, `achievements * 2.5`, `n_screenshots * 2.0` (4/19 columns drifted).

## Configuration (environment variables)

| Variable | Default | Description |
|---|---|---|
| `API_URL` | `http://api:8000` | Base URL of the FastAPI service |
| `DATA_PATH` | `tests/data/sample_games.csv` | CSV of games matching the 13-field API schema (+ optional `lasting` label) |
| `DRIFT` | `off` | Initial drift switch (`on` / `off`) |
| `DRIFT_PROFILE` | `moderate` | Drift intensity (`moderate` / `severe`) |
| `DRIFT_FLAG_FILE` | *(unset)* | Optional file path polled each iteration for zero-restart toggling |
| `CONTROL_PORT` | `0` | `0` disables the control server (`port: none`); set e.g. `8081` to enable |
| `INTERVAL_SEC` | `1.0` | Delay between dispatches (`0` = max-speed burst) |
| `CONCURRENCY` | `4` | Max concurrent in-flight HTTP requests |
| `MAX_REQUESTS` | `0` | `0` = continuous replay loop; `>0` = stop after N requests |
| `DATABASE_URL` | *(unset)* | PostgreSQL connection URL for `ground_truth` writes |
| `GROUND_TRUTH_TABLE` | `ground_truth` | Target Postgres table (`prediction_id, actual_label, recorded_at`) |
| `LABEL_DELAY_SEC` | `0.0` | Optional delay before writing ground-truth labels after prediction |
| `WAIT_FOR_API` | `true` | Wait for `GET /health` to return HTTP 200 before replaying |

## Postgres contract

When `DATABASE_URL` is set **and** `POST /predict` returns a `prediction_id` field, the simulator inserts:

```sql
INSERT INTO ground_truth (prediction_id, actual_label, recorded_at) VALUES (%s, %s, %s);
```

If `DATABASE_URL` is unset or `prediction_id` is omitted (as in the placeholder API), the simulator skips DB writes cleanly without failing.
