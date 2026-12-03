-- Creates the application tables the first time the Postgres container starts.
-- (Postgres runs files in /docker-entrypoint-initdb.d only when its data volume is empty;
-- after changing this file, run `docker compose down -v` to start fresh.)
-- MLflow creates its own tables in the same database when it starts.

-- One row per API request (written by the API).
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id      TEXT PRIMARY KEY,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    -- the 13 model inputs
    name               TEXT,
    release_date       DATE,
    regular_price      DOUBLE PRECISION,
    required_age       DOUBLE PRECISION,
    achievements       DOUBLE PRECISION,
    n_languages        DOUBLE PRECISION,
    n_audio_languages  DOUBLE PRECISION,
    n_screenshots      DOUBLE PRECISION,
    mac                BOOLEAN,
    linux              BOOLEAN,
    has_content_notes  BOOLEAN,
    genres             TEXT,  -- comma-separated, e.g. 'Strategy,Indie'
    categories         TEXT,  -- comma-separated
    -- model output
    probability        DOUBLE PRECISION NOT NULL,
    label              INTEGER NOT NULL CHECK (label IN (0, 1)),
    model_version      TEXT
);
CREATE INDEX IF NOT EXISTS idx_predictions_created_at ON predictions (created_at);

-- True labels, arriving later (written by the traffic simulator).
-- Joined to predictions on prediction_id. Same columns as simulator/writer.py.
CREATE TABLE IF NOT EXISTS ground_truth (
    prediction_id  TEXT PRIMARY KEY,
    actual_label   INTEGER NOT NULL CHECK (actual_label IN (0, 1)),
    recorded_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- One row per monitoring run (written by the Evidently monitoring job, read by Grafana).
CREATE TABLE IF NOT EXISTS drift_metrics (
    id             BIGSERIAL PRIMARY KEY,
    run_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    n_rows         INTEGER NOT NULL,           -- predictions checked in this run
    n_drifted      INTEGER NOT NULL,           -- columns that drifted
    share_drifted  DOUBLE PRECISION NOT NULL,  -- n_drifted / columns checked
    dataset_drift  BOOLEAN NOT NULL,           -- did the batch drift overall?
    p_values       JSONB,                      -- {"regular_price": 0.001, ...}
    pr_auc         DOUBLE PRECISION,           -- NULL until true labels exist
    f1             DOUBLE PRECISION,           -- NULL until true labels exist
    model_version  TEXT
);
CREATE INDEX IF NOT EXISTS idx_drift_metrics_run_at ON drift_metrics (run_at);
