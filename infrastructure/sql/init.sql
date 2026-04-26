-- infrastructure/sql/init.sql
-- Bootstrap schema for local development.
-- Production uses Alembic migrations.

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "pg_trgm";   -- trigram index for text search

-- ── Enums ─────────────────────────────────────────────────────────────────────
CREATE TYPE job_status AS ENUM (
    'pending', 'queued', 'processing', 'completed', 'failed', 'cancelled'
);
CREATE TYPE inference_mode AS ENUM (
    'text_to_video', 'image_to_video', 'lip_sync', 'character_consistent'
);

-- ── Users ─────────────────────────────────────────────────────────────────────
CREATE TABLE users (
    id               UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    email            VARCHAR(255) NOT NULL UNIQUE,
    hashed_password  VARCHAR(255) NOT NULL,
    is_active        BOOLEAN      NOT NULL DEFAULT TRUE,
    is_admin         BOOLEAN      NOT NULL DEFAULT FALSE,
    scopes           JSONB        NOT NULL DEFAULT '[]',
    tier             VARCHAR(32)  NOT NULL DEFAULT 'free',
    monthly_quota    INTEGER      NOT NULL DEFAULT 100,
    usage_this_month INTEGER      NOT NULL DEFAULT 0,
    metadata         JSONB,
    created_at       TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at       TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);
CREATE INDEX ix_users_email ON users (email);

-- ── API Keys ──────────────────────────────────────────────────────────────────
CREATE TABLE api_keys (
    id         UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id    UUID        NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name       VARCHAR(64) NOT NULL,
    key_hash   VARCHAR(64) NOT NULL UNIQUE,
    last_used  TIMESTAMPTZ,
    is_active  BOOLEAN     NOT NULL DEFAULT TRUE,
    expires_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX ix_api_keys_key_hash ON api_keys (key_hash);
CREATE INDEX ix_api_keys_user     ON api_keys (user_id);

-- ── Generation Jobs ───────────────────────────────────────────────────────────
CREATE TABLE generation_jobs (
    id                   UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id              UUID           NOT NULL REFERENCES users(id),
    celery_task_id       VARCHAR(36),
    status               job_status     NOT NULL DEFAULT 'pending',
    mode                 inference_mode NOT NULL,
    prompt               TEXT,
    request_payload      JSONB          NOT NULL DEFAULT '{}',
    output_video_url     VARCHAR(1024),
    output_thumbnail_url VARCHAR(1024),
    model_id             VARCHAR(255),
    adapter_id           VARCHAR(128),
    num_frames           INTEGER,
    fps                  INTEGER,
    processing_time_s    FLOAT,
    error_message        TEXT,
    priority             INTEGER        NOT NULL DEFAULT 1,
    -- Quality metrics (filled post-generation)
    clip_score           FLOAT,
    ssim_mean            FLOAT,
    temporal_consistency FLOAT,
    completed_at         TIMESTAMPTZ,
    metadata             JSONB,
    created_at           TIMESTAMPTZ    NOT NULL DEFAULT NOW(),
    updated_at           TIMESTAMPTZ    NOT NULL DEFAULT NOW()
);
CREATE INDEX ix_jobs_user_status ON generation_jobs (user_id, status);
CREATE INDEX ix_jobs_created     ON generation_jobs (created_at DESC);
CREATE INDEX ix_jobs_celery      ON generation_jobs (celery_task_id) WHERE celery_task_id IS NOT NULL;
CREATE INDEX ix_jobs_mode_status ON generation_jobs (mode, status);

-- ── Training Runs ─────────────────────────────────────────────────────────────
CREATE TABLE training_runs (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id             UUID        NOT NULL REFERENCES users(id),
    run_name            VARCHAR(128)NOT NULL,
    status              job_status  NOT NULL DEFAULT 'pending',
    base_model_id       VARCHAR(255)NOT NULL,
    dataset_path        VARCHAR(1024)NOT NULL,
    config              JSONB       NOT NULL DEFAULT '{}',
    wandb_run_url       VARCHAR(512),
    mlflow_run_id       VARCHAR(36),
    final_loss          FLOAT,
    steps_completed     INTEGER     NOT NULL DEFAULT 0,
    output_adapter_path VARCHAR(1024),
    error_message       TEXT,
    completed_at        TIMESTAMPTZ,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX ix_training_runs_user_status ON training_runs (user_id, status);
CREATE INDEX ix_training_runs_name        ON training_runs (run_name);

-- ── LoRA Adapters ─────────────────────────────────────────────────────────────
CREATE TABLE lora_adapters (
    id               UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    name             VARCHAR(128)  NOT NULL UNIQUE,
    display_name     VARCHAR(255)  NOT NULL,
    description      TEXT,
    base_model_id    VARCHAR(255)  NOT NULL,
    storage_path     VARCHAR(1024) NOT NULL,
    lora_rank        INTEGER       NOT NULL,
    lora_alpha       FLOAT         NOT NULL,
    training_run_id  UUID REFERENCES training_runs(id),
    is_public        BOOLEAN       NOT NULL DEFAULT FALSE,
    is_active        BOOLEAN       NOT NULL DEFAULT TRUE,
    owner_id         UUID          NOT NULL REFERENCES users(id),
    tags             JSONB         NOT NULL DEFAULT '[]',
    eval_metrics     JSONB,
    version          VARCHAR(32)   NOT NULL DEFAULT '1.0.0',
    created_at       TIMESTAMPTZ   NOT NULL DEFAULT NOW(),
    updated_at       TIMESTAMPTZ   NOT NULL DEFAULT NOW()
);
CREATE INDEX ix_lora_adapters_name     ON lora_adapters (name);
CREATE INDEX ix_lora_adapters_owner    ON lora_adapters (owner_id);
CREATE INDEX ix_lora_adapters_active   ON lora_adapters (is_active, is_public);

-- ── A/B Experiments ───────────────────────────────────────────────────────────
CREATE TABLE ab_experiments (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    name            VARCHAR(128) NOT NULL UNIQUE,
    description     TEXT,
    is_active       BOOLEAN      NOT NULL DEFAULT TRUE,
    traffic_split   JSONB        NOT NULL,
    arms            JSONB        NOT NULL,
    primary_metric  VARCHAR(64)  NOT NULL,
    min_sample_size INTEGER      NOT NULL DEFAULT 100,
    started_at      TIMESTAMPTZ,
    ended_at        TIMESTAMPTZ,
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE TABLE ab_assignments (
    id            UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    experiment_id UUID        NOT NULL REFERENCES ab_experiments(id),
    user_id       UUID        NOT NULL REFERENCES users(id),
    arm           VARCHAR(64) NOT NULL,
    assigned_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (experiment_id, user_id)
);
CREATE INDEX ix_ab_assignments_experiment ON ab_assignments (experiment_id);

-- ── Updated-at trigger ────────────────────────────────────────────────────────
CREATE OR REPLACE FUNCTION set_updated_at()
RETURNS TRIGGER AS $$
BEGIN NEW.updated_at = NOW(); RETURN NEW; END;
$$ LANGUAGE plpgsql;

DO $$
DECLARE t TEXT;
BEGIN
  FOREACH t IN ARRAY ARRAY['users','api_keys','generation_jobs','training_runs','lora_adapters','ab_experiments']
  LOOP
    EXECUTE format(
      'CREATE TRIGGER trg_%s_updated_at BEFORE UPDATE ON %s
       FOR EACH ROW EXECUTE FUNCTION set_updated_at()', t, t
    );
  END LOOP;
END $$;

-- ── Seed admin user (password: changeme — bcrypt hash) ────────────────────────
INSERT INTO users (id, email, hashed_password, is_admin, scopes, tier, monthly_quota)
VALUES (
    uuid_generate_v4(),
    'admin@genai-video.local',
    '$2b$12$LQv3c1yqBwEHFVJQ9cUQVOeY2S4bA9uW8fV6I5M3g1K2H4J7n8oPu',
    TRUE,
    '["admin","inference:read","inference:write","training:read","training:write"]',
    'enterprise',
    10000
) ON CONFLICT DO NOTHING;
