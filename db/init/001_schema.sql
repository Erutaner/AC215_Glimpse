-- Glimpse relational schema. Mounted into the Postgres container at
-- /docker-entrypoint-initdb.d so it runs once when the data volume is created.
-- Vectors live in ChromaDB; this database holds everything a user can filter,
-- count, or edit.

CREATE TABLE IF NOT EXISTS photos (
    id               TEXT PRIMARY KEY,                 -- stable id derived from content hash
    rel_path         TEXT NOT NULL UNIQUE,             -- path relative to the library root
    filename         TEXT NOT NULL,
    sha256           TEXT NOT NULL UNIQUE,
    bytes            INTEGER NOT NULL,
    width            INTEGER,
    height           INTEGER,
    format           TEXT,

    -- when / where (EXIF). GPS coordinates are stored for filtering and
    -- geocoding but are never returned by the public API.
    taken_at         TIMESTAMPTZ,
    taken_at_source  TEXT,                              -- 'exif' | 'file_mtime'
    year             INTEGER,
    month            INTEGER,
    weekday          INTEGER,                           -- 0 = Monday
    hour             INTEGER,
    lat              DOUBLE PRECISION,
    lon              DOUBLE PRECISION,
    city             TEXT,
    region           TEXT,
    country          TEXT,
    place            TEXT,                              -- display label, e.g. "Lisbon, Portugal"

    -- camera (EXIF)
    camera_make      TEXT,
    camera_model     TEXT,
    lens             TEXT,
    iso              INTEGER,
    f_number         REAL,
    exposure_time    REAL,                              -- seconds
    focal_length     REAL,                              -- mm
    artist           TEXT,                              -- EXIF Artist (attribution)
    copyright        TEXT,

    -- derived by the processor
    is_screenshot    BOOLEAN NOT NULL DEFAULT FALSE,
    sharpness        REAL,                              -- variance of Laplacian
    brightness       REAL,                              -- mean luma 0..1
    clipped_frac     REAL,                              -- share of blown / crushed pixels
    aesthetic        REAL,                              -- LAION aesthetic head on CLIP embedding, ~1..10
    quality          REAL,                              -- combined 0..1 score used to pick the best of duplicates
    phash            TEXT,
    dhash            TEXT,
    tags             TEXT[] NOT NULL DEFAULT '{}',      -- top zero-shot CLIP concepts
    tag_scores       REAL[] NOT NULL DEFAULT '{}',
    embedded_model   TEXT,
    dup_group_id     TEXT,
    event_id         TEXT,

    deleted_at       TIMESTAMPTZ,                       -- soft delete (duplicate cleanup)
    ingested_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS photos_taken_at_idx ON photos (taken_at);
CREATE INDEX IF NOT EXISTS photos_year_idx     ON photos (year);
CREATE INDEX IF NOT EXISTS photos_country_idx  ON photos (country);
CREATE INDEX IF NOT EXISTS photos_city_idx     ON photos (city);
CREATE INDEX IF NOT EXISTS photos_dup_idx      ON photos (dup_group_id);
CREATE INDEX IF NOT EXISTS photos_event_idx    ON photos (event_id);
CREATE INDEX IF NOT EXISTS photos_tags_idx     ON photos USING GIN (tags);

-- Files whose bytes exactly matched an already-ingested photo. Kept so the
-- "how many files did I import" story stays honest.
CREATE TABLE IF NOT EXISTS photo_aliases (
    rel_path   TEXT PRIMARY KEY,
    photo_id   TEXT NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    sha256     TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS dup_groups (
    id             TEXT PRIMARY KEY,
    best_photo_id  TEXT,
    size           INTEGER NOT NULL,
    method         TEXT,                                -- which signals linked the group
    resolved_at    TIMESTAMPTZ,                         -- user reviewed it
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS collections (
    id              TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    kind            TEXT NOT NULL CHECK (kind IN ('auto', 'manual')),
    description     TEXT,
    cover_photo_id  TEXT,
    start_at        TIMESTAMPTZ,
    end_at          TIMESTAMPTZ,
    place           TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS collection_photos (
    collection_id TEXT NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
    photo_id      TEXT NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    added_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (collection_id, photo_id)
);

CREATE TABLE IF NOT EXISTS favorites (
    photo_id   TEXT PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- One row per processor run: the evidence trail for "which data version did
-- this container process, with which model".
CREATE TABLE IF NOT EXISTS ingest_runs (
    id            SERIAL PRIMARY KEY,
    started_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at   TIMESTAMPTZ,
    mode          TEXT,                                 -- 'initial' | 'watch'
    n_scanned     INTEGER DEFAULT 0,
    n_new         INTEGER DEFAULT 0,
    n_aliases     INTEGER DEFAULT 0,
    n_failed      INTEGER DEFAULT 0,
    embed_model   TEXT,
    data_version  TEXT,                                 -- md5 from data/raw/library.dvc when present
    notes         TEXT
);

-- Chat sessions for the photo assistant (kept small: messages are JSON).
CREATE TABLE IF NOT EXISTS chat_sessions (
    id          TEXT PRIMARY KEY,
    messages    JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
