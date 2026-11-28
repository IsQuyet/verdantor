CREATE TABLE meta (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    format_version INTEGER NOT NULL,
    format_fingerprint BLOB NOT NULL CHECK (length(format_fingerprint) = 32),
    world_id BLOB NOT NULL CHECK (length(world_id) = 16),
    generator_format TEXT NOT NULL,
    generator_spec BLOB NOT NULL CHECK (length(generator_spec) <= 65536),
    generation_id BLOB NOT NULL CHECK (length(generation_id) = 32),
    content_id BLOB NOT NULL CHECK (length(content_id) = 32),
    run_epoch BLOB NOT NULL CHECK (length(run_epoch) = 8),
    saved BLOB NOT NULL CHECK (length(saved) = 8),
    sync_marker INTEGER NOT NULL DEFAULT 0 CHECK (sync_marker IN (0, 1))
) STRICT;

CREATE TABLE natural_table (
    number INTEGER PRIMARY KEY CHECK (number BETWEEN 1 AND 4294967295),
    name TEXT NOT NULL UNIQUE,
    variant INTEGER NOT NULL CHECK (variant = 0)
) STRICT;

CREATE TABLE block_table (
    number INTEGER PRIMARY KEY CHECK (number BETWEEN 1 AND 4294967295),
    name TEXT NOT NULL,
    variant INTEGER NOT NULL CHECK (variant BETWEEN 0 AND 3),
    UNIQUE (name, variant)
) STRICT;

CREATE TABLE liquid_table (
    number INTEGER PRIMARY KEY CHECK (number BETWEEN 1 AND 4294967295),
    name TEXT NOT NULL,
    variant INTEGER NOT NULL CHECK (variant = 0 OR variant BETWEEN 257 AND 511 OR variant BETWEEN 513 AND 767),
    UNIQUE (name, variant)
) STRICT;

CREATE TABLE spaces (
    space_id INTEGER PRIMARY KEY CHECK (space_id BETWEEN 0 AND 4294967295),
    generator_format TEXT NOT NULL,
    generator_spec BLOB NOT NULL CHECK (length(generator_spec) <= 65536),
    generation_id BLOB NOT NULL CHECK (length(generation_id) = 32)
) STRICT;

CREATE TABLE chunk_state (
    space_id INTEGER NOT NULL REFERENCES spaces(space_id),
    cx INTEGER NOT NULL,
    cy INTEGER NOT NULL,
    cz INTEGER NOT NULL,
    natural_version BLOB NOT NULL CHECK (length(natural_version) = 8),
    block_version BLOB NOT NULL CHECK (length(block_version) = 8),
    liquid_version BLOB NOT NULL CHECK (length(liquid_version) = 8),
    changed BLOB NOT NULL CHECK (length(changed) = 8),
    base_hash BLOB NOT NULL CHECK (length(base_hash) = 32),
    history_epoch BLOB NOT NULL CHECK (length(history_epoch) = 8),
    brick_history BLOB NOT NULL,
    delta_presence INTEGER NOT NULL CHECK (delta_presence BETWEEN 0 AND 7),
    state_hash BLOB NOT NULL CHECK (length(state_hash) = 32),
    PRIMARY KEY (space_id, cx, cy, cz)
) WITHOUT ROWID, STRICT;

CREATE TABLE chunk_delta (
    space_id INTEGER NOT NULL,
    cx INTEGER NOT NULL,
    cy INTEGER NOT NULL,
    cz INTEGER NOT NULL,
    column_kind INTEGER NOT NULL CHECK (column_kind BETWEEN 0 AND 2),
    record BLOB NOT NULL,
    PRIMARY KEY (space_id, cx, cy, cz, column_kind),
    FOREIGN KEY (space_id, cx, cy, cz) REFERENCES chunk_state (space_id, cx, cy, cz)
) WITHOUT ROWID, STRICT;
