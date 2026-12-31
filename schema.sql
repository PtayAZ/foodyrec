PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS venues (
    venue_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    address TEXT NOT NULL,
    district_source TEXT NOT NULL,
    boundary_version TEXT NOT NULL,
    category TEXT NOT NULL CHECK(category IN ('food', 'cafe', 'both', 'unknown')),
    description TEXT,
    price_min_vnd INTEGER CHECK(price_min_vnd >= 0),
    price_max_vnd INTEGER CHECK(price_max_vnd >= 0),
    source_url TEXT NOT NULL UNIQUE,
    collected_at TEXT NOT NULL,
    CHECK(price_min_vnd IS NULL OR price_max_vnd IS NULL OR price_min_vnd <= price_max_vnd)
);
CREATE TABLE IF NOT EXISTS reviews (
    review_id TEXT PRIMARY KEY,
    user_id_hash TEXT NOT NULL,
    venue_id TEXT NOT NULL REFERENCES venues(venue_id),
    rating REAL CHECK(rating BETWEEN 0 AND 10),
    text TEXT,
    reviewed_at TEXT,
    source_url TEXT NOT NULL,
    collected_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS reviews_user_item ON reviews(user_id_hash, venue_id);
CREATE TABLE IF NOT EXISTS venue_price_observations (
    venue_id TEXT PRIMARY KEY REFERENCES venues(venue_id),
    raw_min_json TEXT NOT NULL,
    raw_max_json TEXT NOT NULL,
    status TEXT NOT NULL,
    source_url TEXT NOT NULL,
    collected_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS images (
    image_id TEXT PRIMARY KEY,
    venue_id TEXT NOT NULL REFERENCES venues(venue_id),
    source_url TEXT NOT NULL,
    local_path TEXT,
    sha256 TEXT,
    origin TEXT NOT NULL CHECK(origin IN ('owner', 'review', 'unknown')),
    review_id TEXT REFERENCES reviews(review_id),
    uploaded_at TEXT,
    collected_at TEXT NOT NULL,
    UNIQUE(venue_id, source_url)
);
CREATE TABLE IF NOT EXISTS crawl_log (
    id INTEGER PRIMARY KEY,
    source_url TEXT NOT NULL,
    collected_at TEXT NOT NULL,
    http_status INTEGER,
    parser_version TEXT NOT NULL,
    raw_path TEXT,
    status TEXT NOT NULL,
    detail TEXT
);
