CREATE TABLE sources(
  id INTEGER PRIMARY KEY, locator TEXT NOT NULL, sha256 TEXT NOT NULL,
  adapter TEXT NOT NULL, platform TEXT NOT NULL, imported_utc TEXT NOT NULL,
  UNIQUE(platform, locator, sha256)
);
CREATE TABLE players(
  id INTEGER PRIMARY KEY, platform TEXT NOT NULL, canonical_name TEXT NOT NULL,
  UNIQUE(platform, canonical_name), UNIQUE(platform, id)
);
CREATE TABLE hands(
  id INTEGER PRIMARY KEY, source_id INTEGER NOT NULL REFERENCES sources(id),
  external_key TEXT NOT NULL, content_hash TEXT NOT NULL, legacy_source TEXT,
  table_key TEXT, started_utc TEXT, timestamp_raw TEXT, timestamp_basis TEXT NOT NULL DEFAULT 'unknown',
  sb INTEGER, bb INTEGER, mode TEXT, button_seat INTEGER CHECK(button_seat BETWEEN 1 AND 9),
  board_raw TEXT, raw_json TEXT NOT NULL, dedup_key TEXT, settlement_json TEXT,
  UNIQUE(source_id, external_key)
);
CREATE TABLE roster(
  hand_id INTEGER NOT NULL REFERENCES hands(id), ordinal INTEGER NOT NULL,
  player_id INTEGER REFERENCES players(id), observed_name TEXT NOT NULL,
  seat INTEGER CHECK(seat BETWEEN 1 AND 9), position TEXT,
  dealt INTEGER CHECK(dealt IN (0,1)), stack_start INTEGER, hole_cards_raw TEXT,
  PRIMARY KEY(hand_id, ordinal), UNIQUE(hand_id, player_id), UNIQUE(hand_id, seat)
);
CREATE TABLE events(
  hand_id INTEGER NOT NULL REFERENCES hands(id), seq INTEGER NOT NULL,
  roster_ordinal INTEGER, street TEXT, kind TEXT, amount INTEGER,
  raw_amount TEXT, amount_semantics TEXT, raw_json TEXT NOT NULL,
  provenance TEXT NOT NULL CHECK(provenance IN ('imported','inferred','unknown')),
  PRIMARY KEY(hand_id, seq),
  FOREIGN KEY(hand_id, roster_ordinal) REFERENCES roster(hand_id, ordinal)
);
CREATE INDEX ix_hands_external ON hands(external_key);
CREATE INDEX ix_hands_dedup ON hands(dedup_key);
