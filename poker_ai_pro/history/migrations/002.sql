ALTER TABLE hands ADD COLUMN review_status TEXT NOT NULL DEFAULT 'pending'
  CHECK(review_status IN ('pending','verified','excluded'));
CREATE TABLE aliases(
  platform TEXT NOT NULL, observed_name TEXT NOT NULL, player_id INTEGER NOT NULL,
  evidence TEXT NOT NULL, confirmed_utc TEXT NOT NULL,
  PRIMARY KEY(platform, observed_name), FOREIGN KEY(platform, player_id) REFERENCES players(platform,id)
);
CREATE TABLE audits(
  id INTEGER PRIMARY KEY, source_id INTEGER REFERENCES sources(id),
  hand_id INTEGER REFERENCES hands(id), external_key TEXT, code TEXT NOT NULL,
  event_key TEXT NOT NULL UNIQUE, details_json TEXT NOT NULL, created_utc TEXT NOT NULL
);
CREATE TABLE duplicate_reviews(
  first_hand INTEGER NOT NULL REFERENCES hands(id), second_hand INTEGER NOT NULL REFERENCES hands(id),
  status TEXT NOT NULL CHECK(status IN ('suspected','confirmed','distinct')),
  canonical_hand INTEGER REFERENCES hands(id), reason TEXT NOT NULL, evidence TEXT,
  PRIMARY KEY(first_hand, second_hand), CHECK(first_hand < second_hand),
  CHECK((status = 'confirmed' AND canonical_hand IS NOT NULL AND canonical_hand IN (first_hand, second_hand))
        OR (status IN ('suspected','distinct') AND canonical_hand IS NULL))
);
CREATE TABLE preflop_opportunities(
  hand_id INTEGER NOT NULL, roster_ordinal INTEGER NOT NULL,
  vpip INTEGER NOT NULL CHECK(vpip IN (0,1)), pfr INTEGER NOT NULL CHECK(pfr IN (0,1) AND pfr <= vpip),
  PRIMARY KEY(hand_id, roster_ordinal),
  FOREIGN KEY(hand_id, roster_ordinal) REFERENCES roster(hand_id, ordinal)
);
CREATE VIEW profile_hands AS
WITH reviewed AS (
  SELECT h.* FROM hands h
  WHERE h.review_status='verified' AND h.sb > 0 AND h.bb > h.sb AND h.mode IS NOT NULL
    AND NOT EXISTS (
      SELECT 1 FROM duplicate_reviews d
      WHERE d.status='confirmed' AND h.id IN (d.first_hand,d.second_hand) AND h.id<>d.canonical_hand
    )
)
SELECT h.* FROM reviewed h WHERE NOT EXISTS (
  SELECT 1 FROM duplicate_reviews d JOIN reviewed other
    ON other.id = CASE WHEN d.first_hand=h.id THEN d.second_hand ELSE d.first_hand END
  WHERE d.status='suspected' AND h.id IN (d.first_hand,d.second_hand)
);
CREATE VIEW player_profiles AS
SELECT p.id AS player_id, p.platform, p.canonical_name, h.sb, h.bb, h.mode,
       SUM(o.vpip) AS vpip_numerator, COUNT(*) AS vpip_opportunities,
       SUM(o.pfr) AS pfr_numerator, COUNT(*) AS pfr_opportunities
FROM profile_hands h JOIN preflop_opportunities o ON o.hand_id=h.id
JOIN roster r ON r.hand_id=o.hand_id AND r.ordinal=o.roster_ordinal
JOIN players p ON p.id=r.player_id
GROUP BY p.id,h.sb,h.bb,h.mode;
