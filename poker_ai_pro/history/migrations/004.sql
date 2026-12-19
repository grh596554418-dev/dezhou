CREATE TABLE opponent_reveals (
  hand_id INTEGER NOT NULL, roster_ordinal INTEGER NOT NULL,
  kind TEXT NOT NULL CHECK(kind IN ('showdown','voluntary')),
  cards TEXT, evidence TEXT NOT NULL CHECK(length(trim(evidence))>0),
  frames_json TEXT NOT NULL DEFAULT '[]' CHECK(json_valid(frames_json) AND json_type(frames_json)='array'),
  PRIMARY KEY(hand_id,roster_ordinal,kind),
  FOREIGN KEY(hand_id,roster_ordinal) REFERENCES roster(hand_id,ordinal)
);
