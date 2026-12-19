-- Live queries follow review, duplicate and identity changes without a refresh job.
CREATE VIEW profile_roster AS
SELECT h.id AS hand_id,h.source_id,h.sb,h.bb,h.mode,h.button_seat,h.board_raw,
       h.raw_json,h.settlement_json,r.ordinal,r.player_id,r.observed_name,r.seat,
       r.position,r.hole_cards_raw,p.platform,p.canonical_name,o.vpip,o.pfr
FROM profile_hands h JOIN roster r ON r.hand_id=h.id AND r.dealt IS NOT 0
JOIN players p ON p.id=r.player_id
LEFT JOIN preflop_opportunities o ON o.hand_id=r.hand_id AND o.roster_ordinal=r.ordinal;
