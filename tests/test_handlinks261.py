import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from poker_ai_pro.offline_review import handlinks261 as proof, hands178 as h


def mark(i, **kw):
    return h.Frame(i*1_000_000_000, 2, (), None, "compact", False,
                   None, None, ())._replace(**kw)


def observed(i, bet=0, board=(), collected=36, spent=None, **kw):
    row = dict(frame=i, pot=collected+bet, board=list(board),
               contributions=[bet]+[0]*8, stack_candidates=[500-(bet if spent is None else spent)]+[500]*8)
    row.update(kw)
    return row


def arrange(*obs):
    parts, edges = [], {}
    for i, row in enumerate(obs):
        n = row["frame"]
        parts.append(dict(id=i, start=n, end=n, terminal=[], board=",".join(row["board"]),
                          dealer=2, status="pending", boundary="surface_unconfirmed"))
        edges[i] = proof.edge(dict(observations=[row],
                                   pending_reasons=["capture93_surface_unconfirmed"]))
    return parts, edges


FLOP = ("3s","7h","9c")
SERIAL = ([0], [(0, 3, False)])


class HandLinks261(TestCase):
    def test_long_gap_and_collection_without_hole_cards(self):
        parts,edges = arrange(observed(0, 20, FLOP), observed(16, 20, FLOP),
                              observed(18, 0, FLOP+("Ks",), 56, spent=20))
        frames = [mark(i) for i in range(19)]
        self.assertEqual(len(h.group_parts(frames,parts)),3)
        g, = h.group_parts(frames,parts,edges=edges)
        self.assertEqual(g["status"], "pending")
        self.assertEqual(g["parts"], parts)
        self.assertEqual([(l["left"], l["right"], l["reason"]) for l in g["links"]],
                         [(0,16,"stacks_and_board"), (16,18,"stacks_and_board")])
        frames[2] = mark(2, board=(False,)*5)
        self.assertEqual(len(h.group_parts(frames,parts,edges=edges)),2)

    def test_multiple_links_keep_original_boundaries(self):
        parts,edges = arrange(*(observed(n,n) for n in range(0,21,5)))
        frames = [mark(i) for i in range(21)]
        self.assertEqual(len(h.group_parts(frames,parts,edges=edges)),5)
        g, = h.group_parts(frames,parts,edges=edges,cues=SERIAL)
        self.assertEqual(g["parts"],parts)
        self.assertEqual(len(g["links"]),4)
        self.assertTrue(all(z["gap_ns"]==5_000_000_000 for z in g["links"]))

    def test_serial_or_pot_alone_never_suffice(self):
        frames = [mark(i) for i in range(7)]
        for right in (observed(6,6,stack_candidates=[None]*9),
                      observed(6,6,spent=5), observed(6,6,spent=9),
                      observed(6,6,pot=41), observed(6,6,contributions=[3,3]+[0]*7)):
            parts,edges = arrange(observed(0),right)
            self.assertEqual(len(h.group_parts(frames,parts,edges=edges,cues=SERIAL)),2)

    def test_redo_blinds_and_ante_or_conflicting_money_veto_fast_visual_match(self):
        frames = [mark(i,cards=("2s","Kd")) for i in range(3)]
        for right in (observed(2, 3, collected=43), observed(2,10,stack_candidates=[487]+[497]*8)):
            parts,edges = arrange(observed(0,10),right)
            self.assertEqual(len(h.group_parts(frames,parts,edges=edges,cues=SERIAL)),2)
        parts,edges = arrange(observed(0,10),observed(2,10))
        frames[0] = frames[0]._replace(pot=46)
        frames[1] = frames[1]._replace(pot=36)
        self.assertEqual(len(h.group_parts(frames,parts,edges=edges,cues=SERIAL)),2)

    def test_no_cross_table_or_new_hand_even_with_identical_money(self):
        frames = [mark(i) for i in range(5)]
        parts,edges = arrange(observed(0,0,FLOP),observed(4,0,FLOP))
        for mid in (mark(2,boundary=True), mark(2,dealer=5), mark(2,board=("As",)),
                    mark(2,layout="full"), mark(4)):
            self.assertEqual(len(h.group_parts(frames[:2]+[mid]+frames[3:],parts,
                                               edges=edges,cues=SERIAL)),2)
        for key in proof.HARD_CUTS:
            self.assertEqual(len(h.group_parts(frames,[parts[0],dict(parts[1],boundary=key)],
                                               edges=edges,cues=SERIAL)),2)
            self.assertEqual(len(h.group_parts(frames,[dict(parts[0],reasons=["capture93_"+key]),parts[1]],
                                               edges=edges,cues=SERIAL)),2)
        for serial,changed in [(4,False),(3,True)]:
            cues = ([0,2],[(0,3,False),(2,serial,changed)])
            self.assertEqual(len(h.group_parts(frames,parts,edges=edges,cues=cues)),2)
        conflict = {i:e._replace(room=str(i)) for i,e in edges.items()}
        self.assertEqual(len(h.group_parts(frames,parts,edges=conflict,cues=SERIAL)),2)

    def test_round_log_is_optional_and_out_of_bounds_never_supplies_a_number(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"round157.jsonl"
            self.assertIsNone(proof.round_cues(path, 2))
            line = json.dumps(dict(schema=157,frame=0,serial=3))
            path.write_text(line, encoding="utf8")
            self.assertEqual(proof.round_cues(path,2), SERIAL)
            for bad in ("{", line, json.dumps(dict(schema=157,frame=2,serial=3))):
                path.write_text(line+"\n"+bad, encoding="utf8")
                self.assertIsNone(proof.round_cues(path,2))
