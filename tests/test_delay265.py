"""The delayed caption matcher must refuse a plausible but unproved call."""
from copy import deepcopy
from unittest import TestCase

from poker_ai_pro.offline_review.delay265 import resolve


def sample():
    labels=["fold"]*7+["raise",None]
    payments=[0]*7+[84,14]
    stacks=[300]*8+[250]
    rows=[]
    for i in range(5):
        chips=stacks.copy()
        actions=labels.copy()
        if i==1:
            actions[8]="call"
        if i>1:
            actions[7]=None
            chips[8]=None if i==2 else 180
        rows.append(dict(frame=i+20,capture_ns=i*120_000_000,seat=9,street="turn",
                         board=["Ac","Ad","5s","7d"],dealer=1,
                         stack_candidates=chips,action_labels=actions,
                         contributions=payments.copy() if i<3 else None if i==3 else [0]*9,
                         pot_display_candidate=202 if i<3 else 272,
                         pot=202 if i<3 else None if i==3 else 272))
    return rows,dict(frame=21,seat=9,kind="call",street="turn",basis="action_text",amount=None)


class DelayedCall(TestCase):
    def test_increment_has_caption_debit_and_confirmation(self):
        rows,action=sample()
        original=deepcopy((rows,action))
        proof=resolve(rows,action)
        self.assertEqual((proof["amount"],proof["street_total"]),(70,84))
        self.assertEqual((proof["frame"],proof["money_frame"]),(21,23))
        self.assertEqual(proof["stack_frames"],[21,23,24])
        self.assertEqual(proof["delay265"]["pot"],[202,272])
        self.assertEqual(proof["delay265"]["stack"],[250,180])
        self.assertEqual(original,(rows,action))
        self.assertIs(resolve(rows,proof),proof)

    def test_existing_amounts_and_unrelated_events_cannot_be_replaced(self):
        rows,action=sample()
        for change in (dict(amount=0),dict(amount=69),dict(kind="bet"),dict(seat=8),
                       dict(street="river"),dict(money_frame=22),dict(basis="unseen")):
            other=dict(action,**change)
            self.assertIs(resolve(rows,other),other)

    def test_interruption_between_caption_and_amount_is_not_crossed(self):
        for change in (dict(room_change=True),dict(banner=True),dict(transfers=[9]),
                       dict(board=[]),dict(street="river"),dict(dealer=3),dict(frame=25),
                       dict(capture_ns=9_000_000_000),dict(pot=203),dict(contributions=None)):
            rows,action=sample()
            rows[2].update(change)
            self.assertIs(resolve(rows,action),action,change)

    def test_ambiguous_or_new_action_invalidates_debit(self):
        for i in (2,3,4):
            rows,action=sample()
            rows[i]["action_labels"][2]="call"
            self.assertIs(resolve(rows,action),action)
        rows,action=sample()
        for r in rows:
            r["action_labels"][3]=None
        self.assertIs(resolve(rows,action),action)

    def test_stack_pot_payer_and_second_frame_must_all_agree(self):
        rows,action=sample()
        self.assertIs(resolve(rows[:-1],action),action)
        for i in (3,4):
            for seat in (0,8):
                rows,action=sample()
                rows[i]["stack_candidates"][seat]-=1
                self.assertIs(resolve(rows,action),action)
            rows,action=sample()
            rows[i]["pot_display_candidate"]+=1
            self.assertIs(resolve(rows,action),action)
        rows,action=sample()
        rows[4]["contributions"][4]=70
        self.assertIs(resolve(rows,action),action)
