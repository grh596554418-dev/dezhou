from unittest import TestCase
from poker_ai_pro.state import StateTracker
from poker_ai_pro.observation import Field,Observation


class OpeningProgressTest(TestCase):
    def frame(self,index,dealer=1,bets=None,base=27,board=(),hero=(),surface="table"):
        if bets is None:bets={9:3,8:6}
        values={"dealer":dealer,"surface":surface,"pot.collected":base,
                "pot.total":base+sum(bets.values()),"hero.to_act":False}
        values.update({f"seat.{s}.bet":bets.get(s,0) for s in range(1,10)})
        values.update({f"hero.{s}":hero[s-1] if len(hero)==2 else None for s in (1,2)})
        values.update({f"board.{s}":board[s-1] if s<=len(board) else False for s in range(1,6)})
        return Observation(f"desktop:{index}","desktop",index*500_000_000,"h5",
                           {name:Field(value,.99) for name,value in values.items()})

    def test_first_call_can_confirm_opening_without_second_blind_only_read(self):
        tracker=StateTracker(require_table_id=False)
        self.assertIsNone(tracker.apply(self.frame(1)).hand_id)
        first=tracker.apply(self.frame(2,bets={9:3,8:6,7:6}))
        self.assertEqual(first.hand_start_kind,"opening")
        self.assertEqual(tracker.apply(self.frame(3,bets={9:3,8:6,7:6})).hand_id,first.hand_id)
        self.assertIsNone(tracker.apply(self.frame(4,dealer=9,bets={8:3,7:6})).hand_id)
        next_hand=tracker.apply(self.frame(5,dealer=9,bets={8:3,7:6}))
        self.assertNotEqual(next_hand.hand_id,first.hand_id)
        self.assertEqual(next_hand.pot,36)

    def test_two_dealt_backs_confirm_without_inventing_current_wagers(self):
        from dataclasses import replace
        tracker=StateTracker(require_table_id=False)
        tracker.apply(self.frame(1))
        next_frame=self.frame(2)
        fields={**next_frame.fields,"hero.card_backs":Field(True,.99),"pot.total":Field(78,.99)}
        for seat in range(1,10):
            fields[f"seat.{seat}.bet"]=Field(None,0)
        result=tracker.apply(replace(next_frame,fields=fields))
        self.assertEqual(result.hand_start_kind,"opening")
        self.assertIsNone(result.contributions)
        self.assertIsNone(result.pot)

    def test_backs_do_not_confirm_when_collected_base_changes(self):
        from dataclasses import replace
        tracker=StateTracker(require_table_id=False)
        tracker.apply(self.frame(1))
        next_frame=self.frame(2,base=24)
        fields={**next_frame.fields,"hero.card_backs":Field(True,.99),"pot.total":Field(78,.99)}
        for seat in range(1,10):
            fields[f"seat.{seat}.bet"]=Field(None,0)
        self.assertIsNone(tracker.apply(replace(next_frame,fields=fields)).hand_id)

    def test_rotated_dealer_can_start_after_visible_limp(self):
        from dataclasses import replace
        tracker=StateTracker(require_table_id=False)
        tracker.apply(self.frame(0))
        first=tracker.apply(self.frame(1))
        def next_deal(i, valid=True):
            obs=self.frame(i,dealer=9,bets={8:3,7:6,6:6} if valid else {8:6,7:3,6:6})
            fields={**obs.fields,"hero.card_backs":Field(True,.99)}
            fields.update({f"seat.{seat}.occupied":Field(True,.99) for seat in range(1,10)})
            return replace(obs,fields=fields)
        tracker.apply(next_deal(2,False))
        self.assertIsNone(tracker.apply(next_deal(3,False)).hand_id)
        tracker.apply(next_deal(4))
        second=tracker.apply(next_deal(5))
        self.assertEqual(second.hand_start_kind,"opening")
        self.assertNotEqual(second.hand_id,first.hand_id)

    def test_joined_flop_is_takeover_and_lobby_forgets_context(self):
        tracker=StateTracker(require_table_id=False)
        board=("2s","3d","4c")
        tracker.apply(self.frame(1,board=board))
        self.assertEqual(tracker.apply(self.frame(2,board=board)).hand_start_kind,"takeover")
        self.assertIsNone(tracker.apply(self.frame(3,surface="lobby")).hand_id)
        self.assertIsNone(tracker.apply(self.frame(4,bets={},base=0)).hand_id)
