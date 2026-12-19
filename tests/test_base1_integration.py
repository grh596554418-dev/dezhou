from unittest import TestCase
from poker_ai_pro import foundation as f
from poker_ai_pro.poker_math import ledger,settlement,value
from poker_ai_pro.g54_offline_tree import betting_round
from poker_ai_pro.g54_preflop_approx import round_value


class Integration(TestCase):
    def test_lower_blind_domain(self):
        from tests.test_base1_legal import bound
        from poker_ai_pro.g54.p1_engine import Rejected
        b=bound([1,7],1,[])
        b.ledger=f.build_ledger({1:100,7:100},1,7,big_blind=4)
        b.provenance["blinds"]=[2,4]
        b.snapshot.remaining={1:96,7:94}
        b.snapshot.street_contributions=[2,0,0,0,0,0,4,0,0]
        with self.assertRaises(Rejected):
            f.derive_limits(b)
        b.provenance["legal_rule_profile"]["variant"]="NLHE_2_4_2_CUMULATIVE"
        self.assertEqual(f.derive_limits(b).minimum_target,8)

    def test_bad_winner(self):
        for winners in ([1,1],[True],[10],[]):
            with self.assertRaises(ValueError):
                f.split_payout(24,0,winners,1)

    def test_compatibility(self):
        for a,b in ((f.build_ledger,ledger.build_ledger),(f.settle,settlement.settle),
                    (f.incremental_ev,value.incremental_ev),(f.round_value,round_value)):
            self.assertIs(a,b)
    def test_unresolved(self):
        l=f.build_ledger({1:100,2:100},1,2,[f.Action("preflop",1,"fold")],closed=True)
        r=f.settle(l)
        self.assertIsNone(r.rake_total)
        self.assertIsNone(r.payouts)
        self.assertTrue({"squid_unknown","insurance_unknown","other_unknown","rake_eligibility_unknown"}<=set(r.unresolved))
        self.assertIsNone(f.capped_fee(33,6,"unknown"))
        self.assertEqual(f.capped_fee(999,4,"unknown"),12)
    def test_evidence(self):
        owners=["present"]*4+["absent"]*5
        dealt=tuple(range(1,10))
        for bad in (None,3,True,4.0):
            self.assertIsNone(f.observed_round(owners,bad,dealt,6))
        self.assertIsNone(f.observed_round(owners,4,dealt[:-1],6))
        self.assertEqual(f.observed_round(owners,4,dealt,6).holders,frozenset(range(1,5)))
    def test_primary_vs_side(self):
        ranks={1:6,2:5,3:4}
        pots=f.layer_pots({1:3,2:3,3:3},{1:20,2:40,3:40},[1,2,3],merge=True)
        holders=frozenset(range(3,10))
        self.assertEqual(f.round_value(holders,pots[0].eligible,ranks,2,big_blind=4),-192)
        self.assertEqual(f.round_value(holders,pots[0].eligible,ranks,1),36)
        self.assertEqual(f.round_value(holders,pots[0].eligible,{1:6,2:6,3:4},1),-126)
    def test_modeled_invalid_moves(self):
        data=dict(order=[1,2],active={1,2},pending={1,2},remaining={1:50,2:50},committed={1:3,2:6},
                  acted={},high=6,last_full=6,raises=0,callers=0,facing=None)
        for bad in [('CHECK',3),('CALL',5),('BET',12),('RAISE',7),('ALL_IN',12),
                    ('FOLD',6),('UNKNOWN',3),('RAISE',True)]:
            with self.assertRaises(ValueError):
                betting_round(data,{1:3,2:6},bad,lambda *_:('FOLD',0))
    def test_repeated_odd_chips(self):
        # Two folded contributors at different levels, same two people can win all chips.
        p=f.layer_pots(dict.fromkeys(range(1,5),3),{1:10,2:10,3:1,4:2},[1,2],merge=True)
        self.assertEqual([x.gross for x in p],[35])
        self.assertEqual(dict(f.split_payout(35,0,[1,2],1,clockwise_order=[2,1])),{2:18,1:17})
