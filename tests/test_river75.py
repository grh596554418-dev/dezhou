"""Regression cases from the river response audit of version 74."""
from itertools import combinations
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import base73
from poker_ai_pro.continuation73 import continue_streets
from poker_ai_pro.g54.poker_math.cards import DECK
from poker_ai_pro.g54.poker_math.hand_masks import mask_rank
from poker_ai_pro.g54.poker_math.settlement import layer_pots, payout, simulation_rules, take_rake
from poker_ai_pro.g54_offline_tree import betting_round
from poker_ai_pro.postprior70 import prior, river_edge
from poker_ai_pro.response55 import probabilities
from poker_ai_pro.river75 import _safe_showdown, _split_loss_bound, safe_call
from tests.spots55 import _build


SPLIT = ('Ah','Kh','Qh','Jh','Th')
PUBLIC = ('Th','Jh','Qh','7d','3c')
ROYAL = ('Kh','Ah')
LOW = ('8d','9d')


class RiverGuard(TestCase):
    def test_eligible_raise_stays_legal_and_keeps_mass(self):
        for board,hand,price,pot in [(SPLIT,LOW,42,42),(PUBLIC,ROYAL,28,69)]:
            for minimum in (2*price, None):
                mixture,target = prior(board,hand,position='BB',due=price,call=price,
                    minimum=minimum,active=2,callers=0,raises=1,facing=(price,pot,1),
                    total=pot+price,stack=411,last=True,bb=6)
                self.assertEqual(mixture[0], 0.)
                self.assertAlmostEqual(sum(mixture), 1.)
                if minimum:
                    dist = probabilities(board,hand,'BB',price,price,minimum,2,0,1,
                                         (price,pot,1),pot+price,411,True,6)
                    self.assertGreater(mixture[2], 0.)
                    self.assertEqual(mixture[2], dist['RAISE',target])
                else:
                    self.assertEqual((mixture,target), ((0.,1.,0.),None))

    def test_public_royal_no_fold_equity(self):
        record = _build('split75',2,1,'river',dict(preflop=[(1,18),(2,18)],
            flop=[(2,0),(1,0)],turn=[(2,0),(1,0)],river=[(2,0)]))
        record['input_snapshot']['state'].update(visible_cards=list(SPLIT),hero_cards=['2d','3c'])
        # Disabling reraises isolates the one-chip extra loss from fees and odd chips.
        q = base73.run(record, samples=16, refine=False, max_raises=0)
        bet = next(a for a in q['actions'] if a['action']=='BET' and a['target']==42)
        self.assertEqual(bet['total_ev'], -1.)
        self.assertTrue(all(a['total_ev']<=0 for a in q['actions']))

    def test_after_population_and_personal_mixing(self):
        lines = dict(preflop=[(s,None) for s in (4,5,6,7,8,9,1)]+[(2,21),(3,21)],
                     flop=[(2,0),(3,0)],turn=[(2,0),(3,0)])
        record = _build('mix75',9,2,'river',lines,dict.fromkeys(range(1,10),435))
        hero = ('9s','9c')
        record['input_snapshot']['state'].update(visible_cards=list(PUBLIC),hero_cards=list(hero),
            squid_remaining=5,squid_owners=['absent']*6+['present']*3)
        record['input_snapshot']['replay']['game'] = 'classic-squid'
        deck = [c for c in DECK if c not in PUBLIC+hero]
        # Both history layers inject fold mass even with a zero prior.
        layers = ((.25,24/132,6/132,3/132),(.25,.25,0.,0.),
                  dict(chosen_group='test',chosen_personal='test'))
        for hand in (ROYAL, ('2c','4c')):
            index = list(combinations(deck,2)).index(hand)
            with (patch('poker_ai_pro.g54_offline_tree.history_by_id',return_value={}),
                  patch('poker_ai_pro.history.postscan67.scan',return_value=[{'street':'river'}]),
                  patch('poker_ai_pro.history.postmix67.mixes',return_value=layers) as mixed,
                  patch('poker_ai_pro.g54_offline_tree.bisect_right',return_value=index),
                  patch.object(base73,'adjust',wraps=base73.adjust) as adjusted):
                q = base73.run(record,history_db='stub',samples=20,refine=False)
            self.assertTrue(mixed.called)
            folds = [item.args[1] for item in adjusted.call_args_list]
            self.assertTrue(folds)
            bet = next(a for a in q['actions'] if a['action']=='BET' and a['target']==28)
            if hand == ROYAL:
                self.assertEqual(set(folds), {0.})
                self.assertEqual(bet['example'][1][1], 'RAISE')
            else:
                self.assertGreater(max(folds), 0.)

    def test_short_call_refund_and_real_side_pot(self):
        # Same short call in a tiny main pot. A matched side pot raises the
        # main-first fee to 18. An unmatched overbet is returned before fees.
        for third,expected in [(5,True),(400,False)]:
            wagers = {1:1,2:400,3:third}
            before = wagers.copy()
            self.assertEqual(safe_call(SPLIT,LOW,1,4,wagers,{1,2,3},9,6,[2,3,1],True),expected)
            self.assertEqual(wagers,before)
            self.assertTrue(safe_call(PUBLIC,ROYAL,1,4,wagers,{1,2,3},9,6,[2,3,1],True))

    def test_odd_chip_and_squid_transfer_bound(self):
        # Stress marginal calls at artificially small sunk amounts.
        args = (SPLIT,LOW,1,900,{1:5,2:905,3:1},{1,2},6,6)
        self.assertTrue(safe_call(*args,[1,2,3],True))
        self.assertFalse(safe_call(*args,[2,3,1],True))
        args = (SPLIT,LOW,1,900,{1:0,2:900},{1,2},6,6,list(range(1,10)),True)
        self.assertFalse(safe_call(*args))
        self.assertFalse(safe_call(*args,squid_holders=frozenset(range(2,9))))
        self.assertFalse(safe_call(*args,squid_holders=frozenset(range(1,8))))
        self.assertTrue(safe_call(*args,squid_holders=frozenset(range(3,10))))

    def test_future_fold_becomes_call_without_affecting_raises(self):
        for board,hand,expected in [(SPLIT,LOW,'CALL'),(PUBLIC,ROYAL,'CALL'),
                                    (PUBLIC,('2c','4c'),'FOLD')]:
            for cap in (1,3):
                with patch('poker_ai_pro.future72.choose',
                           side_effect=[('BET',42),('FOLD',0)]) as choices:
                    _,_,trace,_,_ = continue_streets({1,2},{1:18,2:18},order=[2,1],
                        capacity={1:597,2:597},positions={},board=board,shown=4,
                        holes={1:hand,2:('4s','5s')},ante=6,bb=6,rolls={5:[.9,.9]},
                        play=betting_round,max_raises=cap)
                self.assertEqual(choices.call_args_list[1].args[5],None if cap==1 else 84)
                self.assertEqual(trace[0][1][1][1],expected)

    def test_multiplayer_and_street_boundaries(self):
        args = (1,300,{1:18,2:318,3:18},{1,2,3},9,6,[2,3,1],False)
        for future in (False,True):
            self.assertTrue(safe_call(PUBLIC,ROYAL,*args,future=future))
            self.assertTrue(safe_call(SPLIT,LOW,*args,future=future))
            self.assertFalse(safe_call(PUBLIC[:4],ROYAL,*args,future=future))
            self.assertFalse(safe_call(PUBLIC,LOW,*args,future=future))

    def test_public_split_with_a_pending_player_at_both_stakes(self):
        for bb in (4,6):
            ante = 3 * (bb//2)
            cost = 50 * bb
            wagers = {1:bb, 2:bb+cost, 3:bb}
            for future in (False,True):
                self.assertTrue(safe_call(SPLIT,LOW,1,cost,wagers,{1,2,3},ante,bb,
                                          [2,3,1],False,future=future))
                # A very small dead ante and zero sunk wagers cannot cover
                # the fee on every possible continuation.
                self.assertFalse(safe_call(SPLIT,LOW,1,cost,{1:0,2:cost,3:0},
                                           {1,2,3},1,bb,[2,3,1],False,future=future))

    def test_bound_for_fully_raked_main_and_one_eligible_side(self):
        for bb in (4,6):
            for ante in (0,1,5,3*bb,3*bb+1):
                # Seat 2 contributed before folding. Seat 1 can be the only
                # eligible winner of its side pot, or split it with seat 2.
                for active in ({1,3,4},{1,2,3,4}):
                    wagers = {1:410,2:410,3:1,4:2}
                    pots = layer_pots({1:ante},wagers,active,merge=True)
                    self.assertEqual(len(pots[-1].eligible),len(active)-2)
                    _,fees = take_rake(pots,SPLIT,simulation_rules(),[],big_blind=bb)
                    self.assertEqual(sum(fees),3*bb)
                    self.assertEqual(fees[0],min(pots[0].gross,3*bb))
                    for order in ([1,2,3,4],[2,3,4,1]):
                        paid = payout(pots,fees,dict.fromkeys(active,1),order[-1],1,
                                      clockwise_order=order)
                        self.assertLessEqual(wagers[1]-paid,_split_loss_bound(ante,bb))

    def test_changing_board_classifier_matches_all_990_hands(self):
        for board,hand in [(SPLIT,LOW),(PUBLIC,ROYAL),(PUBLIC,LOW),(PUBLIC,('2c','4c')),
                           (('As','Ac','Ad','Kd','Kh'),('Ks','Kc'))]:
            mine = mask_rank(board+hand)
            best = max(mask_rank(board+pair) for pair in combinations(set(DECK)-set(board+hand),2))
            expected = (mine>best)-(mine<best)
            self.assertEqual(river_edge(board,hand),expected)
            self.assertEqual(_safe_showdown(board,hand),expected)
