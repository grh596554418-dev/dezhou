from unittest import TestCase
from route65 import fixture, controls, query, _validated
from tests.spots55 import _build


class Route65(TestCase):
    def test_three_and_nine_same_state_different_route(self):
        for n in (3,9):
            a,b=[fixture(n,street) for street in ('flop','turn')]
            self.assertEqual(a['input_snapshot']['state'],b['input_snapshot']['state'])
            x,y=[_validated(r)[3] for r in (a,b)]
            self.assertNotEqual(x.pop('route'),y.pop('route'))
            self.assertEqual(x,y)
            left,right=[query(r,32) for r in (a,b)]
            self.assertNotEqual(left['math']['ranges']['seats'][2]['effective_combos'],
                                right['math']['ranges']['seats'][2]['effective_combos'])
            self.assertNotEqual(left['math']['actions'][1]['combined_ev'],
                                right['math']['actions'][1]['combined_ev'])

    def test_preflop_initiative_survives(self):
        lines=dict(flop=[(2,0),(3,0),(1,0)],turn=[(2,0),(3,0),(1,0)],river=[(2,32),(3,32)])
        a,b=[_build('initiative65',3,1,'river',dict(lines,preflop=x))
             for x in ([(1,17),(2,17),(3,17)],[(1,6),(2,17),(3,17),(1,17)])]
        self.assertEqual(a['input_snapshot']['state'],b['input_snapshot']['state'])
        x,y=[query(r,8)['math']['ranges']['seats'][2] for r in (a,b)]
        self.assertNotEqual(x['preflop'],y['preflop'])
        self.assertNotEqual(x['effective_combos'],y['effective_combos'])

    def test_future_isolation(self):
        findings=controls(fixture(3,'turn'))
        self.assertTrue(findings['external_outcome_ignored'])
        self.assertIn('decision frame',findings['future_timestamp_rejected'])
