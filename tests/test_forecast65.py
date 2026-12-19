from unittest import TestCase
from forecast65 import score,predict


def row(i,source='a',player=5,action='call',time=None):
    return dict(hand_id=i,seq=1,as_of_julian=i if time is None else time,source_sha256=source,
        raise_number='first',active=8,position='BTN',prior_call=False,size='>pot',
        depth=None,player_id=player,action=action)


class Forecast65Tests(TestCase):
    def test_same_time_and_source_exclusion(self):
        rows=[row(i) for i in range(1,6)]+[row(6,'b'),row(7,'c',time=6),row(8,'b'),row(9,'a')]
        result=score(rows)
        self.assertEqual(result,score(reversed(rows)))
        self.assertEqual([h['history']['hands'] for h in result['by_hand']],[5,5,6])
        self.assertEqual(result['personal_used'],0)
        self.assertEqual(result['brier']['frozen'],result['brier']['rolling_group'])
        self.assertAlmostEqual(result['brier']['frozen'],6/64)
        with self.assertRaises(ValueError):
            score(rows+rows[:1])

    def test_qualified_personal_shift(self):
        history=[row(i,player=6,action='fold') for i in range(15)]
        history.extend(row(i) for i in range(15,30))
        (base,group,individual),g,p=predict(history,row(32),(.4,.4,.2))
        self.assertTrue(g and p)
        self.assertGreater(group[0],base[0])
        self.assertGreater(individual[1],group[1])
        self.assertAlmostEqual(sum(individual),1.)

    def test_only_rolling_crosses_threshold(self):
        rows=[row(i) for i in range(1,6)]+[row(i,'b') for i in range(6,13)]+[row(13,'c')]
        result=score(rows)
        self.assertEqual(result['frozen_group_used'],0)
        self.assertEqual(result['group_used'],1)
        self.assertEqual(result['brier']['frozen'],result['brier']['frozen_group'])
        self.assertLess(result['brier']['rolling_group'],result['brier']['frozen_group'])
