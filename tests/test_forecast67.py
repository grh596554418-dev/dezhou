from unittest import TestCase
from forecast67 import split,score,predict,rm


def event(i,source,**extra):
    return dict(dict(hand_id=i,seq=2,player_id=8,source_sha256=source,street="flop",action="fold",
                     active=4,position="BTN",size="<=pot",prior_call=False,depth=None,raise_number="first"),**extra)


class Forecast67Tests(TestCase):
    def test_transitive_archives_and_segments(self):
        linked=[event(1,'a',source_archive_sha256='legacy'),event(2,'b',source_archive_sha256='legacy'),
                event(3,'b',source_label='20261201_123000_clip1'),event(4,'c',source_label='20261201_123000_clip2')]
        self.assertEqual(score(linked)['status'],'insufficient_independent_sources')
        self.assertEqual(sorted(map(len,split(linked+[event(5,'x')]))),[1,4])

    def test_reject_leaks(self):
        with self.assertRaises(ValueError):
            score([event(1,'a'),event(1,'b')])
        with self.assertRaises(ValueError):
            score([event(1,'a',source_archive_sha256=next(iter(rm.HELD_OUT_SOURCES)))])
        with self.assertRaises(ValueError):
            score([event(2,'a',source_label=next(iter(rm.HELD_OUT_ALIASES)))])

    def test_fold_excludes_target_and_falls_back(self):
        report=score([event(1,'a'),event(2,'b',street='river')])
        self.assertEqual(report['overall']['without_matching_prior'],2)
        self.assertEqual(report['overall']['group_uses'],0)
        for loss in report['overall']['brier'].values():
            self.assertAlmostEqual(loss,2/3)

    def test_target_action_not_input(self):
        history=[event(i,'a') for i in range(12)]+[event(i+12,'b',action='call',player_id=7) for i in range(12)]
        predicted=predict(history,event(25,'c'))
        self.assertEqual(predicted,predict(history,event(25,'c',action='raise')))
        self.assertEqual(predicted[1:],(True,True,True))
        self.assertNotEqual(predicted[0][1],predicted[0][2])
