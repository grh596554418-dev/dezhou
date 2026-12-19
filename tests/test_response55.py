from unittest import TestCase
from poker_ai_pro.response55 import probabilities,choose
from poker_ai_pro.g54_offline_tree import betting_round


def dist(**options):
    row=dict(board=(),hand=('Ac','8d'),position='CO',due=24,call=24,
             minimum=42,players=5,callers=0,raises=1,facing=(18,36,2),
             total=60,stack=597,last=False)
    return probabilities(**dict(row,**options))


class Response55(TestCase):
    def test_price_depth_position_callers(self):
        def fold(**kw):
            return dist(**kw)['FOLD',0]
        self.assertLess(fold(total=120),fold())
        self.assertGreater(fold(stack=45),fold())
        self.assertLess(fold(position='BTN'),fold(position='UTG'))
        self.assertLess(fold(callers=2),fold())
        self.assertLess(fold(last=True),fold())
        self.assertGreater(fold(players=9),fold(players=3))
        self.assertGreater(dist(callers=1)['RAISE',87],dist()['RAISE',66])

    def test_blocker_draw_and_short(self):
        def raise_mass(board,hand):
            return next(iter(dist(board=board,hand=hand).values()))
        river='Jh 8h 5h 4d 2c'.split()
        self.assertGreater(raise_mass(river,['Ah','Kd']),raise_mass(river,['As','Kd']))
        self.assertGreater(raise_mass(river[:3],['Ah','Kd']),raise_mass(river[:3],['As','Kd']))
        self.assertIn(('ALL_IN',30),dist(stack=30,minimum=30))
        self.assertEqual(set(dist(stack=8,call=8,minimum=None)),{('CALL',8),('FOLD',0)})
        self.assertEqual(dist(minimum=None,call=0,due=0),{('CHECK',0):1.})
        with self.assertRaises(ValueError):
            dist(board=['Ac','2h','3s'])

    def test_sampler(self):
        for n in range(2,10):
            for k in (0,3,4,5):
                args=('2h 4h 7s Jh 9d'.split()[:k],('Ah','Kh'),'BTN',24,24,42,
                      n,0,1,(18,36,2),60,600,False)
                row=probabilities(*args)
                self.assertAlmostEqual(sum(row.values()),1.)
                left=0
                for a,p in row.items():
                    self.assertGreater(p,0)
                    self.assertEqual(choose(*args,left+p/2),a)
                    left+=p

    def test_sequential_overcalls(self):
        seats=[1,2,3,4]
        init=dict(order=seats,active=set(seats),pending=set(seats),
                  remaining=dict.fromkeys(seats,600),committed=dict.fromkeys(seats,0),
                  acted={},high=0,last_full=6,raises=0,callers=0,facing=None)
        seen=[]
        def respond(s,due,call,minimum,n,callers,raises,facing,total,stacks):
            seen.append(callers)
            args=(('Ks','5c','2c'),('Kd','Ad'),'CO',due,call,minimum,n,
                  callers,raises,facing,total+12,stacks[s],s==4)
            probs=probabilities(*args)
            return choose(*args,next(iter(probs.values()))+probs['CALL',call]/2)
        live,paid,_,_,_=betting_round(init,dict.fromkeys(seats,6),('BET',12),respond)
        self.assertEqual(seen,[0,1,2])
        self.assertEqual(paid,dict.fromkeys(seats,18))
        self.assertEqual(live,set(seats))
