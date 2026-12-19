"""Synthetic history and real solver checks, never open the live database."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from poker_ai_pro import batch115, bots113, hand112, joint134, profiles132 as p, profiles253, table111


def view(seed):
    views=[]
    def choose(v):
        views.append(v)
        return ("FOLD",0) if v.due else ("CHECK",v.call)
    hand112.play(table111.deal(seed,0,button=1,bb=6),choose)
    return views[0]


def model(n,prob):
    return dict(vpip=dict(hands=n,n=n,sources=2,probabilities={"yes":prob,"no":1-prob}))


def frozen():
    audit=profiles253.audit(None)
    audit.pop("digest")
    audit.update(status="insufficient",model=model(240,.96),persons=[model(48,.92)])
    audit["digest"]=batch115._digest(audit)
    return p.attach253(dict(squid=False,bb=6,model={"undeclared_future":1}),audit)


class Bots253(TestCase):
    def test_same_view_and_state(self):
        held_changes=open_changes=weird_changes=0
        for i in range(40):
            v=view(i)
            held=p.compare253(v,seed=i,hand=0,holders=(v.seat,))
            opened=p.compare253(v,seed=i,hand=0,holders=())
            self.assertEqual(len(held),14)
            self.assertEqual(held["chaser_aggressive"],held["balanced"])
            self.assertEqual(opened["holder_conservative"],opened["balanced"])
            held_changes+=held["holder_conservative"]!=held["balanced"]
            open_changes+=opened["chaser_aggressive"]!=opened["balanced"]
            weird_changes+=held["unorthodox"]!=held["balanced"]
        self.assertTrue(min(held_changes,open_changes,weird_changes)>0)

    def test_sparse_data_fallback_and_history_actually_changes_moves(self):
        self.assertIsNone(p.attach253(p.pool(None),profiles253.audit(None)))
        v=view(5)
        self.assertEqual(p.recipe253(v,{},None),(bots113.parameters("profile"),{}))
        low=p.recipe253(v,dict(model=model(4,.96)),None)[0]
        high=p.recipe253(v,dict(model=model(240,.96)),None)[0]
        self.assertLess(high["tightness"],low["tightness"])
        self.assertLess(low["tightness"],bots113.parameters("profile")["tightness"])
        pool=frozen()
        self.assertFalse(pool["model"])
        changed=0
        for i in range(30):
            v=view(i)
            a=p.compare253(v,seed=i,hand=0)["profile"]
            b=p.compare253(v,seed=i,hand=0,profile=pool["profile253"])["profile"]
            changed+=a!=b
        self.assertTrue(changed)
        pool["profile253"]["model"].clear()
        with self.assertRaises(ValueError):
            p.checked(pool,False,6)

    def test_real_search_and_independent_holdout(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            train=joint134.search(121,1,pool=frozen(),samples=5,ledger=root,
                                  checkpoint=root/"train")
            records=[r for u in train["units"] for g in u["games"] for r in g["profiles253"]]
            self.assertTrue(any(r["inputs"].get("vpip",{}).get("scope")=="anonymous_player"
                                for r in records))
            for r in records:
                if "comparison" in r:
                    self.assertEqual(r["action"],r["comparison"]["profile"])
            test=joint134.evaluate(train,124,1,ledger=root,checkpoint=root/"test")
            self.assertIsNone(test["pool"])
            self.assertFalse(any(g["profiles253"] for u in test["units"] for g in u["games"]))
            self.assertFalse(set(sum(train["pools"],[])) & set(sum(test["pools"],[])))
