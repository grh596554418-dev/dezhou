from unittest import TestCase,skipUnless
from unittest.mock import patch
import os

from tests import test_readouts186 as f, test_identity_lock161 as locked
from poker_ai_pro.offline_review import readouts
from poker_ai_pro.offline_review.cells198 import debit

class Controls(TestCase):
    def test_all_nine_survive_amount_recheck(self):
        t=f.Readouts186()
        t.setUp()
        v=t.v
        seats=set(range(1,10))
        v.enable187(clock=lambda:110000000)
        v.editor198=seats.__contains__
        f.display(v,f.frame(1))
        before=[b.writes for b in v.buttons]
        for call in (lambda:v.revoke186({1,4}),v.hold187,v.reset187):
            call()
            self.assertTrue(all(b.state=="normal" for b in v.buttons))
            self.assertEqual([b.writes for b in v.buttons],before)
        seats.remove(8)
        v.refresh_edit198(["test"]*9,v.editor198)
        self.assertEqual([v.seat_order[i] for i,b in enumerate(v.buttons) if b.state=="disabled"],[8])

    def test_delta_is_display_only_and_requires_matching_stack(self):
        def full(i,n,stack):
            d=f.frame(i,bet=n,stack=stack)
            d['state_status']='ok'
            d['table']['pot.total']['value']=18+n
            for item in [*d['table'].values(),*(r[k] for r in d['seats'] for k in ('stack','bet'))]:
                item.update(source='frame',evidence=d['frame'])
            return d
        stable=readouts.StableReadings()
        stable.update(full(1,6,2316),desktop=True)
        v=full(2,360,1962)
        v["display195"]=(0,)*8+(360,)
        self.assertTrue(debit(stable,v))
        v["seats"][8]["stack"]["value"]=1961
        self.assertFalse(debit(stable,v))
        self.assertEqual(stable.accepted[9,'stack']['value'],2316)

    @skipUnless(os.environ.get("POKER_TEST_TK")=="1","Tk")
    def test_dialog_allows_frame_advance_but_not_room_switch(self):
        import tkinter as tk
        root=tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        for moved in (False,True):
            c=locked.TestIdentityLock161()
            c.setUp()
            c.show(1,"甲")
            c.show(2,face=None,action="fold")
            ids=c.seats
            ids.directory.search=lambda q:[(2,"乙")]
            token=ids.edit_token198(2)
            self.assertIsNotNone(token)
            popup=readouts.edit_player(root,ids,2,lambda:None,token198=token)
            box=popup.winfo_children()[0]
            lst=next(x for x in box.winfo_children() if isinstance(x,tk.Listbox))
            lst.selection_set(0)
            c.show(3,face=None,action="fold",room="B" if moved else "A")
            with patch.object(readouts.messagebox,"showerror") as err:
                box.winfo_children()[-1].winfo_children()[0].invoke()
                self.assertEqual(err.called,moved)
            if moved:
                popup.destroy()
                self.assertNotIn(2,ids.corrections)
            else:
                self.assertIn("乙",ids.display_labels()[1])

