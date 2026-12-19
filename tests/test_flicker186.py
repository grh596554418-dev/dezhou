"""Exercise the desktop display, fast revocation queue and original TTL without a UI."""
from copy import deepcopy
from time import perf_counter_ns
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image
from poker_ai_pro.calibration import H5_ENCODED_SIZE
from poker_ai_pro.offline_review import panel
from poker_ai_pro.offline_review.capture84 import DesktopCapture
from tests import test_fast90, test_readouts186


def signal(seq, previous=-1, **fields):
    return {**dict(seq=seq,capture_ns=100_000_000*seq,geometry="compact",board_count=3,
                   status="ok",reason="change",changed=("seat.9.action",),clear=True,
                   previous_clear_seq=previous,regions=("seat.9.action",)), **fields}


class Flicker186(TestCase):
    def setUp(self):
        fixture = test_readouts186.Readouts186()
        fixture.setUp()
        ui = self.ui = panel.Panel.__new__(panel.Panel)
        ui.fast_clear_seq = ui.freeze_gap_seq = -1
        ui.playing = ui.desktop = ui.async_vision = True
        ui.expiry_timer = ui.latest = ui.freeze92 = None
        ui.wager_timer = ui.training_timer = ui.training_poll = ui.formal_timer = None
        ui.tabs, ui.confirmed_readings = {}, ()
        ui.root, ui.header, ui.footer, ui.preview = Mock(), Mock(), Mock(), Mock()
        ui.training_advice, ui.training_text = Mock(), Mock()
        ui.opponent_text = Mock()
        ui.identities = Mock(playback=True)
        ui.identities.display_labels.return_value = tuple(f"P{i}" for i in range(1,10))
        ui.readouts = fixture.v
        ui.capture_worker = Mock()
        ui.capture_worker.evidence_only.return_value = False
        self.clock = self.enterContext(patch.object(panel,"perf_counter_ns",return_value=150_000_000))
        self.show(1)
        self.first = ui._visible186
        ui.training_frame = ui.training_result = ui.g54_input = ui.review_input = "obsolete"

    def show(self, i):
        raw = dict(test_readouts186.frame(i),state_status="ok",status="ok",current=True)
        payload = dict(table_readings=raw,status={})
        capture = dict(seq=i, capture_ns=raw["capture_ns"], fast90=signal(i,pot=30,collected=18,contributions=(0,)*8+(12,)))
        self.ui.write(payload,capture=capture,deadline=raw["valid_until_ns"])
        self.ui.latest = payload

    def event(self,*events):
        current = events[-1]["seq"]
        self.clock.return_value = 100_000_000*current+50_000_000
        self.ui.capture_worker.latest_notice.return_value = dict(
            seq=current+1,last_clear_seq=current,clear=False,revocations186=events)
        self.ui.check_fast90()

    def row(self,seat):
        index = self.ui.readouts.seat_order.index(seat)
        return tuple(v.get() for v in self.ui.readouts.values[index])

    def writes(self):
        ui = self.ui.readouts
        return tuple(c.changes for c in ui.header_cells), [
            tuple(v.changes for v in row[1:4]) for row in ui.values]

    def test_label_only_action_invalidates_advice_not_money_or_direct_badges(self):
        ui = self.ui
        before = self.writes()
        chain = []
        for seq in range(2,13):
            changed = ("seat.2.action",) if seq%2 else ("hero.to_act","seat.9.action")
            chain.append(signal(seq,seq-1,changed=changed,pot=30,collected=18,contributions=(0,)*8+(12,)))
            self.event(*chain)
            self.assertEqual(self.writes(),before)
            self.assertEqual(self.row(9)[1:4],("12","88","无"))
            self.assertIsNone(ui.training_frame)
            self.assertIsNone(ui.latest)
            self.assertIsNone(ui.review_input)
            self.assertEqual(ui._visible186.until,self.first.until)
            self.assertNotIn("pot.total",ui.readouts.stable.withdrawn)
            self.assertNotIn((9,"stack"),ui.readouts.stable.withdrawn)
        self.assertTrue(ui.training_advice.clear.called)
        self.assertEqual(ui.root.after.call_args.args[0],850)
        self.clock.return_value = self.first.until
        ui._expire_mask186(self.first)
        self.assertEqual(self.row(9),("P9","—","—","—","—"))

    def test_real_bet_with_other_action_withdraws_only_changed_money(self):
        header, seats = self.writes()
        action = signal(2,changed=("hero.to_act","seat.2.action","seat.9.bet","pot.total"),
                        pot=42,collected=18,contributions=(0,)*8+(24,))
        self.event(action)
        new_header, new_seats = self.writes()
        self.assertEqual([v-u for u,v in zip(header,new_header)],[0,0,1,0])
        for seat,old,new in zip(self.ui.readouts.seat_order,seats,new_seats):
            self.assertEqual([v-u for u,v in zip(old,new)], [1,1,0] if seat==9 else [0,0,0])
        self.assertEqual(self.row(9)[1:4],("待确认","待确认","无"))
        self.event(action,signal(4,2,changed=("seat.9.action",)))
        self.assertEqual(self.writes(),(new_header,new_seats))

    def test_missing_or_inconsistent_balance_instantly_blocks_amounts(self):
        self.event(signal(2,status="missing",reason="money_missing",changed=()))
        self.assertTrue(all(self.row(i)[1:3]==("待确认","待确认") for i in range(1,10)))
        self.assertEqual(self.ui.readouts.header_cells[2].get(),"总底池 待确认")
        self.show(3)
        self.event(signal(4,2,pot=100,collected=18,contributions=(0,)*8+(12,)))
        self.assertEqual(self.row(9),("P9","—","—","—","—"))
        self.assertIsNone(self.ui._visible186)

    def test_ocr_disagrees_with_fast_balance_no_partial_authority(self):
        payload = dict(table_readings=dict(test_readouts186.frame(2),current=True,status="ok",state_status="ok"))
        fast = signal(2,pot=35,collected=18,contributions=(0,)*8+(17,))
        capture = dict(seq=2,capture_ns=200_000_000,fast90=fast)
        self.assertIsNone(panel.Visible.from_frame(capture,payload,2_200_000_000))

    def test_two_dropped_events_withdraw_advice_and_only_the_changed_seats(self):
        ui = self.ui
        self.event(signal(3),signal(5,3,changed=("seat.3.bet","pot.total"),regions=("board.count",)))
        self.assertIsNone(ui.latest)
        self.assertIsNone(ui.training_frame)
        self.assertIsNone(ui.review_input)
        self.assertIsNone(ui.g54_input)
        ui.training_advice.clear.assert_called_once()
        ui.opponent_text.configure.assert_called_with(text="")
        ui._superseded186(dict(seq=2))
        self.assertEqual(self.row(9),("P9","12","88","无","—"))
        self.assertEqual(ui.readouts.header_cells[2].get(),"总底池 待确认")
        self.assertEqual(self.row(3)[1:3],("待确认","待确认"))
        self.assertEqual(self.row(4)[1:4],("0","200","无"))
        self.assertIn("待确认",ui.readouts.header_cells[1].get())
        self.assertTrue(all(b.state=="disabled" for b in ui.readouts.buttons))
        self.assertEqual(self.first.until,2_100_000_000)
        self.clock.return_value = self.first.until
        ui._expire_mask186(self.first)
        self.assertEqual(self.row(4),("P4","—","—","—","—"))

    def test_incomplete_chain_boundaries_freeze_conflict_and_expiry_fail_closed(self):
        visible = self.first
        for kwargs in (dict(reason="room_change"),dict(reason="capture_gap"),dict(status="conflict"),
                       dict(previous_clear_seq=2),dict(board_count=4),dict(board_count=None),
                       dict(freeze92={"blocked":True}),dict(regions=["room"]),dict(status="invalidated"),
                       dict(changed=["unknown"]),dict(reason="source_change"),dict(clear=False)):
            event = signal(3, **kwargs)
            notice = dict(last_clear_seq=3,revocations186=(event,))
            self.assertIsNone(visible.affected(notice,-1,450_000_000),kwargs)
        notice = dict(last_clear_seq=4,revocations186=(signal(3),))
        self.assertIsNone(visible.affected(notice,-1,450_000_000))
        self.assertIsNone(visible.affected(dict(last_clear_seq=3,revocations186=(signal(3),)),-1,visible.until))

    def test_hard_change_cancels_pending_restore_before_latest_notice(self):
        ui = self.ui
        self.event(signal(2,reason="room_change"))
        self.assertEqual(self.row(4),("P4","—","—","—","—"))
        self.clock.return_value = 350_000_000
        self.show(3)
        delay,callback,*args = ui.root.after.call_args.args
        self.assertEqual(delay,125)
        self.assertEqual(self.row(4)[1],"—")
        ui.capture_worker.latest_notice.return_value = dict(
            seq=4,last_clear_seq=4,revocations186=(signal(4,2),))
        self.clock.return_value += delay*1_000_000
        callback(*args)
        self.assertEqual(self.row(4)[1],"—")
        self.assertIsNone(ui.latest)
        self.show(5)
        self.clock.return_value = 675_000_000
        _,callback,*args = ui.root.after.call_args.args
        callback(*args)
        self.assertEqual(self.row(4)[1:4],("0","200","无"))

    def test_no_delayed_restore_after_expiry_and_confirmed_action_is_immediate(self):
        ui = self.ui
        self.event(signal(2,board_count=4))
        self.clock.return_value = 330_000_000
        self.show(3)
        _,callback,*args = ui.root.after.call_args.args
        self.clock.return_value = 2_300_000_000
        callback(*args)
        self.assertEqual(self.row(4)[1],"—")
        ui.confirmed_readings = ("pot.total",(9,"bet"),(9,"stack"))
        self.show(24)
        self.assertEqual(self.row(9)[1:3],("12","88"))
        self.assertIsNone(ui._ticket186)

    def test_hand_table_and_seat_changes_do_not_match(self):
        obs = SimpleNamespace(status="ok",source_id="desktop",frame_id=2)
        state = SimpleNamespace(status="ok",evidence=2,table_id="T",hand_id="hand",
                                seats=(True,)*9,street="flop",money_conflict=False)
        self.assertTrue(self.first.matches(obs,state))
        for field,value in [("hand_id","next"),("table_id","elsewhere"),("seats",(False,)*9),
                            ("money_conflict",True),("street","turn")]:
            other = deepcopy(state)
            setattr(other,field,value)
            self.assertFalse(self.first.matches(obs,other))

    def test_real_camera_replaces_frame_without_losing_revocation_detail(self):
        fixture = test_fast90.FastChanges()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        camera = DesktopCapture(lambda:(0,0,*H5_ENCODED_SIZE),fast_scan=True)
        self.addCleanup(camera.close)
        def emit():
            t = perf_counter_ns()
            camera._publish(Image.new("RGB",H5_ENCODED_SIZE,color=(20,130,100)),
                            dict(backend="mss",region=(0,0,*H5_ENCODED_SIZE),capture_ns=t,snapshot_ns=t))
        emit()
        fixture.labels.return_value = (None,)*8+("fold",)
        emit()
        emit()
        newest = camera.latest_notice()
        self.assertFalse(newest["clear"])
        self.assertEqual(newest["revocations186"][-1]["changed"],("seat.9.action",))
        newest["revocations186"][-1]["reason"] = "tampered"
        self.assertEqual(camera.latest_notice()["revocations186"][-1]["reason"],"change")
        with camera._lock:
            for i in range(3,35):
                camera._revoke186_locked(signal(i))
        self.assertEqual(len(camera.latest_notice()["revocations186"]),24)
