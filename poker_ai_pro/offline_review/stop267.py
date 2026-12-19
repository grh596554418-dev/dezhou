"""Optional stop at a visual receipt. No authority to settle or import a hand."""
from .hands178 import read

SECOND = 1_000_000_000
WAIT_NS = 180 * SECOND
GAP_NS = 3 * SECOND
OCCLUSION_NS = 8 * SECOND


def _sample(obs):
    if isinstance(obs, dict):
        return obs

    def value(key):
        f = obs.fields.get(key)
        if f and f.confidence >= .78 and "conflict" not in (f.reason or ""):
            return f.value

    frame = read(obs)
    return dict(capture_ns=frame.ns, dealer=frame.dealer, room=frame.room, status=obs.status,
                room_change=value("identity.room_change"), layout=frame.layout,
                banner=value("hand.settlement_banner"), squid_animation=value("hand.squid_settlement_animation"),
                hero=frame.cards, board=frame.board, pot=frame.pot, collected=frame.collected,
                action_labels=value("hand.action_labels"),
                contributions=[value(f"seat.{s}.bet") for s in range(1,10)],
                stack_candidates=[value(f"seat.{s}.stack_candidate") for s in range(1,10)])


def _positive(n):
    return type(n) is int and n > 0


def _compact_caption(frame, canonical, now):
    """Use the compact receipt cue only for the stop control. Never modify
    desktop observations, the action ledger or recommendation inputs.
    """
    from ..calibration import H5_ENCODED_SIZE, REFERENCE_SIZE
    from ..replay_cues import COMPACT_POT, TERMINAL, detail, gray_crop, score_template
    if getattr(frame, "size", None) != H5_ENCODED_SIZE:
        return False
    x, y, right, bottom = TERMINAL["compact"]
    if canonical and canonical[0] is frame and canonical[1] == now and canonical[2] is not None:
        crop = gray_crop(canonical[2], (x, y, right, bottom))
    else:
        # Same area interpolation as vision.normalized. Restrict processing
        # to a narrow column aligned with the 3:2 horizontal pixel grid.
        import cv2
        import numpy as np
        left = x - x%2
        width = right + right%2 - left
        with frame.crop((left*3//2, 0, (left+width)*3//2, frame.height)) as strip:
            image = cv2.resize(np.asarray(strip), (width, REFERENCE_SIZE[1]), interpolation=cv2.INTER_AREA)
        crop = cv2.cvtColor(image[y:bottom, x-left:right-left], cv2.COLOR_RGB2GRAY)
    return score_template(detail(crop), COMPACT_POT) >= .88


def _new_blinds(r):
    bets = r.get("contributions") or ()
    if len(bets) != 9 or not all(type(n) is int and n >= 0 for n in bets):
        return False
    posted = sorted(n for n in bets if n)
    return posted in ([2,4],[3,6]) and r.get("pot") in {
        sum(posted)+n*posted[0] for n in range(2,10)}


class Stop267:
    """Observe saved desktop samples. Only an explicit request arms the stop.

    All times share the recorder's perf_counter_ns clock. The caller may poll
    even without incoming images. A nonempty return means seal exactly once.
    """
    def __init__(self):
        self.pending = False
        self.deadline = None
        self.last = self.visible = None
        self.dealer = self.room = self.layout = None
        self.board_seen = False
        self.receipts = 0
        self.before = self.credit = ()
        self.keep_frame = True

    def cancel(self):
        self.__init__()

    def _end(self, reason, keep=False):
        armed = self.pending
        self.cancel()
        self.keep_frame = keep
        if armed:
            return reason

    def request(self, now_ns):
        if self.pending:
            return self.poll(now_ns)
        if (not self.dealer or self.last is None or not 0 <= now_ns-self.last < GAP_NS or
                self.visible is None or now_ns-self.visible >= OCCLUSION_NS):
            self.cancel()
            return "未确认进行中的手牌，已立即停录"
        self.pending = True
        self.deadline = now_ns + WAIT_NS

    def poll(self, now_ns):
        if not self.pending:
            return
        if now_ns >= self.deadline:
            return self._end("等待本手结算超时，已停录，请复核末手")
        if not 0 <= now_ns-self.last < GAP_NS:
            return self._end("采集中断，已停录，请复核末手")
        if now_ns-self.visible >= OCCLUSION_NS:
            return self._end("桌面持续不可见，已停录，请复核末手")

    def observe(self, obs, frame=None, canonical=None):
        r = _sample(obs)
        now = r.get("capture_ns")
        self.keep_frame = True
        if type(now) is not int or (self.last is not None and not 0 < now-self.last < GAP_NS):
            return self._end("采集时间中断，已停录，请复核末手")
        reason = self.poll(now)
        if reason:
            return reason
        self.last = now
        status, room, layout = r.get("status"), r.get("room"), r.get("layout")
        dealer = r.get("dealer")
        if (r.get("room_change") or (room and self.room and room != self.room) or
                (layout and self.layout and layout != self.layout)):
            return self._end("已换桌，停止本次录制")
        # A squid or insurance overlay can temporarily mask the table or dealer.
        if status in ("layout_mismatch", "table_layout_unconfirmed") or r.get("squid_animation"):
            if self.visible is not None and now-self.visible >= OCCLUSION_NS:
                return self._end("桌面持续不可见，已停录，请复核末手")
            return
        if status != "ok":
            return self._end("已离开牌桌或采集异常，已停录")
        self.visible = now
        if dealer and self.dealer and self.dealer != dealer:
            if self.pending:
                return self._end("已到下一手边界，已停录")
            self.cancel()
            self.last = self.visible = now
        self.room, self.layout = room or self.room, layout or self.layout
        if (self.pending and frame is not None and layout == "compact" and
                r.get("banner") is False and not _positive(r.get("pot")) and
                _compact_caption(frame, canonical, now)):
            r = dict(r, banner=True)
        board = r.get("board") or ()
        cleared = len(board) == 5 and all(x is False for x in board)
        stacks = tuple(r.get("stack_candidates") or ())
        if r.get("banner") is True:
            if not self.dealer or dealer != self.dealer:
                return
            self.receipts += 1
            self.board_seen |= any(board)
            # A banner alone is not collection. After a board was visible,
            # require an explicit five-slot clear and readable table balances.
            # A preflop fold instead requires a stable positive stack credit.
            if not cleared or len(stacks) != 9:
                self.credit = ()
                return
            readable = sum(type(n) is int and n >= 0 for n in stacks)
            gains = tuple((s,y) for s,(x,y) in enumerate(zip(self.before, stacks))
                          if type(x) is int and type(y) is int and y > x)
            if (self.receipts >= 2 and readable >= 2 and
                    (self.board_seen or (gains and gains == self.credit))):
                return self._end("本手已收池，已停录", keep=True)
            self.credit = gains
            return
        if self.receipts >= 2 and cleared and _new_blinds(r):
            return self._end("已到下一手盲注，已停录")
        active = (_positive(r.get("pot")) or _positive(r.get("collected")) or
                  any(board) or r.get("hero") or any(r.get("action_labels") or ()))
        if not self.pending and cleared and not active and r.get("banner") is False:
            self.cancel()
        elif dealer and r.get("banner") is False and active:
            self.dealer = dealer
            self.board_seen |= any(board)
            if self.receipts == 0:
                self.before = stacks
