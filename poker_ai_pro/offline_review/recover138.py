"""Retry only transient capture loss. A fresh opening is mandatory afterwards."""
from ..capture import CaptureError
from .observed_route import ObservedRoute

DELAYS = (250,750,1500)


def retry(panel,error):
    if (not isinstance(error,CaptureError) or error.status!="capture_unavailable" or
            not panel.desktop or not panel.playing or panel.args.demo or
            panel.recording is None or getattr(panel,"closing",False)):
        return False
    attempt = getattr(panel,"_attempt138",0)
    if attempt>=len(DELAYS):
        return False
    panel._attempt138 = attempt+1
    panel._delay138 = DELAYS[attempt]
    panel._recheck138 = True
    panel.clear("采集暂不可用，清除旧读数后重试",preview=True)
    panel.stop_capture()
    panel.capture_integrity = None
    panel.tracker.invalidate("capture_retry")
    panel.observed_route = ObservedRoute()
    panel.g54_input = panel.review_input = panel.training_result = None
    if panel.g54:
        panel.g54_prefix.__init__(panel.g54.blinds[0])
        panel.g54.reset_profiles()
    elif getattr(panel,"desktop_decision",None):
        panel.desktop_decision.reader.set_lineup({})
    locked = getattr(panel.identities,"panel_names",False) is True
    if locked:
        panel.identities.start_playback(resume=True)
    else:
        panel.identities.start_playback()
    if panel.vision is not None:
        panel.vision.nickname_seats = panel.identities.unlocked260() if locked else set(range(1,10))
    panel.last_notice = f"采集中断，正在重试 {attempt+1}/{len(DELAYS)}，等待重新确认开局"
    panel.footer.configure(text=panel.last_notice)
    return True


def pending(panel,obs,state,audit):
    if not getattr(panel,"_recheck138",False):
        return False
    if (obs.status=="ok" and state.status=="ok" and state.evidence==obs.frame_id and
            state.street=="preflop" and state.hand_start_kind=="opening" and
            audit and not audit.get("gap_reason") and audit["pot"]["status"]=="balanced"):
        panel._recheck138 = False
        panel._attempt138 = 0
        panel.last_notice = ""
        return False
    return True
