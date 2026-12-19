import argparse,json
from dataclasses import asdict
from datetime import datetime,timedelta
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch
import tkinter as tk

import cv2
from PIL import Image

from poker_ai_pro.calibration import H5_831,H5_ENCODED_SIZE
from poker_ai_pro.offline_review import panel as module
from poker_ai_pro.offline_review.readouts import table_readings


def main():
    parser=argparse.ArgumentParser(description="Read an original video through the live panel, replacing only capture.")
    parser.add_argument("video",type=Path)
    parser.add_argument("--start",type=int,default=0)
    parser.add_argument("--frame",type=int,required=True)
    parser.add_argument("--started",type=datetime.fromisoformat,required=True,
                        help="Original recording start, with timezone offset")
    parser.add_argument("--game",choices=("classic-squid","standard"),default="classic-squid")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--offline-approximate", action="store_true")
    parser.add_argument("--offline-tree", action="store_true", help="Evaluate the sequential conditional betting tree")
    parser.add_argument("--show-offline", action="store_true", help="Keep the offline analysis visible after replay")
    parser.add_argument("--tree-max-raises",type=int,default=3)
    parser.add_argument("--samples", type=int, default=30_000)
    parser.add_argument("--identity",type=lambda v: tuple(map(int,v.split(":"))),action="append",default=[],
                        metavar="SEAT:PLAYER_ID")
    parser.add_argument("--offline-solver",type=Path)
    parser.add_argument("--solver-tree",type=Path)
    parser.add_argument("--solver-manifest-sha256")
    parser.add_argument("--solver-reviewed-rules", type=Path)
    args=parser.parse_args()
    if bool(args.offline_solver)!=bool(args.solver_tree):
        parser.error("Offline Solver comparison requires both manifest and exact tree")
    if args.show_offline and not (args.offline_approximate or args.offline_tree or args.offline_solver):
        parser.error("--show-offline requires offline analysis")
    if not 0 <= args.start < args.frame:
        parser.error("Require 0 <= --start < --frame")
    if args.started.utcoffset() is None:
        parser.error("--started requires a timezone")
    if args.out.exists():
        parser.error("--out must name a new directory")
    args.out.mkdir(parents=True)
    hashed=sha256(args.video.read_bytes()).hexdigest()

    def frames(_):
        capture=cv2.VideoCapture(str(args.video))
        capture.set(cv2.CAP_PROP_POS_FRAMES,args.start)
        try:
            for index in range(args.start,args.frame+1):
                ok, frame=capture.read()
                if not ok:return
                yield index,perf_counter_ns(),Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)),"desktop","recording"
        finally:
            capture.release()

    metadata=cv2.VideoCapture(str(args.video))
    fps=metadata.get(cv2.CAP_PROP_FPS);metadata.release()
    if fps<=0:raise ValueError("Unreadable original video")
    flags=argparse.Namespace(ldplayer=True,desktop=None,live_engine="g54",blinds="3/6",game=args.game,
          demo=False,layout=H5_831,templates=None,tesseract=None,content_rect=(0,0,*H5_ENCODED_SIZE),
          replay_cues=True,identity_db=module.DEFAULT_HISTORY,live_log=args.out/"panel.jsonl",g54_bundle=None)
    root=tk.Tk();root.withdraw()
    with patch.object(module,"source_frames",frames):
        panel=module.Panel(root,flags,None,None)
        panel.identities.start_playback()
        panel.vision.nickname_ocr=False
        try:
            for index in range(args.start,args.frame+1):
                if not panel.advance():raise ValueError(f"Replay stopped at frame {index}")
            obs,state,index,_=panel.review_input
            if index!=args.frame or state.hero_to_act is not True:
                failure = dict(status="INPUT_UNAVAILABLE", reason="Target frame has no confirmed hero action",
                               requested_frame=args.frame, observed_frame=index,
                               readout=asdict(state), source_sha256=hashed)
                (args.out/"replay_input_gap.json").write_text(json.dumps(failure,indent=2),encoding="utf-8")
                raise ValueError(failure["reason"])
            positions=panel.readouts.hand_positions.update(table_readings(obs,state))
            route=panel.g54_prefix.actions(state,positions)
            folded = panel.g54_prefix.stack_evidence(state, route, positions)
            for seat, player in args.identity:
                panel.identities.change(seat,player)
            results={}
            for name,switches in (("baseline",(False,True)),("history",(True,True)),("guarded",(True,True))):
                result=panel.g54.evaluate(state,tracker=panel.tracker,route=route,positions=positions,
                            identities=panel.identities.rows(),source=hashed,frame=index,
                            timestamp=args.started+timedelta(seconds=index/fps),source_basis="original_video_sha256",
                            log_path=args.out/"conditions.jsonl",switches=switches,folded_stacks=folded)
                results[name]=dict(status=result["decision_status"],ledger=result["ledger_status"],
                            reason=result.get("failure_reason"),guard=result.get("range_policy_guard"),
                            actions=result["legal_actions"],ranges=result.get("opponent_ranges"),
                            ev=result.get("ev"),evidence=result.get("conditioning"))
            report=dict(video=str(args.video),source_sha256=hashed,frame=index,fps=fps,state=asdict(state),
                        route=[asdict(event) for event in route],folded_stack_evidence=folded,readout_frames=panel.g54_prefix.rows,groups=results)
            (args.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
            print(json.dumps({k:(v["status"],v["ledger"],v["reason"]) for k,v in results.items()},ensure_ascii=False))
            comparison = None
            if args.offline_solver:
                from poker_ai_pro.g54.strategy.offline_compare import compare

                try:
                    reviewed_rules = (json.loads(args.solver_reviewed_rules.read_bytes())
                                      if args.solver_reviewed_rules else None)
                    comparison = compare(result,args.offline_solver,args.solver_tree,
                                         approved_manifest_sha256=args.solver_manifest_sha256,
                                         reviewed_rules=reviewed_rules)
                except (ValueError, KeyError, TypeError, OSError, RuntimeError) as error:
                    comparison = dict(status="INPUT_UNAVAILABLE",reason=str(error),recommendation=None)
                (args.out/"solver_comparison.json").write_text(json.dumps(comparison,indent=2),encoding="utf-8")
                widget = panel.tabs["analysis"]
                widget.configure(state="normal")
                widget.delete("1.0","end")
                widget.insert("1.0",json.dumps(comparison,indent=2))
                widget.configure(state="disabled")
            if args.offline_approximate and state.street=="preflop" and not args.offline_tree:
                from poker_ai_pro.g54_preflop_approx import evaluate

                from poker_ai_pro.history.response_models import ResponseModelSession

                approximation = evaluate(result, samples=args.samples, history_db=module.DEFAULT_HISTORY,
                                         model_session=ResponseModelSession(), database_ranges=True,
                                         profile_snapshot=panel.g54.profile_snapshot)
                generic = evaluate(result, samples=args.samples, use_route=False)
                approximation["generic"] = generic["estimates"]["baseline"]
                lines = ["OFFLINE APPROXIMATION | no formal recommendation",
                         "Fixed observed action prefix | separately calibrated responses"]
                if comparison is not None:
                    lines.append("Solver baseline | " + json.dumps({k:v for k,v in comparison.items() if k!="combos"}))
                lines.append(str(approximation["profile_snapshot"]))
                for key, item in approximation["adopted_history"].items():
                    if not item["simulated_uses"]["base"]:
                        continue
                    target, seat, active, prior_call = key.split(":")
                    lines.append(f"Raise {target}, seat {seat}, active {active}, prior call {prior_call}: "
                                 f"group {item['group']['opportunities']} ({item['chosen_group']}), "
                                 f"personal {item['personal']['opportunities']} ({item['chosen_personal']})")
                lines.extend(f"{a['street']} seat {a['seat']} {a['kind']} {a['amount']}"
                             for a in approximation["route"])
                for group, table in (("Generic",approximation["generic"]),
                                     ("Route",approximation["estimates"]["baseline"]),
                                     ("Group history",approximation["estimates"]["group_history"]),
                                     ("Group + personal history",approximation["estimates"]["base"])):
                    lines.append(group + " | chip / squid / total")
                    for action, row in table.items():
                        values = [f"{row[k]:+.2f}" if row[k] is not None else "unknown" for k in ("chip_ev","squid_ev","total_ev")]
                        lines.append(f"{action}: " + " / ".join(values))
                lines.append("Conditional leading actions (offline):")
                for name, action in approximation["leading_actions"].items():
                    lines.append(f"{name}: {action}")
                lines.append(str(approximation["guard"]))
                widget = panel.tabs["analysis"]
                widget.configure(state="normal")
                widget.delete("1.0","end")
                widget.insert("1.0","\n".join(lines))
                widget.configure(state="disabled")
                root.update_idletasks()
                (args.out/"panel_analysis.txt").write_text(widget.get("1.0","end-1c"),encoding="utf-8")

                (args.out/"offline_approximation.json").write_text(
                    json.dumps(approximation,ensure_ascii=False,indent=2),encoding="utf-8")
                print(json.dumps(approximation["leading_actions"],ensure_ascii=False))
            tree_requested = args.offline_tree or (args.offline_approximate and state.street!="preflop")
            if tree_requested:
                from poker_ai_pro.g54_offline_tree import evaluate as evaluate_tree

                try:
                    tree = evaluate_tree(result,history_db=module.DEFAULT_HISTORY,
                                         profile_snapshot=panel.g54.profile_snapshot,samples=args.samples,
                                         max_raises=args.tree_max_raises)
                except (ValueError, KeyError) as error:
                    tree = dict(status="INPUT_UNAVAILABLE",reason=str(error),recommendation=None)
                if comparison is not None:
                    tree["solver_baseline"] = {key:value for key,value in comparison.items() if key!="combos"}
                display = json.dumps(tree,ensure_ascii=False,indent=2)
                (args.out/"offline_tree.json").write_text(display,encoding="utf-8")
                widget = panel.tabs["analysis"]
                widget.configure(state="normal")
                widget.delete("1.0","end")
                widget.insert("1.0","OFFLINE CONDITIONAL TREE | no formal recommendation\n"+display)
                widget.configure(state="disabled")
                root.update_idletasks()
                (args.out/"panel_analysis.txt").write_text(widget.get("1.0","end-1c"),encoding="utf-8")
                print(tree["status"], tree.get("reason",""))
            if args.show_offline and (tree_requested or comparison is not None or args.offline_approximate):
                root.title("Poker AI Pro | Offline EV replay")
                panel.play_button.configure(state="disabled")
                widget.master.master.select(widget.master)
                root.deiconify()
                root.protocol("WM_DELETE_WINDOW", root.quit)
                root.mainloop()
        finally:
            panel.close()


if __name__=="__main__":
    main()
