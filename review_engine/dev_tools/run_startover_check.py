"""Scratch driver: stop at the video pass, start again, answer 'Start over'.
Usage: run_startover_check.py <agent_dir> <phase2_dir> <tag>"""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

agent, P2, TAG = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, agent)
from review_ui import engine, protocol  # noqa: E402
from review_ui.scripted import ScriptedReviewer  # noqa: E402

ROOT = P2 / "engine_root"
SRC = P2 / "sessions" / "mini_pnb106_a"
spec_a = json.loads((P2 / "spec_a.json").read_text())
fails = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg, flush=True)
    if not cond:
        fails.append(msg)


def wait_exit(run, timeout=300):
    try:
        return run["proc"].wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        engine.kill_launched(run["proc"])
        return None


def serve_until_pass(sd, run, rev, n_pass_before):
    """Answer questions (and the scripted passes) until a pass beyond the
    scripted ones is pending; return that request."""
    d = run["folder"]
    t0 = time.time()
    while time.time() - t0 < 600 and run["proc"].poll() is None:
        protocol.touch_window_alive(d)
        req = protocol.pending_request(d, token=rev.token)
        if req is not None and req["kind"] == "pass" and rev.n_pass == n_pass_before:
            return req
        rev.step()
        time.sleep(0.2)
    return None


sd = P2 / "runs" / ("startover" + TAG) / "mini_pnb106_a"
if sd.exists():
    raise SystemExit(f"{sd} exists; use a new tag")
sd.mkdir(parents=True)
for f in ("review_neuron.mat", "Cn.mat", "mini_pnb106_a.mat"):
    shutil.copy2(SRC / f, sd / f)

print("stop, then start over")
run = engine.launch(sd, engine_root=ROOT, pool=4, grace=120)
d = run["folder"]
rev = ScriptedReviewer(sd, {"answers": spec_a["answers"][:2], "passes": spec_a["passes"][:1]},
                       say=lambda m: None)
req_a = serve_until_pass(sd, run, rev, 1)
check(req_a is not None and req_a["view"] == "video" and req_a["n"] == 31, "first engine: at the video pass with 31 neurons")
engine.stop(sd)
rc = wait_exit(run)
check(rc == engine.EXIT_ABORTED and (sd / "review_checkpoint.mat").is_file(), f"stopped with a checkpoint (exit {rc})")

run2 = engine.launch(sd, engine_root=ROOT, pool=4, grace=120)
rev2 = ScriptedReviewer(sd, {"answers": [["Resume Review", "Start over"]], "passes": []}, say=lambda m: None)
check(rev2.token != rev.token, "the second engine has a new token")
check(protocol.pending_request(d) is not None and protocol.pending_request(d, token=rev2.token) is None,
      "the stopped engine's open pass is still on disk, and is not pending for the new engine")
req_b = serve_until_pass(sd, run2, rev2, 0)
check(rev2.n_ask == 1, "the 'Resume / Start over' question was asked and answered 'Start over'")
check(req_b is not None and req_b["view"] == "footprint" and req_b["n"] == 35 and req_b["seq"] > req_a["seq"],
      f"the review begins again at the first pass with all 35 neurons (request {req_b and req_b['seq']})")
check(not (sd / "review_checkpoint.mat").exists()
      and len(list(d.glob("review_checkpoint_discarded_*.mat"))) == 1,
      "the discarded checkpoint was moved under .review_ui, not deleted")
st = protocol.load_state(d, req_b["seq"]) if req_b else None
check(st is not None and sorted(st["ids"].tolist()) == list(range(1, 36)) and float(st["sim"].min()) > 0.999999,
      "all 35 neurons carry their original numbers")
if req_b:
    protocol.reply_abort(d, req_b["seq"])
rc2 = wait_exit(run2)
check(rc2 == engine.EXIT_ABORTED, f"an abort reply to the open pass stops MATLAB (exit {rc2})")
eng = protocol.read_engine(d)
check(eng is not None and not engine.pid_is_matlab(eng["pid"]) and not (sd / "labels.mat").exists(),
      "MATLAB is gone and no labels were written")

print(f"\nRESULT: {'ALL PASS' if not fails else str(len(fails)) + ' FAILURE(S)'}")
sys.exit(1 if fails else 0)
