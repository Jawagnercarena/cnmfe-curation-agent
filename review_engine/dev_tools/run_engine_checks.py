"""Scratch driver: stop / resume / start over / window gone / wrong token, with the
real MATLAB engine on COPIES of the mini session.  No window.
Usage: run_engine_checks.py <agent_dir> <phase2_dir>"""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

agent, P2 = sys.argv[1], Path(sys.argv[2])
TAG = sys.argv[3] if len(sys.argv) > 3 else ""
ONLY = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else set()
sys.path.insert(0, agent)
from local_config import MATLAB_EXE  # noqa: E402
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


def fresh(name):
    sd = P2 / "runs" / name / "mini_pnb106_a"
    if sd.exists():
        raise SystemExit(f"{sd} exists; use a new run name")
    sd.mkdir(parents=True)
    for f in ("review_neuron.mat", "Cn.mat", "mini_pnb106_a.mat"):
        shutil.copy2(SRC / f, sd / f)
    return sd


def wait_exit(run, timeout=300):
    try:
        return run["proc"].wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        engine.kill_launched(run["proc"])
        return None


def to_video_pass_then_stop(sd):
    """Pass 1 and the two questions after it, then stop at the video pass."""
    run = engine.launch(sd, engine_root=ROOT, pool=4, grace=120)
    rev = ScriptedReviewer(sd, {"answers": spec_a["answers"][:2], "passes": spec_a["passes"][:1]},
                           say=lambda m: None)
    d = run["folder"]
    t0 = time.time()
    pending = None
    while time.time() - t0 < 600 and run["proc"].poll() is None:
        protocol.touch_window_alive(d)
        req = protocol.pending_request(d, token=rev.token)
        if req is not None and req["kind"] == "pass" and rev.n_pass == 1:
            pending = req
            break
        rev.step()
        time.sleep(0.2)
    ids = protocol.load_state(d, pending["seq"])["ids"] if pending else None
    msg = engine.stop(sd)
    rc = wait_exit(run)
    return run, pending, ids, rc, msg


print("stop, then resume")
sd = fresh("resume" + TAG)
run, pending, ids_a, rc, msg = to_video_pass_then_stop(sd)
d = run["folder"]
check(pending is not None and pending["view"] == "video", "the engine reached the video pass")
check(rc == engine.EXIT_ABORTED, f"stop: MATLAB exits with the 'stopped by the window' code ({rc})")
check((sd / "review_checkpoint.mat").is_file() and (d / "ids_stage_3.mat").is_file()
      and not (d / "abort.flag").exists() and len(list(d.glob("abort_*.seen"))) == 1,
      "the checkpoint and the neuron numbers of stage 3 are on disk; the stop flag was consumed")
check(not (sd / "labels.mat").exists(), "no labels.mat was written by the stopped run")
eng = protocol.read_engine(d)
check(eng is not None and not engine.pid_is_matlab(eng["pid"]), "the MATLAB process is gone")
run2 = engine.launch(sd, engine_root=ROOT, pool=4, grace=120)
rev2 = ScriptedReviewer(sd, {"answers": [["Resume Review", "Resume"]] + spec_a["answers"][2:],
                             "passes": spec_a["passes"][1:]}, say=lambda m: None)
ok = rev2.run(alive=lambda: run2["proc"].poll() is None, timeout=900)
rc2 = wait_exit(run2)
check(ok and rc2 == 0, f"the resumed review runs to the end (exit {rc2})")
first_pass = next(s for s, k, _ in rev2.handled if k == "pass")
st_b = protocol.load_state(d, first_pass)
check(first_pass > pending["seq"], "request numbers carry on after the stopped engine's")
check(ids_a is not None and st_b["ids"].tolist() == ids_a.tolist(),
      f"the resumed video pass shows the same {len(st_b['ids'])} neurons with the same numbers, in the same order")
log2 = run2["log"].read_text(errors="replace")
check("resumed with the neuron numbers stored at stage 3" in log2, "the engine says it took the stored numbers")
check((sd / "labels.mat").is_file() and not (sd / "review_checkpoint.mat").exists(),
      "labels.mat is written and the checkpoint cleared at the end")
last_pass = [s for s, k, _ in rev2.handled if k == "pass"][-1]
st_last = protocol.load_state(d, last_pass)
n_tr = int((st_last["ids"] <= 35).sum())
print(f"  note  final pass: {st_last['K']} neurons, {n_tr} carry a candidate number, "
      f"{st_last['K'] - n_tr} do not; lowest similarity to the ancestor {st_last['sim'].min():.2f}")

print("stop, then start over")
sd = fresh("startover" + TAG)
run, pending, ids_a, rc, msg = to_video_pass_then_stop(sd)
d = run["folder"]
check(rc == engine.EXIT_ABORTED and (sd / "review_checkpoint.mat").is_file(), "stopped at the video pass with a checkpoint")
run3 = engine.launch(sd, engine_root=ROOT, pool=4, grace=120)
rev3 = ScriptedReviewer(sd, {"answers": [["Resume Review", "Start over"]], "passes": []}, say=lambda m: None)
t0 = time.time()
req = None
while time.time() - t0 < 600 and run3["proc"].poll() is None:
    protocol.touch_window_alive(d)
    req = protocol.pending_request(d, token=rev3.token)   # never a request of the stopped engine
    if req is not None and req["kind"] == "pass":
        break
    rev3.step()
    time.sleep(0.2)
check(req is not None and req["kind"] == "pass" and req["view"] == "footprint" and req["n"] == 35,
      "start over: the review begins again at the first pass with all 35 neurons")
check(not (sd / "review_checkpoint.mat").exists()
      and len(list(d.glob("review_checkpoint_discarded_*.mat"))) == 1,
      "the discarded checkpoint was moved under .review_ui, not deleted")
protocol.reply_abort(d, req["seq"])
rc3 = wait_exit(run3)
check(rc3 == engine.EXIT_ABORTED, f"an abort reply to an open pass stops MATLAB ({rc3})")

print("no window")
sd = fresh("nowindow" + TAG)
run4 = engine.launch(sd, engine_root=ROOT, pool=None, grace=6)
t0 = time.time()
rc4 = wait_exit(run4, timeout=300)
log4 = run4["log"].read_text(errors="replace")
check(rc4 == 1 and "No review window" in log4,
      f"without a window heartbeat MATLAB gives up by itself (exit {rc4}, after {time.time() - t0:.0f} s)")
check(not (sd / "labels.mat").exists(), "and writes no labels")

print("wrong token")
d = run4["folder"]
log5 = d / "engine_wrongtoken.log"
stmt = engine.batch_statement(sd, ROOT, "not-the-token")
p5 = subprocess.run([MATLAB_EXE, "-logfile", str(log5), "-batch", stmt], stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
txt5 = log5.read_text(errors="replace")
check(p5.returncode == 1 and "REVIEW_UI_TOKEN does not match" in txt5,
      f"an engine started with the wrong token refuses to run (exit {p5.returncode})")
check(len(protocol.list_requests(d)) == 1 and not (sd / "labels.mat").exists(),
      "it wrote no request and no output")

print(f"\nRESULT: {'ALL PASS' if not fails else str(len(fails)) + ' FAILURE(S)'}")
sys.exit(1 if fails else 0)
