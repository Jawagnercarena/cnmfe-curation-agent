"""
The window's own log file (agent/review_ui/winlog.py and its wiring in
review_gui.py).  Temp folders only: the default location is exercised with
CNMFE_DATA_PARENT pointing at a temp folder, never at the real data root.

Run:  <PYTHON_EXE> agent/test_review_ui_winlog.py
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as Ev

AGENT = Path(__file__).resolve().parent
sys.path.insert(0, str(AGENT))

from review_ui import synth, winlog  # noqa: E402

fails = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        fails.append(msg)


def snapshot(folder):
    return {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in Path(folder).iterdir()}


with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    print("the log file")
    log = winlog.open_log(td / "logs" / "deeper", "view_test", say=lambda m: None)
    check(log is not None and log.path.parent == td / "logs" / "deeper"
          and log.path.name.startswith("view_test_") and log.path.suffix == ".log",
          "open_log creates the folder and a time-stamped file")
    log.line("first line")
    log.line("two\nlines")
    log.block("ERROR somewhere", "Traceback\n  File x\nValueError: boom")
    text = log.path.read_text(encoding="ascii")
    check("first line" in text and text.count("\n") >= 8 and "    ValueError: boom" in text,
          "every line is on disk at once (no close needed), a block is indented")
    check(all(len(ln) > 21 and ln[4] == "-" and ln[13] == ":" for ln in text.splitlines()),
          "every line carries a time stamp")
    log.line("non-ASCII: " + chr(0xB5) + "m " + chr(0x2192) + " ok")
    check("non-ASCII: ?m ? ok" in log.path.read_text(encoding="ascii"),
          "a character outside ASCII is replaced, it never raises")
    log.close()
    log.line("after close")                 # must not raise
    check("after close" not in log.path.read_text(encoding="ascii")
          and "window log closed" in log.path.read_text(encoding="ascii"),
          "a line after close is dropped quietly")

    print("where the log goes")
    sd_fake = td / "D" / "vCA1" / "task" / "sess"
    dp = td / "D"
    dp.mkdir()
    d, why = winlog.log_directory("view", sd_fake, dp)
    check(d == dp / ".review_logs", "view: DATA_PARENT/.review_logs (a dot folder)")
    d, why = winlog.log_directory("view", sd_fake, td / "missing")
    check(d is None and "does not exist" in why, "view without a data root: no log, with the reason")
    d, why = winlog.log_directory("review", sd_fake, dp, ui_folder=sd_fake / ".review_ui")
    check(d == sd_fake / ".review_ui", "review: the session's .review_ui folder")
    d, why = winlog.log_directory("review", sd_fake, dp, ui_folder=td / "tmp", fake=True)
    check(d is None and "stand-in" in why, "review --fake: no log")
    d, why = winlog.log_directory("review", sd_fake, dp, ui_folder=td / "tmp", fake=True,
                                  log_dir=td / "mine")
    check(d == td / "mine", "--log-dir wins in every mode")
    d, why = winlog.log_directory("view", sd_fake, dp, selfcheck=td / "sc")
    check(d == td / "sc", "--selfcheck: its own folder")
    said = []
    none = winlog.open_log("\\\\some-server\\share\\logs", "view_x", say=said.append)
    check(none is None and said and "network path" in said[0],
          "a network path is refused: nothing is written there")
    check(winlog.is_network_path("//server/share/x") and not winlog.is_network_path(td),
          "network paths are recognised in both spellings; a local folder is not one")
    blocker = td / "a_file"
    blocker.write_text("x")
    said = []
    none = winlog.open_log(blocker / "sub", "view_x", say=said.append)
    check(none is None and said and "running without one" in said[0],
          "a folder that cannot be made does not stop anything: no log, and it says so")

    print("the window writes to it")
    sd, truth = synth.make_session(td / "data" / "vCA1" / "syn", d1=64, d2=80, T=400)
    before = snapshot(sd)
    from review_ui.app import ViewerApp
    from review_ui.model import ReviewModel
    from review_ui.movie import Movie, compute_movie_stats
    from review_ui.session_files import load_session

    log = winlog.open_log(td / "wl", "view_syn", say=lambda m: None)
    sess = load_session(sd)
    movie = Movie(sd)
    ms = compute_movie_stats(movie, n_pairs=60)
    model = ReviewModel(sess)
    model.attach_movie_stats(ms)
    app = ViewerApp(sess, movie, ms, model, field_scan=False, hidden=True, winlog=log)
    app.root.update()
    app._on_key(Ev(keysym="d", char="d"))
    app.say("a line said by the window")
    try:
        raise RuntimeError("a callback went wrong")
    except RuntimeError:
        app._tk_error(*sys.exc_info())
    text = log.path.read_text(encoding="ascii")
    check("window log: " in text and "a line said by the window" in text and ": delete" in text,
          "the log has the window's text output, the mark that was made included")
    check("ERROR in the window" in text and "RuntimeError: a callback went wrong" in text
          and "Traceback" in text and "WINDOW ERROR: RuntimeError" in app.last_msg,
          "an error in a window callback is written with its traceback and said in the window")
    app.quit()
    log.close()
    check(snapshot(sd) == before, "nothing in the session folder was created or modified")

    print("through the launcher")
    env = dict(os.environ, CNMFE_DATA_PARENT=str(td / "data"))
    gui = str(AGENT / "review_gui.py")
    out = td / "selfcheck"
    p = subprocess.run([sys.executable, gui, "view", str(sd), "--no-field-scan", "--selfcheck",
                        str(out)], capture_output=True, text=True, timeout=300, env=env)
    logs = sorted(out.glob("view_*.log")) if out.is_dir() else []
    text = logs[0].read_text(encoding="ascii") if logs else ""
    check(p.returncode == 0 and len(logs) == 1 and "ready in" in text and "orientation check" in text
          and "window log closed" in text,
          f"view --selfcheck: one log in the selfcheck folder, with the start-up lines (exit {p.returncode})"
          + ("" if p.returncode == 0 else "\n" + p.stdout[-1500:] + p.stderr[-1500:]))
    check(not (td / "data" / ".review_logs").exists(), "and none in the data root")
    p = subprocess.run([sys.executable, gui, "view", str(sd), "--selfcheck", str(sd / "x")],
                       capture_output=True, text=True, timeout=120, env=env)
    check(p.returncode != 0 and "must not be inside the session folder" in (p.stdout + p.stderr)
          and snapshot(sd) == before, "a log or selfcheck folder inside the session folder is refused")

    spec = {"answers": [["Intermediate Update", "Skip"], ["Pre-Video Merge", "Skip"],
                        ["Video Review", "No, continue"], ["Manual Merge", "Skip"],
                        ["Final Check", "Save now"]],
            "passes": [{"del": [1], "motion": []}, {"del": [], "motion": []}]}
    (td / "spec.json").write_text(json.dumps(spec))
    base = [sys.executable, gui, "review", str(sd), "--fake", "--no-field-scan", "--autopilot",
            str(td / "spec.json")]
    p = subprocess.run(base, capture_output=True, text=True, timeout=300, env=env)
    check(p.returncode == 0 and "no window log" in p.stdout
          and not (td / "data" / ".review_logs").exists() and snapshot(sd) == before,
          f"review --fake: runs, says there is no log, writes none anywhere (exit {p.returncode})")
    p = subprocess.run(base + ["--log-dir", str(td / "rl")], capture_output=True, text=True,
                       timeout=300, env=env)
    logs = sorted((td / "rl").glob("review_*.log")) if (td / "rl").is_dir() else []
    text = logs[0].read_text(encoding="ascii") if logs else ""
    check(p.returncode == 0 and len(logs) == 1 and "what was answered" in text
          and "0001 pass footprint" in text and "pass ended: 1 delete(s)" in text
          and "window log closed" in text,
          "review --log-dir: the log has what the window said and what was answered")

    print("the default folder for the viewer, in a temp data root")
    # the viewer's default is DATA_PARENT/.review_logs; local_config reads the
    # data root from the environment, so this runs the real code path on a temp root
    code = ("import sys; sys.path.insert(0, r'%s'); import review_gui as g; "
            "from types import SimpleNamespace as N; from pathlib import Path; "
            "log = g.start_window_log('view', Path(r'%s'), N(log_dir=None, selfcheck=None)); "
            "print('LOG', log.path if log else None); log and log.close()" % (AGENT, sd))
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                       env=env)
    made = sorted((td / "data" / ".review_logs").glob("*.log")) \
        if (td / "data" / ".review_logs").is_dir() else []
    check(p.returncode == 0 and len(made) == 1 and made[0].name.startswith(f"view_{sd.name}_"),
          f"the viewer's log lands in <data root>/.review_logs as view_<session>_<time>.log"
          + ("" if p.returncode == 0 else "\n" + p.stdout[-800:] + p.stderr[-800:]))
    check(snapshot(sd) == before, "and the session folder is still untouched")

print(f"\nRESULT: {'ALL PASS' if not fails else str(len(fails)) + ' FAILURE(S)'}")
sys.exit(1 if fails else 0)
