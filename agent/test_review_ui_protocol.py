"""
Protocol tests for the review window (agent/review_ui/protocol.py, engine.py,
scripted.py) against the Python stand-in for the MATLAB engine
(fake_engine.py).  Temp folders only; no MATLAB, no window, no server.

Run:  <PYTHON_EXE> agent/test_review_ui_protocol.py
"""
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

AGENT = Path(__file__).resolve().parent
sys.path.insert(0, str(AGENT))

from review_ui import engine, orient, protocol, synth  # noqa: E402
from review_ui.fake_engine import FakeEngine  # noqa: E402
from review_ui.scripted import ScriptedReviewer, ScriptError  # noqa: E402

fails = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        fails.append(msg)


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True
    except Exception:
        return False
    return False


CELLS = [{"r": 12, "c": 16, "onsets": [60, 180, 300], "amp": 5.0},
         {"r": 14, "c": 22, "onsets": [100, 250], "amp": 4.0},
         {"r": 34, "c": 52, "onsets": [40, 330], "amp": 6.0},
         {"r": 30, "c": 12, "onsets": [200], "amp": 2.0},
         {"r": 40, "c": 30, "onsets": [90, 400], "amp": 7.0},
         {"r": 8, "c": 60, "onsets": [150], "amp": 3.0}]


def new_session(td, name, auto=(1,)):
    """A synthetic pending session; returns (session_dir, review-set arrays)."""
    sd, truth = synth.make_session(td, name=name, d1=48, d2=72, T=500, cells=CELLS,
                                   auto_rejected=auto, write_tif=False)
    rows = [i for i in range(len(CELLS)) if i not in auto]
    return sd, truth, rows


def start_fake(sd, truth, rows):
    d = protocol.ui_dir(sd)
    d.mkdir(exist_ok=True)
    protocol.write_lock(d, protocol.new_token(), session=str(sd))
    protocol.touch_window_alive(d)
    S = np.maximum(np.diff(truth["c"][rows], axis=1, prepend=0.0), 0.0)
    eng = FakeEngine(sd, truth["footprints"][rows], truth["c"][rows], truth["C_raw"][rows], S)
    eng.start()
    return d, eng


with tempfile.TemporaryDirectory() as td:
    print("files")
    sd, truth, rows = new_session(td, "AVG5x-TSeries-010126-syn1-100um-3z-000")
    d = protocol.ui_dir(sd)
    d.mkdir()
    protocol.atomic_write_text(d / "x.json", json.dumps({"a": 1}))
    check(protocol.read_json(d / "x.json") == {"a": 1} and not (d / "x.json.tmp").exists(),
          "atomic write leaves the file and no .tmp")
    check(protocol.read_json(d / "missing.json") is None, "a missing file reads as None")
    (d / "half.json").write_text('{"seq": 1, "ki')
    check(protocol.read_json(d / "half.json") is None, "a half-written file reads as None, no exception")
    check(protocol.pending_request(d) is None and protocol.list_requests(d) == [],
          "an empty folder has no pending request")
    tok = protocol.new_token()
    protocol.write_lock(d, tok, session=str(sd))
    check(protocol.read_lock(d)["token"] == tok and len(tok) == 16, "lock carries the token")
    check(protocol.engine_alive_age(d) == float("inf"), "no engine heartbeat yet: age is infinite")
    protocol.touch_window_alive(d)
    check(protocol.file_age(d / "window_alive.txt") < 5, "window heartbeat is fresh after a touch")

    print("requests and replies")
    protocol.atomic_write_text(protocol.req_path(d, 1), json.dumps(
        {"seq": 1, "kind": "ask", "key": "k", "title": "T", "text": "Q?",
         "buttons": ["Yes", "Skip"], "default": "Skip"}))
    req = protocol.pending_request(d)
    check(req is not None and req["seq"] == 1 and req["buttons"] == ["Yes", "Skip"], "a question is read back")
    check(raises(ValueError, protocol.reply_ask, d, req, "Maybe"), "an answer that is not a button is refused")
    protocol.reply_ask(d, req, "Yes")
    check(protocol.pending_request(d) is None, "answered: no longer pending")
    check(raises(FileExistsError, protocol.reply_ask, d, req, "Skip"), "the same request cannot be answered twice")
    import scipy.io as sio
    rep = sio.loadmat(str(protocol.rep_path(d, 1)))
    check(str(rep["choice"][0]) == "Yes" and float(rep["seq"]) == 1 and float(rep["abort"]) == 0,
          "the reply file holds choice, seq and abort = 0")
    protocol.atomic_write_text(protocol.req_path(d, 2), json.dumps(
        {"seq": 2, "kind": "ask", "key": "k", "title": "T", "text": "Q?", "buttons": "OK",
         "default": "OK"}))
    check(protocol.pending_request(d)["buttons"] == ["OK"], "a single button written as a string becomes a list")
    protocol.reply_abort(d, 2)
    check(float(sio.loadmat(str(protocol.rep_path(d, 2)))["abort"]) == 1, "an abort reply carries abort = 1")
    protocol.atomic_write_text(protocol.req_path(d, 3), json.dumps({"seq": 4, "kind": "ask"}))
    check(raises(ValueError, protocol.pending_request, d), "a request whose seq does not match its file name is refused")

    protocol.atomic_write_text(protocol.req_path(d, 3), json.dumps(
        {"seq": 3, "kind": "pass", "view": "video", "n": 4, "token": "an-earlier-engine"}))
    check(protocol.pending_request(d) is not None and protocol.pending_request(d, token=tok) is None
          and protocol.pending_request(d, token="an-earlier-engine")["seq"] == 3,
          "a request left by an earlier engine (another token) is not pending for the current one")
    check(protocol.current_token(d) == tok and engine.status(sd)["pending"] is None,
          "status does not report the stale request either")

    print("journal")
    j = protocol.Journal(d, 7)
    j.append(3, "delete")
    j.append(5, "motion")
    j.append(3, "keep")
    with open(j.path, "a", encoding="ascii") as fh:
        fh.write('{"t": 1, "seq": 7, "id": 9, "act')          # the crash
    check(j.replay() == {3: "keep", 5: "motion"}, "replay gives the last action per id and ignores a truncated last line")
    check(protocol.Journal(d, 8).replay() == {}, "another request's journal is empty")

    print("engine helpers")
    stmt = engine.batch_statement(r"C:\data\it's here\sess", r"C:\code\repo", "abc123", pool=4)
    check("%" not in stmt and "\n" not in stmt, "the -batch statement has no percent sign and is one line")
    check("REVIEW_UI = true;" in stmt and "REVIEW_UI_TOKEN = 'abc123';" in stmt
          and "session_dir = 'C:/data/it''s here/sess';" in stmt
          and "run('C:/code/repo/CNMFe_final_save.m');" in stmt and "parpool('Processes', 4);" in stmt,
          "it sets the flag, the token, the session (quote doubled, forward slashes) and runs the script")
    check(f"exit({engine.EXIT_ABORTED});" in stmt and stmt.rstrip().endswith("exit(0);"),
          "abort and success have their own exit codes")
    root_no = Path(td) / "root_no"
    root_no.mkdir()
    (root_no / engine.SCRIPT).write_text("answer = questdlg('x');\n")
    root_yes = Path(td) / "root_yes"
    (root_yes / "review_engine").mkdir(parents=True)
    (root_yes / engine.SCRIPT).write_text("answer = review_ask(ui, 'k', 'x');\n")
    (root_yes / "review_engine" / "AcornReviewUI.m").write_text("classdef AcornReviewUI\nend\n")
    check(not engine.script_has_hooks(root_no) and engine.script_has_hooks(root_yes),
          "a script without the window hooks is told apart from one with them")
    check(raises(engine.EngineError, engine.launch, sd, engine_root=root_no),
          "launch refuses a script without the hooks (nothing is started)")
    check(raises(engine.EngineError, engine.launch, sd, engine_root=root_yes),
          "launch refuses a session without review_neuron.mat (nothing is started)")
    st = engine.status(sd)
    check(st["alive"] is False and st["engine"] is None, "status: no engine for this session")
    check(not engine.pid_is_matlab(-1) and not engine.pid_is_matlab("x"), "a nonsense pid is not MATLAB")
    tail_file = Path(td) / "t.log"
    tail_file.write_bytes(b"one\r\ntwo\r\nthr")
    lt = engine.LogTail(tail_file)
    first = lt.read()
    with open(tail_file, "ab") as fh:
        fh.write(b"ee\r\nfour\r\n")
    check(first == ["one", "two"] and lt.read() == ["three", "four"] and lt.read() == [],
          "log tail returns complete lines once, across a line split between two reads")

with tempfile.TemporaryDirectory() as td:
    print("a whole review against the stand-in engine")
    sd, truth, rows = new_session(td, "AVG5x-TSeries-010126-syn2-100um-3z-000")
    d, eng = start_fake(sd, truth, rows)
    spec = {"answers": [["Intermediate Update", "Yes"], ["Pre-Video Merge", "Yes"],
                        ["Video Review", "Yes, go again"], ["Video Review", "No, continue"],
                        ["Manual Merge", "Skip"], ["Final Check", "Delete neurons"],
                        ["Video Check", "Yes"], ["Video Review", "No, continue"],
                        ["Final Check", "Merge neurons"], ["Video Check", "Skip"],
                        ["Final Check", "Save now"]],
            "passes": [{"del": [2], "motion": []}, {"del": [], "motion": [1]},
                       {"del": [], "motion": []}, {"del": [3], "motion": []},
                       {"del": [], "motion": []}]}
    lines = []
    rev = ScriptedReviewer(sd, spec, say=lines.append)
    ok = rev.run(alive=eng.is_alive, timeout=60, poll=0.01)
    eng.join(timeout=10)
    res = eng.result
    check(ok and res is not None and res["status"] == "done", f"the review runs to 'done' ({res and res['status']})")
    check(rev.n_ask == len(spec["answers"]) and rev.n_pass == len(spec["passes"]),
          f"every scripted question ({rev.n_ask}) and pass ({rev.n_pass}) was used, none left over")
    kinds = [k for _, k, _ in rev.handled]
    check(kinds.count("merge") == 2 and kinds[-1] == "done" and kinds[0] == "pass",
          "sequence: starts with a pass, two merge steps answered with no groups, ends with done")
    seqs = protocol.list_requests(d)
    check(seqs == list(range(1, len(seqs) + 1)), f"request numbers count up without a gap (1..{len(seqs)})")
    check(all(protocol.rep_path(d, s).is_file() for s in seqs[:-1]) and not protocol.rep_path(d, seqs[-1]).exists(),
          "every request has exactly one reply; 'done' has none")
    check(not list(d.glob("*.tmp")), "no .tmp file is left behind")
    # the expected outcome, worked out independently of the engine
    means = truth["c"][rows].mean(axis=1)
    alive_ids = list(np.argsort(-means, kind="stable") + 1)       # ids in mean order
    motion_expected = []
    for p in spec["passes"]:
        gone = [alive_ids[i - 1] for i in p["del"]] + [alive_ids[i - 1] for i in p["motion"]]
        motion_expected += [alive_ids[i - 1] for i in p["motion"]]
        alive_ids = [i for i in alive_ids if i not in gone]
    check(sorted(res["kept_ids"]) == sorted(int(i) for i in alive_ids),
          f"kept ids {sorted(res['kept_ids'])} are the ones the scripted decisions leave")
    check(res["motion_ids"] == sorted(int(i) for i in motion_expected),
          f"motion ids {res['motion_ids']} are the scripted motion deletes")
    check(int(res["labels"].sum()) == len(alive_ids) and len(res["labels"]) == len(rows),
          f"labels cover the {len(rows)} review candidates, {int(res['labels'].sum())} kept")
    # the final look: the set 'Save now' would save goes with every Final Check question
    reqs = {s: protocol.read_request(d, s) for s in seqs}
    finals = [s for s in seqs if reqs[s].get("key") == "final_check"]
    other_asks = [s for s in seqs if reqs[s]["kind"] == "ask" and s not in finals]
    check(len(finals) == 3
          and all(reqs[s].get("look") is True and protocol.state_path(d, s).is_file()
                  and reqs[s].get("n") == protocol.load_state(d, s)["K"] for s in finals)
          and not any(reqs[s].get("look") or protocol.state_path(d, s).exists() for s in other_asks),
          "each of the three Final Check questions carries the neuron set for the final look; "
          "no other question does")
    check([int(i) for i in protocol.load_state(d, finals[-1])["ids"]] == res["kept_ids"],
          "the set that came with the last Final Check is the set the engine ends with, in its order")

    print("state as the window sees it")
    first_pass = next(s for s, k, _ in rev.handled if k == "pass")
    state = protocol.load_state(d, first_pass)
    number_of_id, n_cand, note = protocol.candidate_numbers(sd, len(rows))
    check(number_of_id.tolist() == [r + 1 for r in rows] and n_cand == len(CELLS) and note == "",
          f"ids map to the all-candidate numbers {number_of_id.tolist()} (candidate 2 was auto-rejected)")
    sess = protocol.state_to_session(state, sd, number_of_id, n_cand)
    order = state["ids"] - 1
    check(sess.footprints.shape == (len(rows), 48, 72)
          and np.allclose(sess.footprints, truth["footprints"][rows][order], atol=1e-6),
          "footprints come back as images in the package orientation (non-square frame), in the engine's order")
    check(np.allclose(sess.C_raw, truth["C_raw"][rows][order], atol=1e-5) and sess.T == 500,
          "traces follow the same order")
    check(sess.cand_no.tolist() == [rows[i] + 1 for i in order] and not sess.is_new.any()
          and sess.layout == "engine", "each neuron shows its all-candidate number; none is new")
    st2 = dict(state)
    st2["ids"] = state["ids"].copy()
    st2["ids"][0] = len(rows) + 2                       # a neuron the engine could not trace back
    sess2 = protocol.state_to_session(st2, sd, number_of_id, n_cand)
    check(bool(sess2.is_new[0]) and int(sess2.cand_no[0]) == n_cand + 2 and len(sess2.notes) == 1,
          f"an untraceable neuron gets a number above the candidates ({int(sess2.cand_no[0])}) and a note")
    check(raises(ValueError, protocol.reply_pass, d, {"seq": 99}, state, [999], []),
          "a delete for an id that is not in the pass is refused")
    check(raises(ValueError, protocol.reply_pass, d, {"seq": 99}, state, [int(state["ids"][0])],
                 [int(state["ids"][1])]), "a motion delete that is not a delete is refused")
    n1, n2, note2 = protocol.candidate_numbers(sd, len(rows) + 3)
    check(n1.tolist() == list(range(1, len(rows) + 4)) and "numbering" in note2,
          "a review set that does not match candidate_features.npz falls back to 1..N and says so")

with tempfile.TemporaryDirectory() as td:
    print("stopping and going off script")
    sd, truth, rows = new_session(td, "AVG5x-TSeries-010126-syn3-100um-3z-000")
    d, eng = start_fake(sd, truth, rows)
    t0 = time.time()
    while protocol.pending_request(d) is None and time.time() - t0 < 10:
        time.sleep(0.01)
    req = protocol.pending_request(d)
    protocol.reply_abort(d, req["seq"])
    eng.join(timeout=10)
    check(eng.result is not None and eng.result["status"] == "aborted"
          and int(eng.result["labels"].sum()) == 0, "an abort reply stops the engine; it reports no labels")

    sd, truth, rows = new_session(td, "AVG5x-TSeries-010126-syn4-100um-3z-000")
    d, eng = start_fake(sd, truth, rows)
    t0 = time.time()
    while protocol.pending_request(d) is None and time.time() - t0 < 10:
        time.sleep(0.01)
    msg = engine.stop(sd)
    eng.join(timeout=10)
    check("abort.flag" in msg and eng.result is not None and eng.result["status"] == "aborted",
          "engine.stop (the abort flag) stops an engine that is waiting")

    sd, truth, rows = new_session(td, "AVG5x-TSeries-010126-syn5-100um-3z-000")
    d, eng = start_fake(sd, truth, rows)
    rev = ScriptedReviewer(sd, {"answers": [["Pre-Video Merge", "Skip"]],
                                "passes": [{"del": [], "motion": []}]}, say=lambda m: None)
    try:
        rev.run(alive=eng.is_alive, timeout=20, poll=0.01)
        off = False
    except ScriptError as exc:
        off = "Intermediate Update" in str(exc)
    check(off, "a question the script does not expect next is an error, not a silent wrong answer")
    engine.stop(sd)
    eng.join(timeout=10)

with tempfile.TemporaryDirectory() as td:
    print("split, trim and merge through the protocol")
    sd, truth, rows = new_session(td, "AVG5x-TSeries-010126-syn6-100um-3z-000")
    d1, d2 = truth["footprints"].shape[1:]
    fps = truth["footprints"][rows]
    # the stand-in sorts by mean of C before the first pass: ids in pass order
    order = (np.argsort(-truth["c"][rows].mean(axis=1), kind="stable") + 1).tolist()
    id_split, id_trim, id_del = order[0], order[1], order[2]
    cs, ct = CELLS[rows[id_split - 1]], CELLS[rows[id_trim - 1]]
    box_s = [0, d1, 0, cs["c"]]                              # everything left of the centre column
    box_t = [ct["r"] - 2, ct["r"] + 3, ct["c"] - 3, ct["c"] + 4]
    spec = {"answers": [["Intermediate Update", "Skip"], ["Pre-Video Merge", "Yes"],
                        ["Video Review", "No, continue"], ["Manual Merge", "Skip"],
                        ["Final Check", "Save now"]],
            "passes": [{"del": [3], "motion": [], "split": [[1, box_s]], "trim": [[2, box_t]]},
                       {"del": [], "motion": []}],
            "merges": [[[1, 5]]]}                            # the split cell takes its part back
    d, eng = start_fake(sd, truth, rows)
    rev = ScriptedReviewer(sd, spec, say=lambda m: None)
    ok = rev.run(alive=eng.is_alive, timeout=30, poll=0.01)
    eng.join(timeout=10)
    res = eng.result or {}
    check(ok and res.get("status") == "done", f"the scripted review with a split, a trim and a merge "
          f"runs to the end ({res.get('status')}; {res.get('log', [])[-1:]})")
    kinds = [k for _, k, _ in rev.handled]
    check(kinds == ["pass", "ask", "ask", "merge", "pass", "ask", "ask", "ask", "done"],
          f"request kinds in order: {kinds}")
    new_id = len(rows) + 1
    check(res.get("splits") == [(id_split, new_id)] and res.get("trims") == [id_trim],
          f"the engine split id {id_split} (new neuron id {new_id}) and trimmed id {id_trim}")
    check(res.get("emptied") == [] and not any("empty footprint" in ln for ln in res.get("log", [])),
          "an ordinary split and trim leave no empty footprint: the engine removes nothing on its own")
    seq_merge = next(s for s, k, _ in rev.handled if k == "merge")
    st = protocol.load_state(d, seq_merge)
    imgs = orient.fcols_to_images(st["A"].toarray(), d1, d2)
    by_id = {int(i): imgs[n] for n, i in enumerate(st["ids"])}
    check(st["ids"].tolist() == [i for i in order if i != id_del] + [new_id],
          f"after the pass: the deleted id is gone and the new neuron is last ({st['ids'].tolist()})")
    left = np.zeros((d1, d2), bool)
    left[:, :cs["c"]] = True
    orig = fps[id_split - 1]
    check(np.array_equal(by_id[new_id], np.where(left, orig, 0))
          and np.array_equal(by_id[id_split], np.where(left, 0, orig)),
          "split: the new neuron is the footprint inside the outline, the cell keeps the rest, "
          "and nothing is lost or changed")
    tm = np.zeros((d1, d2), bool)
    tm[box_t[0]:box_t[1], box_t[2]:box_t[3]] = True
    check(np.array_equal(by_id[id_trim], np.where(tm, fps[id_trim - 1], 0))
          and by_id[id_trim].any(), "trim: the footprint is kept inside the outline only")
    pos_new = int(np.flatnonzero(st["ids"] == new_id)[0])
    check(np.array_equal(st["C_raw"][pos_new], st["C_raw"][0]),
          "the new neuron carries a copy of the split cell's trace")
    seq_video = [s for s, k, _ in rev.handled if k == "pass"][1]
    st2 = protocol.load_state(d, seq_video)
    img2 = orient.fcols_to_images(st2["A"].toarray(), d1, d2)[0]
    r_back = float(np.corrcoef(img2.ravel(), orig.ravel())[0, 1])
    check(new_id not in st2["ids"].tolist() and res.get("merges") == [[id_split, new_id]]
          and r_back > 0.999,
          f"merge: the part is merged back into id {id_split}; the merged footprint has the "
          f"original shape (r {r_back:.4f}) and the merged-away neuron is gone")
    check(sorted(res.get("kept_ids", [])) == sorted(i for i in order if i != id_del)
          and int(res["labels"].sum()) == len(rows) - 1,
          "the review ends with every candidate kept except the deleted one")

    print("replies and journal for edits")
    state = protocol.load_state(d, 1)
    ids = [int(i) for i in state["ids"]]
    m_ok = np.zeros((d1, d2), bool)
    m_ok[5:9, 6:11] = True
    check(raises(ValueError, protocol.reply_pass, d, {"seq": 90}, state, [], [],
                 splits=[(999, m_ok)]), "a split of an id that is not in the pass is refused")
    check(raises(ValueError, protocol.reply_pass, d, {"seq": 90}, state, [], [],
                 trims={ids[0]: np.zeros((d1, d2), bool)}), "an empty outline is refused")
    check(raises(ValueError, protocol.reply_pass, d, {"seq": 90}, state, [], [],
                 splits=[(ids[0], np.ones((d2, d1), bool))]), "an outline of the wrong frame size is refused")
    check(raises(ValueError, protocol.reply_merge, d, {"seq": 90}, state, [[ids[0]]]),
          "a merge group of one neuron is refused")
    check(raises(ValueError, protocol.reply_merge, d, {"seq": 90}, state,
                 [[ids[0], ids[1]], [ids[1], ids[2]]]), "a neuron in two merge groups is refused")
    check(raises(ValueError, protocol.reply_merge, d, {"seq": 90}, state, [[ids[0], 999]]),
          "a merge group with an unknown id is refused")
    check(not protocol.rep_path(d, 90).exists(), "none of the refused replies left a file")
    m2 = np.zeros((d1, d2), bool)
    m2[20:30, 40:50] = True
    protocol.reply_pass(d, {"seq": 91}, state, [ids[2]], [], splits=[(ids[0], m_ok), (ids[0], m2)],
                        trims={ids[1]: m2})
    import scipy.io as sio
    rep = sio.loadmat(str(protocol.rep_path(d, 91)))
    sp_back, tr_back = protocol.read_reply_edits(rep, d1, d2)
    check([i for i, _ in sp_back] == [ids[0], ids[0]] and np.array_equal(sp_back[0][1], m_ok)
          and np.array_equal(sp_back[1][1], m2) and list(tr_back) == [ids[1]]
          and np.array_equal(tr_back[ids[1]], m2),
          "outlines come back from the reply file pixel for pixel, the splits in their order")
    px_col = rep["split_px"].tocsc()[:, 0].toarray().ravel() != 0
    check(np.array_equal(px_col.reshape((d1, d2), order="F"), m_ok),
          "an outline is stored as one column in MATLAB pixel order (column-major)")
    protocol.reply_merge(d, {"seq": 92}, state, [[ids[3], ids[0]], [ids[1], ids[2], ids[4]]])
    check(protocol.read_reply_groups(sio.loadmat(str(protocol.rep_path(d, 92))))
          == [[ids[3], ids[0]], [ids[1], ids[2], ids[4]]],
          "merge groups come back from the reply file with their survivor first")
    j = protocol.Journal(d, 77)
    j.append(3, "delete")
    j.append(3, "split", px=[5, 6, 7])
    j.append(4, "trim", px=[1, 2])
    j.append(4, "undo_edit")
    j.append(2, "trim", px=[9])
    j.append(2, "trim_cancel")
    j.append(1, "group", ids=[1, 5])
    j.append(2, "group", ids=[2, 3])
    j.append(2, "undo_group")
    check(j.replay() == {3: "delete"}, "the journal's marks are not disturbed by edit records")
    check(j.replay_edits() == [("split", 3, [5, 6, 7]), ("trim", 2, [9]), ("trim_cancel", 2, [])],
          "the journal gives the standing splits and trims back in order; an undone one is gone")
    check(j.replay_groups() == [[1, 5]], "and the standing merge groups")

with tempfile.TemporaryDirectory() as td:
    print("an empty footprint never reaches the stand-in engine's update")
    # The reply the review window must never send, written by the scripted
    # reviewer (protocol.reply_pass does not judge it): a cell is trimmed to
    # its core and the core is split off, the cell is not deleted.  The engine
    # (AcornReviewUI.pass; here its Python mirror) removes what is left.
    sd, truth, rows = new_session(td, "AVG5x-TSeries-010126-syn7-100um-3z-000")
    d1, d2 = truth["footprints"].shape[1:]
    fps = truth["footprints"][rows]
    order = (np.argsort(-truth["c"][rows].mean(axis=1), kind="stable") + 1).tolist()
    id_cut = order[0]
    cc = CELLS[rows[id_cut - 1]]
    box_t = [cc["r"] - 2, cc["r"] + 3, cc["c"] - 3, cc["c"] + 4]      # what the trim keeps
    box_s = [cc["r"] - 4, cc["r"] + 5, cc["c"] - 6, cc["c"] + 7]      # the split: all of that, and more
    box_far = [44, 48, 0, 3]                                          # no footprint reaches this corner
    in_s = np.zeros((d1, d2), bool)
    in_s[box_s[0]:box_s[1], box_s[2]:box_s[3]] = True
    check(float(fps[id_cut - 1][~in_s].sum()) > 0 and float(fps[:, 44:48, 0:3].sum()) == 0,
          "(set-up) the split outline does not hold the whole footprint, and the far corner holds none")
    spec = {"answers": [["Intermediate Update", "Yes"], ["Pre-Video Merge", "Skip"],
                        ["Video Review", "No, continue"], ["Manual Merge", "Skip"],
                        ["Final Check", "Save now"]],
            "passes": [{"del": [], "motion": [], "split": [[1, box_s]], "trim": [[1, box_t]]},
                       {"del": [], "motion": [], "split": [[1, box_far]]}]}
    d, eng = start_fake(sd, truth, rows)
    rev = ScriptedReviewer(sd, spec, say=lambda m: None)
    ok = rev.run(alive=eng.is_alive, timeout=30, poll=0.01)
    eng.join(timeout=10)
    res = eng.result or {}
    new_id, new_id2 = len(rows) + 1, len(rows) + 2
    import scipy.io as sio
    rep1 = sio.loadmat(str(protocol.rep_path(d, 1)))
    check(np.asarray(rep1["split_ids"]).ravel().tolist() == [id_cut]
          and np.asarray(rep1["trim_ids"]).ravel().tolist() == [id_cut]
          and np.asarray(rep1["del_ids"]).size == 0,
          f"the reply splits and trims id {id_cut} and does not delete it: the cell is kept with nothing left")
    check(ok and res.get("status") == "done",
          f"the review still runs to the end ({res.get('status')}; {res.get('log', [])[-1:]})")
    check(res.get("emptied") == [id_cut, new_id2]
          and sum("empty footprint" in ln for ln in res.get("log", [])) == 2,
          f"the engine removed the emptied cell (id {id_cut}) after pass 1 and, after pass 2, the "
          f"new neuron of a split around nothing (id {new_id2}), and says so: {res.get('emptied')}")
    seq_video = [s for s, k, _ in rev.handled if k == "pass"][1]
    st = protocol.load_state(d, seq_video)
    imgs = orient.fcols_to_images(st["A"].toarray(), d1, d2)
    check(st["K"] == len(rows) and id_cut not in st["ids"].tolist() and new_id in st["ids"].tolist()
          and bool((imgs.reshape(st["K"], -1) != 0).any(axis=1).all()),
          f"the set sent with the next pass holds no empty footprint: id {id_cut} is gone, the part "
          f"split off it (id {new_id}) is there ({st['ids'].tolist()})")
    part = imgs[st["ids"].tolist().index(new_id)]
    check(np.array_equal(part, np.where(in_s, fps[id_cut - 1], 0)),
          "the part split off is what was inside the split outline, unchanged")
    untouched = [i for i in order if i != id_cut]
    check(all(np.array_equal(imgs[st["ids"].tolist().index(i)], fps[i - 1]) for i in untouched),
          "no other footprint was touched")
    check(sorted(res.get("kept_ids", [])) == sorted(untouched + [new_id])
          and int(res["labels"][id_cut - 1]) == 0 and int(res["labels"].sum()) == len(rows) - 1,
          f"at the end: every other candidate and the split-off part are kept "
          f"({sorted(res.get('kept_ids', []))}); the emptied candidate is not")

print("deleted_before: the cells deleted earlier in THIS review, as they were shown")
with tempfile.TemporaryDirectory() as td:
    import scipy.io as sio
    import scipy.sparse as sp

    d = Path(td) / ".review_ui"
    d.mkdir()
    DD1, DD2, TT = 6, 8, 5
    rng = np.random.default_rng(3)

    def put_pass(seq, ids, dele, motion=(), view="footprint", abort=False, state=True):
        """One pass request with its state and reply files; returns its A."""
        A = sp.csc_matrix(rng.random((DD1 * DD2, len(ids))))
        zeros = np.zeros((len(ids), TT), np.float32)
        if state:
            sio.savemat(str(protocol.state_path(d, seq)), {
                "A": A, "ids": np.asarray(ids, float).reshape(-1, 1),
                "sim": np.ones((len(ids), 1)), "C": zeros, "C_raw": zeros, "S": zeros,
                "d1": float(DD1), "d2": float(DD2), "seq": float(seq)})
        protocol.atomic_write_text(protocol.req_path(d, seq), json.dumps(
            {"seq": seq, "kind": "pass", "view": view, "n": len(ids), "n_review": 4,
             "token": "t"}))
        if abort:
            protocol.reply_abort(d, seq)
        else:
            protocol.write_reply(d, seq, del_ids=np.asarray(dele, float).reshape(-1, 1),
                                 motion_ids=np.asarray(motion, float).reshape(-1, 1))
        return A

    def put_ask(seq, key, choice, buttons):
        protocol.atomic_write_text(protocol.req_path(d, seq), json.dumps(
            {"seq": seq, "kind": "ask", "key": key, "title": key, "text": "x",
             "buttons": buttons, "default": buttons[0], "token": "t"}))
        protocol.write_reply(d, seq, choice=choice)

    def col(A, j):
        return A[:, j].toarray().ravel()

    check(protocol.deleted_before(d, 99) == [], "an empty folder: nothing was deleted")
    check(protocol.last_pass_state(d, 99) is None, "... and there is no pass the reviewer went through")
    A1 = put_pass(1, [1, 2, 3, 4], [2, 3], motion=[3])
    put_ask(2, "resume", "Resume", ["Resume", "Start over"])
    A3 = put_pass(3, [1, 4], [4], view="video")
    ref3, ref2 = protocol.last_pass_state(d, 4), protocol.last_pass_state(d, 3)
    check(ref3 is not None and ref3["seq"] == 3 and ref3["ids"] == [1, 4]
          and np.array_equal(ref3["A"].toarray(), A3.toarray())
          and ref2 is not None and ref2["seq"] == 1 and ref2["ids"] == [1, 2, 3, 4],
          "last_pass_state: the set of the last answered pass before a request, as it was shown")
    got = protocol.deleted_before(d, 4)
    check([g["id"] for g in got] == [2, 3, 4] and [g["seq"] for g in got] == [1, 1, 3]
          and [g["view"] for g in got] == ["footprint", "footprint", "video"]
          and [g["motion"] for g in got] == [False, True, False],
          f"two passes of one review, a resume in between: every deleted id, with its pass and "
          f"whether it was a motion delete ({[(g['id'], g['seq']) for g in got]})")
    check(np.array_equal(got[0]["A"].toarray().ravel(), col(A1, 1))
          and np.array_equal(got[2]["A"].toarray().ravel(), col(A3, 1))
          and got[0]["A"].shape == (DD1 * DD2, 1),
          "each with its footprint as that pass showed it, one pixel column")
    check([g["id"] for g in protocol.deleted_before(d, 3)] == [2, 3],
          "only the passes before the request asked about are read")
    put_ask(4, "resume", "Start over", ["Resume", "Start over"])
    check(protocol.last_pass_state(d, 5) is None,
          "last_pass_state: 'Start over' begins a new review, the earlier passes do not count")
    A5 = put_pass(5, [1, 2, 3, 4], [1])
    got = protocol.deleted_before(d, 6)
    check([g["id"] for g in got] == [1] and np.array_equal(got[0]["A"].toarray().ravel(), col(A5, 0)),
          "'Start over' begins a new review: what was deleted before it is left out")
    put_pass(6, [2, 3, 4], [], abort=True)
    put_pass(7, [2, 3, 4], [3], state=False)
    check([g["id"] for g in protocol.deleted_before(d, 8)] == [1],
          "an aborted pass and a pass whose state file is gone are skipped, without an error")
    check(protocol.last_pass_state(d, 8)["seq"] == 5,
          "last_pass_state skips them as well")
    put_ask(8, "existing_review", "Overwrite", ["Overwrite", "Cancel"])
    check(protocol.last_pass_state(d, 9) is None,
          "last_pass_state: 'Existing review found' begins a new review too")
    check(protocol.deleted_before(d, 9) == [],
          "'Existing review found' begins a new review as well")
    put_pass(9, [1, 2], [2])
    A10 = put_pass(10, [2, 3], [2])
    got = protocol.deleted_before(d, 11)
    check([g["id"] for g in got] == [2] and got[0]["seq"] == 10
          and np.array_equal(got[0]["A"].toarray().ravel(), col(A10, 0)),
          "an id deleted in two passes is listed once, as it was deleted last")

print("the notice rule (review_app.find_reshaped): weak, or taken over by a deleted cell")
with tempfile.TemporaryDirectory() as td:
    from review_ui.review_app import LIKE_MIN, TAKEN_MARGIN, WEAK_SIM, find_reshaped

    d = Path(td) / ".review_ui"
    d.mkdir()
    PX, TT = 60, 4
    rng = np.random.default_rng(5)
    base = np.zeros((PX, 4))
    for j in range(4):                       # four cells on pixels of their own
        base[j * 12:j * 12 + 10, j] = 1.0 + rng.random(10)

    def put_state(seq, ids, A, sim):
        zeros = np.zeros((len(ids), TT), np.float32)
        sio.savemat(str(protocol.state_path(d, seq)), {
            "A": sp.csc_matrix(A), "ids": np.asarray(ids, float).reshape(-1, 1),
            "sim": np.asarray(sim, float).reshape(-1, 1), "C": zeros, "C_raw": zeros,
            "S": zeros, "d1": 6.0, "d2": 10.0, "seq": float(seq)})

    def unit(v):
        return v / np.linalg.norm(v)

    # pass 1 shows cells 1..4; cell 2 is deleted
    put_state(1, [1, 2, 3, 4], base, [1, 1, 1, 1])
    protocol.atomic_write_text(protocol.req_path(d, 1), json.dumps(
        {"seq": 1, "kind": "pass", "view": "video", "n": 4, "n_review": 4, "token": "t"}))
    protocol.write_reply(d, 1, del_ids=np.asarray([2.0]).reshape(-1, 1),
                         motion_ids=np.asarray([2.0]).reshape(-1, 1))
    # after an update: cell 1 is now mostly the deleted cell 2 (similarity 0.81 as the engine
    # sees it), cell 3 drifted a little towards it, cell 4 lost its shape but looks like none
    took = 0.35 * unit(base[:, 0]) + 0.94 * unit(base[:, 1])
    drift = 0.99 * unit(base[:, 2]) + 0.10 * unit(base[:, 1])
    other = rng.random(PX) * (base.sum(axis=1) == 0)
    now = np.column_stack([took, drift, other])
    put_state(2, [1, 3, 4], now, [0.81, 0.97, 0.30])
    found = find_reshaped(d, protocol.load_state(d, 2), 2)
    c_del, c_own = float(unit(took) @ unit(base[:, 1])), float(unit(took) @ unit(base[:, 0]))
    check(sorted(found) == [0, 2], f"named: the cell taken over and the weak one, not the one that drifted ({sorted(found)})")
    e = found.get(0, {})
    check(e.get("taken") and e["sim"] == 0.81 and e["sim"] >= WEAK_SIM
          and e["like"]["id"] == 2 and e["like"]["motion"] and e["like"]["view"] == "video"
          and abs(e["like"]["cos"] - c_del) < 1e-6 and abs(e["own"] - c_own) < 1e-6
          and c_del >= LIKE_MIN and c_del - c_own >= TAKEN_MARGIN,
          f"taken over: matches the deleted cell {c_del:.2f}, itself as last gone through "
          f"{c_own:.2f}; its similarity 0.81 alone would not have named it")
    w = found.get(2, {})
    check(w.get("sim") == 0.30 and not w.get("taken") and w.get("like") is None,
          "weak: similarity below the limit, like no deleted cell")
    check(1 not in found and float(unit(drift) @ unit(base[:, 1])) < LIKE_MIN,
          "a cell that drifted a little towards the deleted one is left alone")
    edge = find_reshaped(d, protocol.load_state(d, 2), 2, margin=c_del - c_own + 0.01)
    check(0 not in edge and 2 in edge, "the margin decides: a little above the difference and it is not named")
    # the reviewer goes through the set again (pass 2 answered): nothing is named after it
    protocol.atomic_write_text(protocol.req_path(d, 2), json.dumps(
        {"seq": 2, "kind": "pass", "view": "footprint", "n": 3, "n_review": 4, "token": "t"}))
    protocol.write_reply(d, 2, del_ids=np.zeros((0, 1)), motion_ids=np.zeros((0, 1)))
    put_state(3, [1, 3, 4], now, [1, 1, 1])
    check(find_reshaped(d, protocol.load_state(d, 3), 3) == {},
          "after a pass over the set as it is now, the same footprints name nothing")

print(f"\nRESULT: {'ALL PASS' if not fails else str(len(fails)) + ' FAILURE(S)'}")
sys.exit(1 if fails else 0)
