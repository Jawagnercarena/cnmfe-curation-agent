"""
The review window itself (agent/review_ui/review_app.py), hidden, driven through
its own key handlers by a script, against the Python stand-in engine.  A
synthetic session in a temp folder; no MATLAB, no server, nothing visible.

Run:  <PYTHON_EXE> agent/test_review_ui_window.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

AGENT = Path(__file__).resolve().parent
sys.path.insert(0, str(AGENT))

from review_ui import synth  # noqa: E402

fails = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        fails.append(msg)


CELLS = [{"r": 30, "c": 40, "onsets": list(range(60, 1100, 110)), "amp": 5.0},
         {"r": 32, "c": 45, "onsets": list(range(100, 1100, 190)), "amp": 4.0},
         {"r": 90, "c": 120, "onsets": [40, 45, 50, 330], "amp": 6.0},
         {"r": 70, "c": 30, "onsets": [], "amp": 0.0},
         {"r": 110, "c": 60, "onsets": [500, 800], "amp": 7.0},
         {"r": 60, "c": 100, "onsets": [200, 600, 900], "amp": 3.0}]
SPEC = {"answers": [["Intermediate Update", "Yes"], ["Pre-Video Merge", "Skip"],
                    ["Video Review", "Yes, go again"], ["Video Review", "No, continue"],
                    ["Manual Merge", "Skip"], ["Final Check", "Delete neurons"],
                    ["Video Check", "Yes"], ["Video Review", "No, continue"],
                    ["Final Check", "Save now"]],
        "passes": [{"del": [2], "motion": []}, {"del": [], "motion": [1]},
                   {"del": [], "motion": []}, {"del": [1], "motion": []},
                   {"del": [], "motion": []}]}


def run_review(sd, spec, td, tag):
    spec_file = Path(td) / f"spec_{tag}.json"
    report = Path(td) / f"report_{tag}.txt"
    spec_file.write_text(json.dumps(spec))
    p = subprocess.run([sys.executable, str(AGENT / "review_gui.py"), "review", str(sd), "--fake",
                        "--no-field-scan", "--autopilot", str(spec_file), "--report", str(report)],
                       capture_output=True, text=True, timeout=300)
    lines = report.read_text().splitlines() if report.is_file() else []
    return p, lines


with tempfile.TemporaryDirectory() as td:
    sd, truth = synth.make_session(td, d1=128, d2=160, T=1200, cells=CELLS, auto_rejected=(3,))
    before = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in sd.iterdir()}

    print("a whole review through the window")
    p, lines = run_review(sd, SPEC, td, "full")
    check(p.returncode == 0, f"the window runs the review to the end (exit {p.returncode})"
          + ("" if p.returncode == 0 else "\n" + p.stdout[-1500:] + p.stderr[-1500:]))
    kinds = [ln.split()[1].rstrip(":") for ln in lines if ln[:4].isdigit()]
    check(kinds.count("ask") == len(SPEC["answers"]) and kinds.count("pass") == len(SPEC["passes"])
          and kinds[-1] == "done", f"every scripted question and pass was used: {len(kinds)} requests, last is done")
    check(any("0001 pass footprint: K 5" in ln for ln in lines),
          "the first pass shows the 5 review candidates (1 of 6 was auto-rejected)")
    # the stand-in sorts by mean of C (largest first); work the expected ids out independently
    rows = [0, 1, 2, 4, 5]
    alive = list(__import__("numpy").argsort(-truth["c"][rows].mean(axis=1), kind="stable") + 1)
    expect = []
    for ps in SPEC["passes"]:
        gone = [alive[i - 1] for i in ps["del"]] + [alive[i - 1] for i in ps["motion"]]
        expect.append((sorted(int(i) for i in gone), sorted(int(alive[i - 1]) for i in ps["motion"])))
        alive = [i for i in alive if i not in gone]
    got = []
    for ln in lines:
        if " pass " in ln and "delete ids" in ln:
            dele = json.loads(ln.split("delete ids ")[1].split(", motion ids")[0])
            mot = json.loads(ln.split("motion ids ")[1])
            got.append((dele, mot))
    check(got == expect, f"the keys pressed in the window reached the engine as the right ids: {got}")
    check(any("done: n_final 2" in ln for ln in lines) and lines[-1] == "engine exit code 0",
          "the engine reports 2 final neurons and ends cleanly")
    looks = [ln for ln in lines if ln[:4].isdigit() and ln[5:].startswith("look: K ")]
    asks = [ln for ln in lines if " ask final_check: " in ln]
    check(len(looks) == 2 and [ln[:4] for ln in looks] == [ln[:4] for ln in asks]
          and looks[-1][5:].startswith("look: K 2,"),
          f"each of the two Final Check questions was shown with the set that would be saved; "
          f"the last one has the 2 neurons that are saved: {looks}")
    after = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in sd.iterdir()}
    check(before == after, "nothing in the session folder was created or modified")

    print("going off script")
    bad = dict(SPEC, answers=[["Pre-Video Merge", "Skip"]])
    p, lines = run_review(sd, bad, td, "bad")
    check(p.returncode == 1 and any("ERROR" in ln for ln in lines),
          "a question the script does not expect stops the run with an error, not a wrong answer")
    after = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in sd.iterdir()}
    check(before == after, "and still nothing was written into the session folder")

with tempfile.TemporaryDirectory() as td:
    sd, truth = synth.make_session(td, d1=128, d2=160, T=1200, cells=CELLS, auto_rejected=(3,))

    print("split, trim and merge through the window's own handlers")
    import numpy as np
    rows = [0, 1, 2, 4, 5]
    order = [int(i) for i in np.argsort(-truth["c"][rows].mean(axis=1), kind="stable") + 1]
    c_split, c_trim = CELLS[rows[order[0] - 1]], CELLS[rows[order[1] - 1]]
    box_s = [0, 128, 0, c_split["c"]]                       # left of the centre column
    box_t = [c_trim["r"] - 2, c_trim["r"] + 3, c_trim["c"] - 3, c_trim["c"] + 4]
    spec_edit = {"answers": [["Intermediate Update", "Skip"], ["Pre-Video Merge", "Yes"],
                             ["Video Review", "No, continue"], ["Manual Merge", "Skip"],
                             ["Final Check", "Save now"]],
                 "passes": [{"del": [3], "motion": [], "split": [[1, box_s]], "trim": [[2, box_t]]},
                            {"del": [], "motion": []}],
                 "merges": [[[1, 5]]]}
    p, lines = run_review(sd, spec_edit, td, "edit")
    check(p.returncode == 0, f"a review with a split, a trim and a merge runs to the end (exit "
          f"{p.returncode})" + ("" if p.returncode == 0 else "\n" + p.stdout[-2500:] + p.stderr[-2500:]))
    first = next((ln for ln in lines if ln.startswith("0001 pass")), "")
    check(f"delete ids [{order[2]}]" in first and f"split ids [{order[0]}]" in first
          and f"trim ids [{order[1]}]" in first,
          f"the outline drawn with s and with t reached the engine for the right neurons: {first}")
    check(any(f"merge: groups [[{order[0]}, 6]]" in ln for ln in lines),
          "the merge step sent one group: the split cell (survivor) and the new neuron 6")
    check(any("done: n_final 4" in ln for ln in lines) and lines[-1] == "engine exit code 0",
          "5 neurons - 1 deleted + 1 split off - 1 merged away = 4 at the end")
    spec_scrap = {"answers": [["Intermediate Update", "Skip"], ["Pre-Video Merge", "Skip"],
                              ["Video Review", "No, continue"], ["Manual Merge", "Skip"],
                              ["Final Check", "Save now"]],
                  "passes": [{"del": [1], "motion": [],
                              "split": [[1, [0, 128, 0, c_split["c"] - 1]],
                                        [1, [0, 128, c_split["c"] + 2, 160]]]},
                             {"del": [], "motion": []}]}
    p, lines = run_review(sd, spec_scrap, td, "scrap")
    first = next((ln for ln in lines if ln.startswith("0001 pass")), "")
    second = next((ln for ln in lines if " pass video" in ln), "")
    check(p.returncode == 0 and f"delete ids [{order[0]}]" in first
          and f"split ids [{order[0]}, {order[0]}]" in first and "K 6" in second
          and any("done: n_final 6" in ln for ln in lines),
          "two parts split off a cell and the rest of it deleted: both parts stay "
          f"(5 - 1 + 2 = 6 neurons in the next pass and at the end): {second}")
    p, lines = run_review(sd, dict(spec_edit, merges=[]), td, "nomerge")
    check(p.returncode == 0 and any("merge: no groups" in ln for ln in lines)
          and any("done: n_final 5" in ln for ln in lines),
          "a merge step finished without a group leaves the set as it is (5 at the end)")

    print("marks made before a window closed come back")
    from review_ui import protocol
    from review_ui.fake_engine import FakeEngine
    from review_ui.movie import Movie, compute_movie_stats
    from review_ui.review_app import ReviewApp
    from review_ui.session_files import load_cn_pnr, load_session

    folder = Path(td) / "ui"
    folder.mkdir()
    protocol.write_lock(folder, protocol.new_token(), session=str(sd), fake=True)
    protocol.touch_window_alive(folder)
    sess = load_session(sd)
    fake = FakeEngine(sd, sess.footprints, sess.C, sess.C_raw, sess.S, folder=folder)
    # request 1 will be the first footprint pass; this is the journal a window
    # would have left behind had it closed in the middle of that pass
    j = protocol.Journal(folder, 1)
    j.append(4, "delete")
    j.append(2, "motion")
    j.append(4, "keep")                    # the delete of id 4 was taken back
    j.append(5, "delete")
    movie = Movie(sd)
    ms = compute_movie_stats(movie, n_pairs=100)
    Cn, pnr, factor, _notes = load_cn_pnr(sd, movie.d1, movie.d2)
    spec = {"answers": [["Intermediate Update", "Skip"], ["Pre-Video Merge", "Skip"],
                        ["Video Review", "No, continue"], ["Manual Merge", "Skip"],
                        ["Final Check", "Save now"]],
            "passes": [{"del": [], "motion": []}, {"del": [], "motion": []}]}
    app = ReviewApp(sd, folder, movie, ms, Cn=Cn, pnr=pnr, pnr_factor=factor, fake=fake,
                    autopilot=spec, field_scan=False)
    fake.start()
    app.run()
    first = next((ln for ln in app.report if ln.startswith("0001 pass")), "")
    check("delete ids [2, 5], motion ids [2]" in first,
          f"the first pass went to the engine with the journal's marks and no key pressed: {first}")
    check(app.exit_code == 0 and fake.result is not None and fake.result["status"] == "done"
          and sorted(fake.result["kept_ids"]) == [1, 3, 4] and fake.result["motion_ids"] == [2],
          f"the engine ends with ids {sorted((fake.result or {}).get('kept_ids', []))} kept, id 2 a motion delete")
    check(any("restored 3 mark(s)" in ln for ln in app._log_lines),
          "the text output says the marks were restored")

    print("drawing an outline with the mouse, previews, undo; the merge step by keys and clicks")
    import time
    from types import SimpleNamespace as Ev
    from review_ui import display as D

    folder = Path(td) / "ui2"
    folder.mkdir()
    protocol.write_lock(folder, protocol.new_token(), session=str(sd), fake=True)
    protocol.touch_window_alive(folder)
    # grace 600 s as the launcher gives it: this section drives the handlers by hand and
    # only runs the window's timers (its heartbeat among them) inside pump()
    fake = FakeEngine(sd, sess.footprints, sess.C, sess.C_raw, sess.S, folder=folder, grace=600)
    movie = Movie(sd)
    app = ReviewApp(sd, folder, movie, ms, Cn=Cn, pnr=pnr, pnr_factor=factor, fake=fake,
                    field_scan=False, hidden=True)
    fake.start()

    def pump(cond, timeout=20.0):
        t0 = time.time()
        while not cond() and time.time() - t0 < timeout:
            app.root.update()
            time.sleep(0.01)
        return cond()

    def akey(ks, ch=None):
        app._on_key(Ev(keysym=ks, char=ks if ch is None else ch))

    def mouse(x, y, ax=None):
        return Ev(inaxes=ax if ax is not None else app.panels.ax_clip, xdata=float(x),
                  ydata=float(y), button=1)

    def drag(pts):
        app._on_click(mouse(*pts[0]))
        for q in pts[1:]:
            app._on_motion(mouse(*q))
        app._on_release(mouse(*pts[-1]))

    check(pump(lambda: app.mode == "pass"), "the window reaches the first pass")
    app.goto(0)
    m, P = app.m, app.panels
    r0, r1, c0, c1 = m.crop_box[0]
    cen_r, cen_c = (float(v) for v in m.cents[0])
    left_half = [(c0 - 0.5, r0 - 0.5), (cen_c, r0 - 0.5), (cen_c, r1 - 0.5), (c0 - 0.5, r1 - 0.5)]
    orig_fp = app.sess.footprints[0].copy()
    seg_before = P._segs[0].copy()

    akey("s")
    check(app.draw is not None and app.draw["kind"] == "split" and not app.playing
          and "split" in app.var_banner.get(), "s opens an outline for a split and pauses the clip")
    akey("k")
    check(int(m.marks[0]) == D.UNDECIDED and "outline is open" in app.last_msg,
          "while the outline is open a mark is refused, with a message")
    akey("period", ".")
    check(app.draw is not None, "stepping frames is still allowed while drawing")
    drag(left_half)
    check(app.draw["mask"] is not None and "would become a NEW neuron" in app.last_msg
          and len(P.ln_pend_fp.get_xdata()) > 3 and len(P.ln_lasso.get_xdata()) == 5,
          "releasing the mouse closes the outline and shows a preview of both parts")
    check(m.edits == [] and app.journal.replay_edits() == [],
          "a preview changes nothing yet")
    akey("Escape")
    check(app.draw is None and m.edits == [] and "cancelled" in app.last_msg
          and len(P.ln_lasso.get_xdata()) == 0 and len(P.ln_pend_fp.get_xdata()) == 0,
          "Esc drops the outline and the preview")

    akey("s")
    drag(left_half)
    akey("Return")
    part = m.split_parts(0)[0]
    check(app.draw is None and len(m.edits) == 1 and m.edits[0]["kind"] == "split"
          and np.array_equal(m.current_fp(0) + part, orig_fp) and part.any() and m.current_fp(0).any(),
          "Enter accepts the split: the two parts add up to the footprint exactly")
    ed = app.journal.replay_edits()
    check(len(ed) == 1 and ed[0][0] == "split" and ed[0][1] == int(app.sess.ids[0])
          and len(ed[0][2]) == int(m.edits[0]["mask"].sum()),
          "the split is in the journal with its outline's pixels")
    check("[split]" in app.var_pos.get() and len(P.lc_extra_fov.get_segments()) == 1
          and not np.array_equal(P._segs[0], seg_before),
          "the side text says split, the new part is outlined, the cell's outline shrank")
    akey("u")
    check(m.edits == [] and app.journal.replay_edits() == [] and "[split]" not in app.var_pos.get()
          and len(P.lc_extra_fov.get_segments()) == 0 and np.array_equal(P._segs[0], seg_before)
          and np.array_equal(m.current_fp(0), orig_fp),
          "u takes the split back everywhere: model, journal, outlines")

    box = [(cen_c - 3.5, cen_r - 2.5), (cen_c + 3.5, cen_r - 2.5), (cen_c + 3.5, cen_r + 2.5),
           (cen_c - 3.5, cen_r + 2.5)]
    akey("t")
    drag(box)
    check("would keep" in app.last_msg, "t previews a trim: what the cell would keep")
    akey("Return")
    check(m.trim_of(0) is not None and "[trimmed]" in app.var_pos.get()
          and 0 < int((m.current_fp(0) > 0).sum()) < int((orig_fp > 0).sum()),
          "Enter accepts the trim: the footprint is smaller")
    akey("T")
    check(m.trim_of(0) is None and np.array_equal(m.current_fp(0), orig_fp)
          and app.journal.replay_edits()[-1][0] == "trim_cancel", "T cancels the trim")
    akey("T")
    check("no trim to cancel" in app.last_msg, "T on an untrimmed cell says so")

    akey("s")
    app._on_click(mouse(cen_c, cen_r))
    app._on_release(mouse(cen_c, cen_r))
    check(app.draw is not None and app.draw["mask"] is None and "not an outline" in app.last_msg,
          "a click without a drag is not taken for an outline")
    far = [(c0 + 0.5, r0 + 0.5), (c0 + 2.5, r0 + 0.5), (c0 + 2.5, r0 + 2.5), (c0 + 0.5, r0 + 2.5)]
    drag(far)
    check(app.draw["mask"] is None and "nothing of the footprint" in app.last_msg,
          "an outline that misses the footprint is refused")
    whole = [(c0 - 0.5, r0 - 0.5), (c1 - 0.5, r0 - 0.5), (c1 - 0.5, r1 - 0.5), (c0 - 0.5, r1 - 0.5)]
    drag(whole)
    check(app.draw["mask"] is None and "nothing would be left" in app.last_msg,
          "a split outline around the whole footprint is refused")
    app._on_click(mouse(5, 5, ax=P.ax_fov))
    check(app.pos == 0 and "clip panel" in app.last_msg,
          "a click on another panel while drawing does not move to another neuron")
    drag(left_half)
    akey("Return")
    akey("d")
    check(int(m.marks[0]) == D.DELETE and "only what is left of it" in app.last_msg
          and "split off it stays" in app.last_msg,
          "deleting a split cell says that only the rest of it goes and the part split off stays")
    akey("e")
    text = app.card["frame"].winfo_children()[1].cget("text")
    check("1 of the new neurons were split off cells that you delete: they stay" in text,
          "and the end-of-pass card says it again")
    app._card_choose("Back to the pass")
    akey("u")
    check(int(m.marks[0]) == D.UNDECIDED and app.pos == 0 and len(m.splits_of(0)) == 1,
          "u takes the delete back and leaves the split")
    akey("e")
    card = app.card
    check(card is not None and "split    1" in card["frame"].winfo_children()[1].cget("text")
          and "they stay" not in card["frame"].winfo_children()[1].cget("text"),
          "the end-of-pass card counts the split")
    app._card_choose("End the pass")
    first = next((ln for ln in app.report if ln.startswith("0001 pass")), "")
    check(f"split ids [{int(app.sess.ids[0])}]" in first, f"the split went to the engine: {first}")

    check(pump(lambda: app.mode == "ask") and app._card_choose("Skip"), "intermediate update: Skip")
    check(pump(lambda: app.mode == "ask" and app.req.get("key") == "pre_video_merge")
          and app._card_choose("Yes"), "'Yes' on the merge question can be chosen now")
    check(pump(lambda: app.mode == "merge") and app.sess.K == 6,
          "the merge step opens with the 5 neurons plus the one split off")
    from review_ui.merge_panels import MergePanels
    from review_ui.panels import Panels
    from review_ui.review_app import MERGE_HELP
    m, P = app.m, app.panels
    side = app.txt.get("1.0", "end")
    check(isinstance(P, MergePanels) and len(app.fig.axes) == 5
          and not hasattr(P, "ax_ctx") and not hasattr(P, "ax_gal1"),
          "the merge step has a screen of its own: the field, the picked cells, the merged "
          "footprint and two trace panels -- no clip, context, gallery or strip")
    check("PICKED" in side and "GROUPS MADE" in side and "SUGGESTED PAIRS" in side
          and "per 1000" not in side and "merge step" in app.var_pos.get(),
          "the side list holds the picks, the groups and the suggested pairs, no statistics")
    check(app.lbl_help.cget("text") == MERGE_HELP and app.row_merge.winfo_manager() == "pack"
          and app.row_marks.winfo_manager() == "",
          "the key list and the buttons are the merge step's (keep / delete / motion are away)")

    def fclick(x, y, button=1):
        app._on_click(Ev(inaxes=P.ax_fov, xdata=float(x), ydata=float(y), button=button))
        app._on_release(Ev(inaxes=P.ax_fov, xdata=float(x), ydata=float(y), button=button))

    cen = {k: (float(m.cents[k][1]), float(m.cents[k][0])) for k in range(app.sess.K)}
    for ch in ("k", "d", "m", "s", "n", "v"):
        akey(ch)
    akey("period", ".")
    akey("Return")
    check(app.sel == [] and not m.marks.any() and "at least two" in app.last_msg,
          "the keys of a pass do nothing on this screen, and Enter without picks says what is needed")

    # a stack: the two overlapping cells of the synthetic session
    pair = next(((a, b) for a in range(app.sess.K) for b in range(a + 1, app.sess.K)
                 if any(e["j"] == b for e in m.stacked[a])), None)
    check(pair is not None, "the synthetic session has two outlines lying on each other")
    a, b = pair
    both = np.intersect1d(m.outline_px[a], m.outline_px[b])
    row, col = divmod(int(both[len(both) // 2]), app.sess.d2)
    fclick(col, row)
    first_pick = list(app.sel)
    check(len(app.sel) == 1 and app.sel[0] in (a, b) and "2 outlines here" in app.last_msg
          and "picked now" in app.last_msg and app.dots == [(float(col), float(row))]
          and list(P.dots.get_xdata()) == [float(col)] and len(P.lc_pick.get_segments()) == 1,
          "a click picks the nearest cell at that point, names every cell there, and leaves "
          "a dot where it landed")
    check(np.asarray(P.im_sel.get_array()).ndim == 3 and len(P.ln_tr[0].get_xdata()) == app.sess.T
          and len(P.ln_mtr.get_xdata()) == 0 and "second cell" in P.txt_mrg.get_text(),
          "one pick: its shape and its trace are shown; nothing merged yet")
    fclick(col, row)
    check(sorted(app.sel) == [a, b] and app.sel[0] == first_pick[0] and len(app.dots) == 2,
          "a second click at the same spot picks the OTHER cell there; the first stays picked")
    check(len(P.ln_mtr.get_xdata()) == app.sess.T and len(P.ln_tr[1].get_xdata()) == app.sess.T
          and P.ln_tr[0].get_color() == D.PICK_COLOURS[0]
          and P.ln_tr[1].get_color() == D.PICK_COLOURS[1]
          and float(np.asarray(P.im_mrg.get_array()).max()) > 0
          and len(P.lc_sel.get_segments()) == 2 and P.txt_mrg.get_text() == "",
          "two picks: both traces in their colours, the merged footprint and the merged trace")
    side = app.txt.get("1.0", "end")
    check("survivor" in side and "overlap" in side and "r " in side,
          "the side list names the survivor and gives each other pick's overlap and trace r with it")
    # the picked traces: overlaid (one zero line, see-through) or stacked (key t)
    from review_ui.merge_panels import ALPHA_OVERLAID, STACK_CLEAR
    y0, y1 = (np.asarray(P.ln_tr[i].get_ydata(), float) for i in (0, 1))
    check(not app.merge_stacked and not P.stacked
          and P.ln_tr[0].get_alpha() == ALPHA_OVERLAID and P.ln_tr[1].get_alpha() == ALPHA_OVERLAID
          and ALPHA_OVERLAID < 0.9 and not P.base_tr[1].get_visible()
          and not P.lbl_tr[0].get_visible() and "overlaid" in P.ax_tr.get_title(loc="left"),
          "two picked traces lie on one zero line, see-through so that the one on top does "
          "not hide the other; the title says overlaid")
    akey("t")
    s0, s1 = (np.asarray(P.ln_tr[i].get_ydata(), float) for i in (0, 1))
    step = float(np.median(y1 - s1))
    check(app.merge_stacked and P.stacked and np.allclose(s0, y0) and np.allclose(s1, y1 - step)
          and step >= max(float(y0.max()), float(y1.max())) + STACK_CLEAR - 1e-6
          and float(s1.max()) <= -STACK_CLEAR + 1e-6,
          f"t stacks them: the second trace on a zero line of its own, {step:.1f} noise SD "
          f"lower, so that none of its peaks reaches the zero line of the first")
    check(P.base_tr[0].get_visible() and P.base_tr[1].get_visible()
          and float(P.base_tr[1].get_ydata()[0]) == -step
          and [P.lbl_tr[i].get_text() for i in (0, 1)]
          == [f"#{int(app.sess.cand_no[k])}" for k in app.sel]
          and P.lbl_tr[1].get_visible() and not P.lbl_tr[2].get_visible()
          and "stacked" in P.ax_tr.get_title(loc="left") and "stacked" in app.last_msg,
          "each stacked trace has its zero line and its cell number; title and text say stacked")
    akey("t")
    check(not app.merge_stacked and np.allclose(np.asarray(P.ln_tr[1].get_ydata(), float), y1)
          and not P.lbl_tr[1].get_visible(), "t again puts them back on one zero line")
    # the outline under the mouse lights up, with its number, before any click
    from matplotlib import patheffects
    check(any(isinstance(e, patheffects.Stroke) for e in (P.lc_pick.get_path_effects() or []))
          and any(isinstance(e, patheffects.Stroke) for e in (P.lc_all.get_path_effects() or []))
          and float(P.lc_pick.get_linewidths()[0]) > 2.0,
          "picked outlines are wide and every outline has a dark edge under it")
    other = next(k for k in range(app.sess.K) if k not in (a, b)
                 and not any(e["j"] in (a, b) for e in m.stacked[k]))
    app._hover_t = 0.0
    app._on_motion(Ev(inaxes=P.ax_fov, xdata=cen[other][0], ydata=cen[other][1], button=None))
    check(P._hover == (other,) and len(P.lc_hover.get_segments()) == 1
          and P.txt_hover.get_text() == f"#{int(app.sess.cand_no[other])}"
          and P.lc_hover in P.animated and P.txt_hover in P.animated
          and sorted(app.sel) == [a, b],
          "moving the mouse onto a cell lights its outline up and writes its number; "
          "nothing is picked by that")
    app._hover_t = 0.0
    app._on_motion(Ev(inaxes=P.ax_fov, xdata=float(col), ydata=float(row), button=None))
    check(set(P._hover) == {a, b} and len(P.lc_hover.get_segments()) == 2
          and all(f"#{int(app.sess.cand_no[k])}" in P.txt_hover.get_text() for k in (a, b)),
          "where two outlines lie on each other both light up, with both numbers")
    app._hover_t = 0.0
    app._on_motion(Ev(inaxes=None, xdata=None, ydata=None, button=None))
    check(P._hover == () and P.txt_hover.get_text() == "" and len(P.lc_hover.get_segments()) == 0,
          "and the light goes out when the mouse leaves the field")
    fclick(col, row)
    check(sorted(app.sel) == [a, b] and "nothing new to pick" in app.last_msg
          and "never unpicks" in app.last_msg and len(app.dots) == 3,
          "a third click there changes nothing: a click never unpicks")
    fclick(col, row, button=3)
    check(len(app.sel) == 1 and "unpicked" in app.last_msg,
          "a right-click takes a picked cell at that point out")
    fclick(2, 2)
    check(len(app.sel) == 1 and "no cell there" in app.last_msg,
          "a click on empty field picks nothing and says so")
    akey("Escape")
    check(app.sel == [] and app.dots == [] and len(P.dots.get_xdata()) == 0
          and len(P.lc_pick.get_segments()) == 0 and P.txt_sel.get_text() != "",
          "Esc clears the picks and their dots")

    # zoom: the mouse wheel, the keys, the button -- and NOT a drag.  (A press that moved a
    # few screen pixels before the release used to draw a zoom box: in the real pass of
    # 2026-12-14 a quick second click at one spot zoomed the field four times.)
    d1f, d2f = app.sess.d1, app.sess.d2
    cx, cy = cen[a]
    app._on_click(Ev(inaxes=P.ax_fov, xdata=cx, ydata=cy, button=1))
    on_press = list(app.sel)
    app._on_motion(Ev(inaxes=P.ax_fov, xdata=cx + 25, ydata=cy + 14, button=1))
    app._on_release(Ev(inaxes=P.ax_fov, xdata=cx + 25, ydata=cy + 14, button=1))
    check(on_press == [a] and app.sel == [a] and app.dots == [(cx, cy)]
          and P.fov_span() == (float(d2f), float(d1f)) and "zoomed in" not in app.last_msg
          and not hasattr(P, "rubber"),
          "a press on the field picks the cell there at once; moving the mouse before the "
          "release draws no box, zooms nothing and picks nothing more")
    check("drag" not in MERGE_HELP and "drag" not in P.ax_fov.get_title(loc="left").lower()
          and "wheel" in P.ax_fov.get_title(loc="left"),
          "the key list and the field's title no longer offer a drag; the wheel is named")
    app._on_scroll(Ev(inaxes=P.ax_fov, button="up", xdata=cx, ydata=cy))
    w, h = P.fov_span()
    x0 = min(P.ax_fov.get_xlim())
    check(abs(w - max(d2f / D.FOV_ZOOM, D.FOV_MIN_PX)) < 1e-6 and abs(h / w - d1f / d2f) < 1e-9
          and x0 <= cx <= x0 + w and app.sel == [a],
          f"the mouse wheel zooms the field in around the mouse ({w:.0f} x {h:.0f} px shown)")
    akey("Escape")
    fclick(*cen[a])
    check(app.sel == [a], "a click in the zoomed field picks the cell under it")
    app._on_scroll(Ev(inaxes=P.ax_fov, button="down", xdata=cx, ydata=cy))
    w2 = P.fov_span()[0]
    check(abs(w2 - min(w * D.FOV_ZOOM, d2f)) < 1e-6, "the wheel the other way zooms out again")
    akey("z")
    check(P.fov_span()[0] < w2, "z zooms in")
    app._on_scroll(Ev(inaxes=P.ax_tr, button="up", xdata=app.sess.T / 2.0))
    ta, tb = P.ax_tr.get_xlim()
    check(abs((tb - ta) - app.sess.T / 2.0) < 1e-6 and P.ax_mtr.get_xlim() == (ta, tb)
          and "frames" in app.last_msg, "the mouse wheel on a trace panel zooms both in time")
    app._merge_button(app._merge_zoom_out)
    check(P.fov_span() == (float(d2f), float(d1f)) and P.ax_tr.get_xlim() == (0.0, float(app.sess.T)),
          "the zoom out button shows the whole field and the whole session again")
    akey("Escape")

    # groups
    akey("x")
    check(("no pair" in app.last_msg and not app.sugg) or len(app.sel) == 2,
          f"x takes the next suggested pair, or says there is none ({len(app.sugg)} suggested here)")
    akey("Escape")
    fclick(*cen[0])
    fclick(*cen[5])
    check(app.sel == [0, 5], "the split cell and the part split off it are picked by two clicks")
    akey("Return")
    ids = [int(i) for i in app.sess.ids]
    check(app.groups == [[0, 5]] and app.sel == [] and app.dots == []
          and app.journal.replay_groups() == [[ids[0], ids[5]]] and not m.marks.any()
          and "group 1" in app.last_msg and "1)" in app.txt.get("1.0", "end"),
          "Enter makes the picked cells a group: the journal has it, the side list shows it, "
          "no mark is touched")
    cols = [tuple(np.round(c, 3)) for c in P.lc_all.get_colors()]
    check(cols[0] == cols[5] and cols[0] != cols[1], "the cells of the group are drawn light on the field")
    fclick(*cen[5])
    check(5 not in app.sel and ("in a group" in app.last_msg or app.sel),
          "a grouped cell cannot be picked again")
    akey("Escape")
    akey("u")
    check(app.groups == [] and app.journal.replay_groups() == [] and "undone" in app.last_msg,
          "u undoes the group")
    app._merge_button(app._merge_group)
    check("at least two" in app.last_msg, "the merge button without picks says what is needed")
    fclick(*cen[0])
    fclick(*cen[5])
    app._merge_button(app._merge_group)
    check(app.groups == [[0, 5]], "the merge button makes the group, as Enter does")
    akey("e")
    check(app.card is not None and app.card["title"] == "Finish the merge step?"
          and app.card["buttons"][0] == "Merge and continue", "e asks before finishing, naming the groups")
    app._card_choose("Merge and continue")
    check(any(f"merge: groups [[{ids[0]}, {ids[5]}]]" in ln for ln in app.report),
          "the group went to the engine as ids, survivor first")
    check(pump(lambda: app.mode == "pass") and app.sess.K == 5
          and ids[5] not in [int(i) for i in app.sess.ids],
          f"the next pass shows 5 neurons: the merged-away one is gone (mode {app.mode}, "
          f"K {app.sess.K}; {app.report[-1][:300]})")
    check(isinstance(app.panels, Panels) and app.lbl_help.cget("text") == app.HELP_TEXT
          and app.row_marks.winfo_manager() == "pack" and app.row_merge.winfo_manager() == "",
          "the pass has the review panels, its key list and its buttons back")
    app.quit()
    app._card_choose("Stop MATLAB and close")
    fake.join(timeout=10)
    check(fake.result is not None and fake.result["status"] == "aborted"
          and fake.result["merges"] == [[ids[0], ids[5]]],
          "the window closes, the stand-in engine stops; it had applied the merge")

    print("statistics panel: explanations (h) and kept-cell ranges (H), window hidden")
    from review_ui import reference as R
    from review_ui.app import ViewerApp
    from review_ui.model import ReviewModel

    def grp(lo, mid, hi):
        return {"n": 50, "p5": lo, "p25": lo, "p50": mid, "p75": hi, "p95": hi}

    ref = R.Reference({"schema": 1, "area": "TEST", "made": "2026-01-01", "n_sessions": 2,
                       "n_candidates": 100, "groups": {"keep": 50, "delete": 50},
                       "stats": {"ev_per_1000": {"keep": grp(3.0, 5.0, 9.0), "delete": grp(0.0, 1.0, 4.0),
                                                 "auc_keep_over_delete": 0.9,
                                                 "delete_below_keep_p5": 0.6,
                                                 "delete_above_keep_p95": 0.0}}})
    movie = Movie(sd)
    sess = load_session(sd)
    model = ReviewModel(sess)
    model.attach_movie_stats(ms)
    view = ViewerApp(sess, movie, ms, model, field_scan=False, hidden=True, ref=ref)
    view.root.update()

    def key(ch):
        view._on_key(Ev(keysym=ch, char=ch))

    def panel():
        return view.txt.get("1.0", "end")

    def tagged(tag):
        r = view.txt.tag_ranges(tag)
        return [view.txt.get(r[i], r[i + 1]) for i in range(0, len(r), 2)]

    view.goto(3)                       # the cell with 2 events in 1200 frames: 1.67 per 1000
    short = panel()
    check("[3 to 9] LOW" in short and any("per 1000 fr" in t for t in tagged("warn")),
          "a value below the kept range is marked LOW and drawn in the warning colour")
    view.goto(0)                       # 10 events: 8.33 per 1000, inside the range
    check("[3 to 9]" in panel() and "LOW" not in panel() and tagged("warn") == [],
          "a value inside the range carries the range and no mark")
    n_short = panel().count("\n")
    key("h")
    long = panel()
    check(view.explain and long.count("\n") > n_short + 40 and "ACORN's own" in long
          and any("kept:" in t for t in tagged("ref")) and len(tagged("note")) > 10,
          "h writes what each number means under it, with the measured lines")
    key("h")
    check(panel().count("\n") == n_short, "h again gives the short list back")
    key("H")
    check("[" not in panel() and "hidden" in view.last_msg, "H hides the kept-cell ranges")
    key("H")
    check("[3 to 9]" in panel(), "H again shows them")
    view.ref = None
    key("H")
    check("no kept-cell ranges" in view.last_msg, "without a reference H says there is none")
    view.quit()

with tempfile.TemporaryDirectory() as td:
    # The three faults the red team found in the window (2026-12-13), each with
    # its scenario.  A synthetic NON-SQUARE session, the stand-in engine, the
    # window hidden and NOT on autopilot (except where said), so its handling
    # of errors and cards runs as it would for a person.
    import scipy.io as sio
    from review_ui import engine as E
    from review_ui import orient
    from review_ui.review_app import CARD_GUARD
    from review_ui.scripted import box_mask

    FD1, FD2 = 96, 150
    FCELLS = [{"r": 30, "c": 118, "onsets": list(range(60, 1100, 110)), "amp": 9.0,
               "sr": 3.0, "sc": 5.0},                                    # the cell that is edited
              {"r": 70, "c": 40, "onsets": list(range(100, 1100, 190)), "amp": 2.0},
              {"r": 60, "c": 100, "onsets": [200, 600, 900], "amp": 2.0}]
    T_BOX = [28, 33, 115, 122]      # what the trim keeps: the core of the cell
    S_BOX = [26, 35, 112, 125]      # a split outline that holds all of T_BOX, not the whole footprint
    S_SMALL = [28, 33, 115, 118]    # a split outline that takes only the left part of T_BOX
    fsd, _ = synth.make_session(td, d1=FD1, d2=FD2, T=1200, cells=FCELLS, pixel_noise=1.0)
    fsess = load_session(fsd)
    fmovie = Movie(fsd)
    fms = compute_movie_stats(fmovie, n_pairs=100)
    fmovie.close()
    fCn, fpnr, ffactor, _notes = load_cn_pnr(fsd, FD1, FD2)

    def px_of(box):
        return [int(i) for i in orient.mask_to_matlab_index(box_mask(box, FD1, FD2))]

    def open_review(name, autopilot=None, journal=()):
        """A protocol folder, a stand-in engine (not started) and a hidden
        window on it.  journal: (id, action, box) records a window would have
        left behind for request 1."""
        folder = Path(td) / name
        folder.mkdir()
        protocol.write_lock(folder, protocol.new_token(), session=str(fsd), fake=True)
        protocol.touch_window_alive(folder)
        eng = FakeEngine(fsd, fsess.footprints, fsess.C, fsess.C_raw, fsess.S, folder=folder,
                         grace=600)
        for ident, action, box in journal:
            protocol.Journal(folder, 1).append(ident, action, px=px_of(box))
        win = ReviewApp(fsd, folder, Movie(fsd), fms, Cn=fCn, pnr=fpnr, pnr_factor=ffactor,
                        fake=eng, autopilot=autopilot, field_scan=False, hidden=True)
        return folder, eng, win

    def card_text():
        return app.card["frame"].winfo_children()[1].cget("text")

    def card_buttons():
        return [b.cget("text") for b in app.card["frame"].winfo_children()[2].winfo_children()]

    def at_ask(key):
        return pump(lambda: app.mode == "ask" and app.card is not None
                    and app.req.get("key") == key)

    def outline(box):
        app.finish_outline(app._box_outline(box))

    # pump() and akey() above act on the global `app`
    print("a request that failed to show is shown again (red-team finding 3)")
    folder, fake, app = open_review("ui_fix", journal=[(1, "trim", T_BOX), (1, "split", S_BOX)])
    real_load = app._load_request_set
    calls = []

    def load_fails_once(req):
        calls.append(req["seq"])
        if len(calls) == 1:
            raise RuntimeError("test: the state file could not be read")
        return real_load(req)

    app._load_request_set = load_fails_once
    fake.start()
    check(pump(lambda: app.mode == "failed") and app.card is not None,
          "a handler that raises puts a card up instead of a window that waits for ever")
    c = app.card
    check(app.seen_seq == 0 and calls == [1] and not protocol.rep_path(folder, 1).exists()
          and any("WINDOW ERROR" in ln for ln in app._log_lines),
          "the request is not marked as seen, nothing was sent to the engine, the error is in the text output")
    check(c["buttons"] == ["Try again", "Stop MATLAB"] and c["mouse_only"]
          and card_buttons() == ["Try again", "Stop MATLAB"]
          and "the state file could not be read" in card_text() and "Request 1 (a pass)" in card_text(),
          "the card carries the error text and two buttons, Try again and Stop MATLAB, without numbers")
    app._beat = 0.0
    pump(lambda: False, timeout=0.8)
    check(calls == [1] and app.mode == "failed" and app.card is c
          and protocol.file_age(folder / "window_alive.txt") < 1.5 and fake.is_alive(),
          "while the card is up nothing is retried by itself (0.8 s of polling) and the window's "
          "heartbeat goes on")
    c["t"] = time.time() - 60
    akey("1")
    check(app.card is c and calls == [1] and "with the mouse" in app.last_msg,
          "a number key does not answer that card")
    check(app._card_choose("Try again") and pump(lambda: app.mode == "pass") and calls == [1, 1]
          and app.seen_seq == 1 and app.failed is None and app.card is None and app.sess.K == 3,
          "Try again runs the handler once more: the pass opens and the request now counts as seen")

    print("no edit leaves a kept cell with an empty footprint (red-team finding 1)")
    m = app.m
    k = int(np.argmin(np.hypot(m.cents[:, 0] - 30, m.cents[:, 1] - 118)))
    other = (k + 1) % app.sess.K
    n_k = int(app.sess.cand_no[k])
    t_mask, s_mask = box_mask(T_BOX, FD1, FD2), box_mask(S_BOX, FD1, FD2)
    fp_k = app.sess.footprints[k]
    check(float(fp_k[t_mask].sum()) > 0 and float(fp_k[~s_mask].sum()) > 0 and not (t_mask & ~s_mask).any(),
          "(set-up) the trim outline holds part of the cell, the split outline holds all of the "
          "trim outline and not the whole footprint")
    check(int(app.sess.ids[k]) == 1 and [e["kind"] for e in m.edits] == ["trim", "split"]
          and not (m.current_fp(k) > 0).any()
          and any("restored 0 mark(s) and 2 split / trim step(s)" in ln for ln in app._log_lines),
          "edits restored from the journal (a trim, then a split that takes all the trim keeps) "
          "come back once, and leave the cell with no pixel")
    app.goto(other)
    akey("e")
    check(app.card is not None and app.card["buttons"] == ["Back to the pass"]
          and "cannot end" in app.card["title"] and f"#{n_k}" in card_text()
          and "empty footprint" in card_text() and f"#{n_k}" in app.last_msg,
          f"e does not offer 'End the pass' while that cell is kept: the card names it (#{n_k})")
    check(not app._card_choose("End the pass") and app.mode == "pass"
          and not protocol.rep_path(folder, 1).exists(),
          "'End the pass' cannot be chosen and nothing goes to the engine")
    app._card_choose("Back to the pass")
    app.goto(k)
    akey("d")
    akey("e")
    check(app.card is not None and app.card["buttons"] == ["End the pass", "Back to the pass"],
          "marking the emptied cell delete unblocks the end of the pass")
    app._card_choose("Back to the pass")
    akey("u")
    akey("e")
    check(int(m.marks[k]) == D.UNDECIDED and app.card["buttons"] == ["Back to the pass"],
          "taking the delete back blocks it again")
    app._card_choose("Back to the pass")
    akey("u")
    akey("u")
    check(m.edits == [] and app.journal.replay_edits() == [] and app.pos == k
          and np.array_equal(m.current_fp(k), fp_k), "u, u takes the two restored edits back")

    def n_standing():
        return len(m.edits), len(app.journal.replay_edits())

    akey("t")
    outline(T_BOX)
    akey("Return")
    check(app.draw is None and m.trim_of(k) is not None and n_standing() == (1, 1)
          and (m.current_fp(k) > 0).any(), "an ordinary trim is accepted, as before")
    akey("s")
    outline(S_BOX)
    refused = app.last_msg
    akey("Return")
    check(app.draw is not None and app.draw["mask"] is None and m.splits_of(k) == []
          and n_standing() == (1, 1),
          "trim, then a split whose outline holds everything the trim keeps: REFUSED -- nothing "
          "is added to the edits or to the journal, Enter has nothing to accept")
    check("trim already drawn" in refused and "nothing of the cell would be left" in refused
          and "then T" in refused and "smaller" in refused,
          f"the message says why and what to do: {refused}")
    outline(S_SMALL)
    akey("Return")
    check(app.draw is None and len(m.splits_of(k)) == 1 and n_standing() == (2, 2)
          and (m.current_fp(k) > 0).any() and "accepted" in app.last_msg,
          "a smaller split of the trimmed cell, which leaves part of what the trim keeps, is accepted")
    akey("u")
    akey("T")
    check(m.splits_of(k) == [] and m.trim_of(k) is None and np.array_equal(m.current_fp(k), fp_k),
          "(set-up) split undone, trim cancelled: the cell is whole again")
    akey("s")
    outline(S_BOX)
    akey("Return")
    check(app.draw is None and len(m.splits_of(k)) == 1 and (m.current_fp(k) > 0).any(),
          "with no trim standing the same split outline is an ordinary split, accepted as before")
    before_trim = n_standing()
    akey("t")
    outline(T_BOX)
    refused = app.last_msg
    akey("Return")
    check(app.draw is not None and app.draw["mask"] is None and m.trim_of(k) is None
          and n_standing() == before_trim and "nothing of the footprint is inside" in refused,
          "the other order -- split, then a trim to what the split took -- is still refused as before")
    akey("Escape")
    m.add_edit("trim", k, t_mask)              # as a journal restore does: not through finish_outline
    app.panels.refresh_edits(k)
    check(not (m.current_fp(k) > 0).any() and int(m.marks[k]) == D.UNDECIDED,
          "(set-up) the same trim put in through model.add_edit empties the kept cell")
    app.goto(other)
    akey("e")
    blocked = (app.card is not None and "End the pass" not in app.card["buttons"]
               and f"#{n_k}" in card_text())
    app._card_choose("Back to the pass")
    check(blocked and app.mode == "pass" and not protocol.rep_path(folder, 1).exists(),
          f"a kept cell emptied through model.add_edit blocks 'End the pass'; the card names #{n_k}")
    app.goto(k)
    akey("d")
    akey("e")
    check(app.card is not None and app.card["buttons"][0] == "End the pass"
          and app._card_choose("End the pass") and app.mode == "waiting",
          "marking it delete unblocks the end of the pass, and the pass ends")
    rep = sio.loadmat(str(protocol.rep_path(folder, 1)))
    check(np.asarray(rep["del_ids"]).ravel().tolist() == [1]
          and np.asarray(rep["split_ids"]).ravel().tolist() == [1]
          and np.asarray(rep["trim_ids"]).ravel().tolist() == [1],
          "the reply deletes the emptied cell together with its split and trim: no kept cell "
          "without a pixel leaves the window")

    print("number keys and the cards that cannot be taken back (red-team finding 2)")
    check(at_ask("intermediate_update") and card_buttons() == ["[1]  Yes", "[2]  Skip"]
          and not app.card["mouse_only"], "an ordinary question keeps the numbers on its buttons")
    c, seq = app.card, app.req["seq"]
    c["t"] = time.time()
    akey("2")
    in_guard = app.card is c and not protocol.rep_path(folder, seq).exists()
    c["t"] = time.time() - (CARD_GUARD + 0.1)
    akey("2")
    check(in_guard and app.card is None and app.mode == "waiting"
          and app.report[-1] == f"{seq:04d} ask intermediate_update: Skip",
          "on such a card a digit is ignored during the guard and still answers after it")
    akey("1")                                   # waiting for the engine: the keys go to the viewer
    typed = app.digits
    check(typed == "1" and at_ask("pre_video_merge") and app.digits == ""
          and any("jump to candidate 1: dropped" in ln for ln in app._log_lines),
          "a jump number being typed is gone once a card appears, and the text output says so")
    app._card_choose("Skip")
    pump(lambda: app.mode == "pass")
    akey("e")
    app._card_choose("End the pass")
    at_ask("another_video_pass")
    app._card_choose("No, continue")
    at_ask("manual_merge")
    app._card_choose("Skip")
    akey("1")                                   # the first digit of '13', typed while MATLAB computes
    check(app.digits == "1" and at_ask("final_check"), "(set-up) the Final Check card arrives "
          "while a candidate number is being typed")
    c, seq = app.card, app.req["seq"]
    check(c["mouse_only"] and card_buttons() == ["Delete neurons", "Merge neurons", "Save now"]
          and app.digits == "", "the Final Check card has no numbers on its buttons, and the "
          "typed digit is dropped")
    answered = []
    for age in (0.0, CARD_GUARD + 0.1, 3600.0):
        c["t"] = time.time() - age
        for ch in "1234567890":
            akey(ch)
        answered.append(app.card is not c or protocol.rep_path(folder, seq).exists())
    pump(lambda: False, timeout=0.4)
    check(answered == [False, False, False] and app.mode == "ask" and fake.is_alive()
          and not any("final_check" in ln for ln in fake.log) and "with the mouse" in app.last_msg,
          "a digit on the Final Check card answers nothing at any card age (new, just past the "
          "guard, an hour old); one line says it is answered with the mouse")
    check(app._card_choose("Save now") and pump(lambda: app.mode == "done")
          and app.report[-2] == f"{seq:04d} ask final_check: Save now",
          "a click answers it")
    fake.join(timeout=10)
    check(fake.result is not None and fake.result["status"] == "done"
          and fake.result["emptied"] == [], "the review ends; the engine had no empty footprint to remove")
    app._show_ask({"seq": 900, "kind": "ask", "key": "existing_review", "title": "Video Check",
                   "text": "x", "buttons": ["Overwrite", "Cancel"], "default": "Cancel"})
    c = app.card
    c["t"] = time.time() - 60
    akey("1")
    by_key = c["mouse_only"] and card_buttons() == ["Overwrite", "Cancel"] and app.card is c
    app._show_ask({"seq": 901, "kind": "ask", "key": "video_after_delete", "title": "Final Check",
                   "text": "x", "buttons": ["Yes", "Skip"], "default": "Skip"})
    check(by_key and not app.card["mouse_only"] and card_buttons() == ["[1]  Yes", "[2]  Skip"],
          "the rule goes by the request's key, not by its title: 'existing_review' under another "
          "title is mouse-only, another question titled 'Final Check' is not")
    ViewerApp.quit(app)

    print("a pass and a merge step with no neuron left; 'Stop MATLAB' on the error card")
    folder, fake, app = open_review("ui_zero")
    fake.start()
    pump(lambda: app.mode == "pass")
    for _ in range(app.sess.K):
        akey("d")
    akey("e")
    app._card_choose("End the pass")
    for key in ("intermediate_update", "pre_video_merge"):
        at_ask(key)
        app._card_choose("Skip")
    ok = at_ask("another_video_pass")
    seq0 = app.req["seq"] - 1
    req0 = protocol.read_request(folder, seq0) or {}
    rep0 = sio.loadmat(str(protocol.rep_path(folder, seq0))) if protocol.rep_path(folder, seq0).is_file() else {}
    check(ok and req0.get("kind") == "pass" and req0.get("n") == 0 and "del_ids" in rep0
          and np.asarray(rep0["del_ids"]).size == 0 and np.asarray(rep0["motion_ids"]).size == 0
          and float(np.asarray(rep0["n_seen"]).ravel()[0]) == 0 and "split_ids" not in rep0,
          f"a pass with zero neurons (request {seq0}) is answered at once with an empty reply; "
          f"the engine's next question comes up")
    check(any("no neuron left" in ln and "answered at once" in ln for ln in app._log_lines)
          and not any("WINDOW ERROR" in ln for ln in app._log_lines)
          and f"{seq0:04d} pass video: K 0, delete ids [], motion ids []" in app.report,
          "the text output says so, and there is no window error")
    app._card_choose("No, continue")
    at_ask("manual_merge")
    app._card_choose("Yes")
    ok = at_ask("final_check")
    seq0 = app.req["seq"] - 1
    req0 = protocol.read_request(folder, seq0) or {}
    rep0 = sio.loadmat(str(protocol.rep_path(folder, seq0))) if protocol.rep_path(folder, seq0).is_file() else {}
    check(ok and req0.get("kind") == "merge" and req0.get("n") == 0 and "n_groups" in rep0
          and float(np.asarray(rep0["n_groups"]).ravel()[0]) == 0
          and any("nothing to merge" in ln for ln in app._log_lines),
          f"a merge step with zero neurons (request {seq0}) is answered at once with no group")
    check(ok and not app.req.get("look") and app.look is None and app.card["aside"] is None
          and not protocol.state_path(folder, app.req["seq"]).exists(),
          "the Final Check question over an empty set comes without a final look")

    def ask_fails(req):
        raise ValueError("test: this question cannot be drawn")

    app._show_ask = ask_fails
    app._card_choose("Merge neurons")           # -> a merge step (none left), then a question
    check(pump(lambda: app.mode == "failed") and app.failed["req"]["kind"] == "ask"
          and app.seen_seq < app.failed["req"]["seq"] and "(a question)" in card_text()
          and "this question cannot be drawn" in card_text(),
          "a question that fails to show gets the same card; it is not marked as seen")
    app.quit()                                  # the window's close button, with the error card up
    check(app.card is not None and app.card["title"] == "MATLAB is still running",
          "(set-up) closing the window asks about MATLAB first")
    app._card_choose("Back")
    check(app.card is not None and app.card["buttons"] == ["Try again", "Stop MATLAB"],
          "Back on that card puts the error card up again")
    check(app._card_choose("Stop MATLAB") and pump(lambda: app.mode == "dead")
          and "stop requested by the window" in app.report
          and app.card is not None and app.card["title"] == "MATLAB has stopped",
          "Stop MATLAB asks the engine to stop; the window then says that it has stopped")
    fake.join(timeout=10)
    check(fake.result is not None and fake.result["status"] == "aborted",
          "the stand-in engine was stopped by the window's request")
    ViewerApp.quit(app)

    print("a footprint an update changed is announced, with the deleted cell it now looks like")
    # What happened in the real pass of 2026-12-14: the reviewer deleted a cell, the next
    # update moved a kept neighbour onto its signal, and nothing said so.  Here the stand-in
    # engine's update does that on purpose (on_update): y gets the footprint of the deleted
    # x and a low similarity, z a low similarity only.
    folder, fake, app = open_review("ui_notice")
    hook = {"on": False, "x": None}

    def reshape(eng):
        if not hook["on"]:
            return
        hook["on"] = False
        ids = [int(i) for i in eng.ids]
        eng.A[:, ids.index(hook["y"])] = hook["col_x"]
        eng.sim[ids.index(hook["y"])] = 0.05
        eng.sim[ids.index(hook["z"])] = 0.30

    fake.on_update = reshape
    fake.start()
    pump(lambda: app.mode == "pass")
    ids1 = [int(i) for i in app.sess.ids]
    hook["x"], hook["y"], hook["z"] = ids1
    hook["col_x"] = app.state["A"][:, 0].toarray().ravel().copy()
    nx, ny, nz = (app._number_of(i) for i in ids1)
    check(app.reshaped == {} and "CHANGED" not in app.var_banner.get()
          and not any("CHANGED" in ln for ln in app._log_lines),
          "(set-up) the first pass has nothing to announce")
    app.goto(0)
    akey("d")
    akey("e")
    app._card_choose("End the pass")
    at_ask("intermediate_update")
    hook["on"] = True
    app._card_choose("Yes")
    at_ask("pre_video_merge")
    app._card_choose("Yes")
    check(pump(lambda: app.mode == "merge") and sorted(app.reshaped) == [0, 1],
          f"the merge step that follows the update knows both changed cells ({app.reshaped})")
    want_y = (f"#{ny}: similarity 0.05 -- it now looks like #{nx}, which you deleted in the "
              f"footprint pass (footprint match 1.00)")
    want_z = f"#{nz}: similarity 0.30"
    tail = app._log_lines[-3:]
    check(len(tail) == 3 and "CHANGED 2 footprint(s)" in tail[0] and tail[1].strip() == want_y
          and tail[2].strip() == want_z,
          f"its last three lines of text are the notice: the count, then the cell that now looks "
          f"like the deleted one, then the other, which looks like none: {tail[1:]}")
    akey("e")
    app._card_choose("Finish without merging")
    check(pump(lambda: app.mode == "pass") and app.req.get("view") == "video"
          and sorted(app.reshaped) == [0, 1],
          "a merge step does not use the notice up: the video pass that follows has it too")
    tail = app._log_lines[-3:]
    check("2 footprint(s) CHANGED" in app.var_banner.get() and "CHANGED 2 footprint(s)" in tail[0]
          and tail[1].strip() == want_y and tail[2].strip() == want_z,
          "the pass opens with the notice as the last lines of text, and its banner counts them")
    ky = [int(i) for i in app.sess.ids].index(hook["y"])
    kz = [int(i) for i in app.sess.ids].index(hook["z"])
    app.goto(kz)
    line_z = app.last_msg
    app.goto(ky)
    check(app.last_msg == "CHANGED BY AN UPDATE -- " + want_y
          and line_z == "CHANGED BY AN UPDATE -- " + want_z,
          "arriving at a changed cell says it again, with the deleted cell it looks like")
    akey("e")
    app._card_choose("End the pass")
    at_ask("another_video_pass")
    app._card_choose("Yes, go again")
    check(pump(lambda: app.mode == "pass" and app.seen_seq > 5) and app.reshaped == {}
          and "CHANGED" not in app.var_banner.get()
          and float(np.asarray(protocol.load_state(folder, app.req["seq"])["sim"]).min()) == 1.0,
          "once the reviewer has gone through the set in a pass, the next pass has no notice")
    gone = protocol.deleted_before(folder, app.req["seq"])
    check([g["id"] for g in gone] == [hook["x"]] and gone[0]["view"] == "footprint"
          and not gone[0]["motion"]
          and np.array_equal(gone[0]["A"].toarray().ravel(), hook["col_x"]),
          "the deleted cell is read back from the pass that deleted it, as it was shown there")
    app.quit()
    app._card_choose("Stop MATLAB and close")
    fake.join(timeout=10)

    print("a kept cell that takes over a deleted one is named even when its own similarity stays high")
    # Second real pass, 2026-12-16: #135 took over the motion-deleted #205 while its
    # similarity to itself stayed at 0.81, above the notice's 0.60, and nothing was said.
    # Here the update gives y the footprint of the deleted x with similarity 0.81, and z
    # the same similarity with its footprint untouched.
    from review_ui.review_app import TAKEN_MARGIN, WEAK_SIM
    folder, fake, app = open_review("ui_taken")
    hook = {"on": False}

    def take_over(eng):
        if not hook["on"]:
            return
        hook["on"] = False
        ids = [int(i) for i in eng.ids]
        eng.A[:, ids.index(hook["y"])] = hook["col_x"]
        eng.sim[ids.index(hook["y"])] = 0.81
        eng.sim[ids.index(hook["z"])] = 0.81

    fake.on_update = take_over
    fake.start()
    pump(lambda: app.mode == "pass")
    ids1 = [int(i) for i in app.sess.ids]
    hook["x"], hook["y"], hook["z"] = ids1
    hook["col_x"] = app.state["A"][:, 0].toarray().ravel().copy()
    nx, ny, nz = (app._number_of(i) for i in ids1)
    app.goto(0)
    akey("m")
    akey("e")
    app._card_choose("End the pass")
    at_ask("intermediate_update")
    hook["on"] = True
    app._card_choose("Yes")
    at_ask("pre_video_merge")
    app._card_choose("Skip")
    ok = pump(lambda: app.mode == "pass" and app.req.get("view") == "video")
    ky = [int(i) for i in app.sess.ids].index(hook["y"])
    e = app.reshaped.get(ky, {})
    check(ok and 0.81 >= WEAK_SIM and sorted(app.reshaped) == [ky] and e.get("taken")
          and e["like"]["number"] == nx and e["like"]["cos"] > 0.999
          and e["own"] is not None and e["like"]["cos"] - e["own"] >= TAKEN_MARGIN,
          f"the cell that took over the deleted one is named although its similarity (0.81) is "
          f"above the notice's {WEAK_SIM}; the other cell at 0.81, which looks like no deleted "
          f"cell, is not ({sorted(app.reshaped)})")
    want = (f"#{ny}: similarity 0.81 -- it now looks MORE like #{nx}, which you motion-deleted in "
            f"the footprint pass (footprint match 1.00), than like itself as you last saw it "
            f"({e.get('own', 0) or 0:.2f})")
    tail = app._log_lines[-2:]
    check(len(tail) == 2 and "CHANGED 1 footprint(s)" in tail[0]
          and "or now more like a cell you deleted than like itself" in tail[0]
          and tail[1].strip() == want and "1 footprint(s) CHANGED" in app.var_banner.get(),
          f"the notice says which deleted cell it now looks more like than itself: {tail[1].strip()}")
    akey("e")
    app._card_choose("End the pass")
    at_ask("another_video_pass")
    app._card_choose("Yes, go again")
    check(pump(lambda: app.mode == "pass" and app.seen_seq > 4) and app.reshaped == {},
          "once the reviewer has gone through the set in a pass, it is not named again")
    app.quit()
    app._card_choose("Stop MATLAB and close")
    fake.join(timeout=10)

    print("the final look: the set 'Save now' saves is shown with the Final Check question")
    # 'Save now' writes the set as it is when the question comes up, and that set comes out
    # of an update.  Here the update before the question moves y onto the deleted x.
    from review_ui.review_app import APPLY_BUTTON, LOOK_BUTTON, LOOK_NO_EDIT
    folder, fake, app = open_review("ui_look")
    hook = {"on": False}

    def reshape_once(eng):
        if not hook["on"]:
            return
        hook["on"] = False
        ids = [int(i) for i in eng.ids]
        eng.A[:, ids.index(hook["y"])] = hook["col_x"]
        eng.sim[ids.index(hook["y"])] = 0.05

    fake.on_update = reshape_once
    loads = []
    real_load = app._load_request_set

    def counting_load(req):
        loads.append(req["seq"])
        return real_load(req)

    def to_final_check():
        """From the first pass (open) to the first Final Check question, with
        no delete in the video pass and 'Skip' at every other question."""
        akey("e")
        app._card_choose("End the pass")
        for key in ("intermediate_update", "pre_video_merge"):
            at_ask(key)
            app._card_choose("Skip")
        pump(lambda: app.mode == "pass" and app.req.get("view") == "video")
        akey("e")
        app._card_choose("End the pass")
        at_ask("another_video_pass")
        app._card_choose("No, continue")
        at_ask("manual_merge")
        hook["on"] = True                       # the update before the Final Check reshapes y
        app._card_choose("Skip")
        return at_ask("final_check")

    app._load_request_set = counting_load
    fake.start()
    pump(lambda: app.mode == "pass")
    ids1 = [int(i) for i in app.sess.ids]
    hook["x"], hook["y"] = ids1[0], ids1[2]     # y is the LAST cell, so not where a set opens anyway
    hook["col_x"] = app.state["A"][:, 0].toarray().ravel().copy()
    nx, ny = app._number_of(hook["x"]), app._number_of(hook["y"])
    app.goto(0)
    akey("d")
    ok = to_final_check()
    req, seq = app.req, app.req["seq"]
    st = protocol.load_state(folder, seq) if protocol.state_path(folder, seq).is_file() else None
    ky = [int(i) for i in app.sess.ids].index(hook["y"])
    check(ok and ky == 1 and req.get("look") is True and req.get("n") == 2 and st is not None
          and [int(i) for i in st["ids"]] == [int(i) for i in fake.ids]
          and np.array_equal(st["A"].toarray(), fake.A),
          "the Final Check question comes with the engine's set as it is now: 2 neurons, its "
          "ids, its footprints")
    c = app.card
    check(app.mode == "ask" and c["mouse_only"]
          and card_buttons() == ["Delete neurons", "Merge neurons", "Save now"]
          and c["aside"][0] == LOOK_BUTTON and app.look == {"seq": seq, "K": 2, "first": ky}
          and app.sess.K == 2 and app.pos == ky and loads[-1] == seq,
          "the card keeps the script's three buttons; the set is loaded behind it and stands "
          "on the cell the update changed")
    check("CHANGED 1 of these 2" in c["note"] and f"#{ny}" in c["note"]
          and "FINAL CHECK" in app.var_banner.get()
          and any("CHANGED 1 footprint(s)" in ln for ln in app._log_lines)
          and f"it now looks like #{nx}" in app._log_lines[-1],
          "the card and the text name the changed cell, the text also the deleted cell it now "
          "looks like")
    marks0 = app.m.marks.copy()
    for ch in "dkmstu":
        akey(ch)
    check(app.card is c and np.array_equal(app.m.marks, marks0) and app.draw is None
          and not protocol.rep_path(folder, seq).exists(),
          "with the card up, no key marks anything or answers it")
    check(app._card_aside() and app.mode == "look" and app.card is None
          and app.var_banner.get().startswith("FINAL LOOK")
          and app.last_msg.startswith("CHANGED BY AN UPDATE -- ")
          and app.var_pos.get().startswith("final look") and "nothing marked" in app.var_counts.get(),
          f"'{LOOK_BUTTON}' puts the card aside: banner and side panel say it is the final "
          f"look, the text says the cell shown was changed")
    said = []
    for ch in "stT":
        akey(ch)
        said.append(app.last_msg == LOOK_NO_EDIT)
    check(all(said) and not app.m.edits and app.draw is None and np.array_equal(app.m.marks, marks0),
          "in the look a split or a trim is not offered: the text says where it is made")
    # marking in the look (2026-12-16): k / d / m and u work, the marks are journalled under
    # the question's number, and nothing goes to the engine until the question is answered
    app.goto(ky)
    akey("m")
    lj = protocol.Journal(folder, seq).replay()
    check(int(app.m.marks[ky]) == D.MOTION and lj == {hook["y"]: "motion"}
          and "marked here: delete 1  (1 as motion)" in app.var_counts.get()
          and app.mode == "look" and not protocol.rep_path(folder, seq).exists(),
          "m marks the cell in the look; the mark is journalled, the side panel counts it, "
          "nothing has gone to the engine")
    akey("e")
    c2 = app.card
    check(app.mode == "ask" and c2 is not None and c2["disabled"] == {"Merge neurons", "Save now"}
          and "You marked 1 cell(s)" in c2["note"] and f"#{ny}" in c2["note"]
          and not app._card_choose("Save now") and not app._card_choose("Merge neurons")
          and app.card is c2 and not protocol.rep_path(folder, seq).exists(),
          f"with a mark pending the question offers '{APPLY_BUTTON}' only: 'Save now' and "
          f"'Merge neurons' are off, and a click on them answers nothing")
    app._card_aside()
    akey("u")
    check(np.array_equal(app.m.marks, marks0) and protocol.Journal(folder, seq).replay()
          == {hook["y"]: "undecided"} and "nothing marked" in app.var_counts.get(),
          "u takes the mark back, in the journal too")
    app.goto(ky)
    app.mark(D.DELETE)                          # the side panel's delete button
    akey("k")                                   # ... and k on a cell keeps it after all
    app.goto(ky)
    akey("k")
    check(int(app.m.marks[ky]) == D.KEEP and app._look_marks() == ([], []),
          "the side panel's buttons mark as well; k on the cell takes a delete back")
    akey("u")
    akey("u")
    akey("u")
    app.goto(ky)
    pos0 = app.pos
    akey("Return" if pos0 == 0 else "b")
    moved = app.pos != pos0
    akey("b" if pos0 == 0 else "Return")
    check(moved and app.pos == pos0 and app.mode == "look",
          "the keys that only look still work: next and back")
    akey("e")
    check(app.mode == "ask" and app.card is not None
          and card_buttons() == ["Delete neurons", "Merge neurons", "Save now"]
          and loads.count(seq) == 1 and app.look["seq"] == seq,
          "e brings the Final Check question back; the set is not loaded a second time")
    app.quit()                                  # the close button, with the question up
    app._card_choose("Back")
    check(app.mode == "ask" and app.card is not None and app.card["aside"] is not None
          and app.card["title"] == "Final Check" and loads.count(seq) == 1,
          "Back on the 'MATLAB is still running' card puts the question back, with its look")
    app._card_choose("Delete neurons")
    check(pump(lambda: app.mode == "pass") and app.look is None
          and [int(i) for i in app.sess.ids] == [int(i) for i in st["ids"]]
          and sorted(app.reshaped) == [ky],
          "'Delete neurons' opens a pass on that same set, and the pass still has the notice: "
          "a look does not count as going through the set")
    akey("e")
    app._card_choose("End the pass")
    at_ask("video_after_delete")
    app._card_choose("Skip")
    ok = at_ask("final_check")
    seq2 = app.req["seq"]
    check(ok and seq2 > seq and app.look == {"seq": seq2, "K": 2, "first": 0}
          and app.reshaped == {} and "exactly as 'Save now' would save" in app.card["note"]
          and "CHANGED" not in app.card["note"],
          "after that pass the next Final Check has a look with nothing to flag")
    ids_look = [int(i) for i in app.sess.ids]
    check(app._card_choose("Save now") and pump(lambda: app.mode == "done"),
          "(set-up) Save now ends the review")
    fake.join(timeout=10)
    check(fake.result is not None and fake.result["status"] == "done"
          and fake.result["kept_ids"] == ids_look
          and f"{seq:04d} look: K 2, changed by an update [{ny}]" in app.report
          and f"{seq2:04d} look: K 2, changed by an update []" in app.report,
          "what the engine saves is the set the last look showed, in its order; the report "
          "lists both looks")
    ViewerApp.quit(app)

    print("cells marked in the final look are deleted without a second pass over the set")
    # Second real pass, 2026-12-16: in the look Julian pressed a mark key; to delete that one
    # cell he had to open a pass over all 53 neurons.  Now the marks made in the look go with
    # 'Delete neurons', and the window answers the pass that follows by itself.
    folder, fake, app = open_review("ui_lookmark")
    fake.on_update = None
    fake.start()
    pump(lambda: app.mode == "pass")
    ok = to_final_check()                       # no delete so far: the three cells are all there
    seq = app.req["seq"]
    ids3 = [int(i) for i in app.sess.ids]
    check(ok and app.sess.K == 3 and app.card["disabled"] == set(),
          "(set-up) the Final Check question over three cells, every button on")
    app._card_aside()
    app.goto(0)
    akey("d")
    app.goto(2)
    akey("m")
    check(app._look_marks() == ([ids3[0], ids3[2]], [ids3[2]]) and app.last_msg.startswith(
          "that was the last neuron of the set"),
          "two cells marked in the look, one as motion; after the last one the text says how "
          "to get back to the question")
    akey("e")
    check(app.card["disabled"] == {"Merge neurons", "Save now"}
          and "You marked 2 cell(s)" in app.card["note"] and "(1 as motion)" in app.card["note"],
          "(set-up) the question names the two marks and offers 'Delete neurons' only")
    modes = []
    real_start = app._start_pass

    def watching_start(req):
        real_start(req)
        modes.append(app.mode)

    app._start_pass = watching_start
    check(app._card_choose(APPLY_BUTTON) and at_ask("video_after_delete"),
          f"'{APPLY_BUTTON}' is answered, and the next thing on screen is MATLAB's next "
          f"question: no pass was shown in between")
    rep = sio.loadmat(str(protocol.rep_path(folder, seq + 1)))
    preq = protocol.read_request(folder, seq + 1)
    pj = protocol.Journal(folder, seq + 1).read()
    check(preq["kind"] == "pass" and preq["view"] == "footprint" and modes == ["waiting"]
          and sorted(int(i) for i in np.asarray(rep["del_ids"]).ravel()) == sorted([ids3[0], ids3[2]])
          and [int(i) for i in np.asarray(rep["motion_ids"]).ravel()] == [ids3[2]]
          and "split_ids" not in rep,
          "the footprint pass MATLAB opened was answered by the window itself with exactly "
          "the two marks, one of them as motion")
    check(len(pj) == 2 and all(r.get("source") == f"final look, request {seq}" for r in pj)
          and f"{seq:04d} look: marked delete ids {sorted([ids3[0], ids3[2]])}, motion ids "
              f"[{ids3[2]}] -> pass {seq + 1} answered at once" in app.report
          and any(ln.startswith(f"{seq + 1:04d} pass footprint: K 3, delete ids") for ln in app.report),
          "the pass's journal says where its marks came from, and the report has both lines")
    app._card_choose("Skip")
    ok = at_ask("final_check")
    check(ok and app.sess.K == 1 and [int(i) for i in app.sess.ids] == [ids3[1]]
          and app.card["disabled"] == set() and app._look_marks() == ([], []),
          "the next Final Check shows the one cell that is left, with every button on again")
    check(app._card_choose("Save now") and pump(lambda: app.mode == "done"), "(set-up) Save now")
    fake.join(timeout=10)
    check(fake.result is not None and fake.result["status"] == "done"
          and fake.result["kept_ids"] == [ids3[1]] and fake.result["motion_ids"] == [ids3[2]],
          "the engine ends with that one cell, and the motion delete is on its record")
    # which pass takes the marks over: only the footprint pass that follows that question,
    # of the same engine, over the very set the look showed
    tok = protocol.current_token(folder)
    same = Ev(ids=np.asarray(ids3))
    nxt = {"seq": seq + 1, "view": "footprint", "token": tok}
    check(app._carried_marks(nxt, same) == {ids3[0]: "delete", ids3[2]: "motion"},
          "the marks are read back from the files of the question (reply, journal, set)")
    check(app._carried_marks(nxt, Ev(ids=np.asarray(ids3[:2]))) == {}
          and "NOT applied by themselves" in app.last_msg,
          "a pass over another set than the look showed does not take them, and a line says so")
    check(app._carried_marks(dict(nxt, view="video"), same) == {}
          and app._carried_marks(dict(nxt, token="another engine"), same) == {}
          and app._carried_marks(dict(nxt, seq=seq + 3), same) == {},
          "nor does a video pass, a pass of another engine, or a pass that does not follow "
          "that question")
    ViewerApp.quit(app)
    # a 'Delete neurons' with nothing marked opens the pass as before
    folder, fake, app = open_review("ui_lookmark2")
    fake.on_update = None
    fake.start()
    pump(lambda: app.mode == "pass")
    to_final_check()
    app._card_aside()
    akey("d")
    akey("u")                                   # marked and taken back: nothing is pending
    akey("e")
    app._card_choose(APPLY_BUTTON)
    check(pump(lambda: app.mode == "pass") and app.req.get("view") == "footprint"
          and not app.m.marks.any() and app.card is None,
          "with every mark taken back, 'Delete neurons' opens its pass as before, nothing marked")
    app.quit()
    app._card_choose("Stop MATLAB and close")
    fake.join(timeout=10)

    print("a final look that cannot be shown does not keep the review from being saved")
    folder, fake, app = open_review("ui_look_fail")
    real_load = app._load_request_set

    def look_fails(req):
        if req.get("kind") == "ask":
            raise RuntimeError("test: the look's state file could not be read")
        return real_load(req)

    app._load_request_set = look_fails
    fake.on_update = None
    fake.start()
    pump(lambda: app.mode == "pass")
    ok = to_final_check()
    check(ok and app.mode == "ask" and app.failed is None and app.look is None
          and app.card["aside"] is None and "could not show the set" in app.card["note"]
          and card_buttons() == ["Delete neurons", "Merge neurons", "Save now"]
          and any("WINDOW ERROR: the set for the final look" in ln for ln in app._log_lines)
          and any(ln.startswith("ERROR (final look)") for ln in app.report),
          "the question is asked without the look; the card and the text say why, and it is "
          "not the error card")
    check(app._card_choose("Save now") and pump(lambda: app.mode == "done"),
          "and Save now still saves")
    fake.join(timeout=10)
    ViewerApp.quit(app)

    print("'Cancel' on 'Existing review found' ends without an error card")
    # MATLAB stops with an error there on purpose (the script's own way out); the window
    # used to say "MATLAB stopped before the review was saved", for a review that is saved.
    def existing_review_window(name):
        """A window whose engine (stood in for by a switch) asks 'Existing
        review found' as its first request, as CNMFe_final_save.m does."""
        f, _eng, win = open_review(name)
        engine_on = {"alive": True}
        win.engine_alive = lambda: engine_on["alive"]
        protocol.atomic_write_text(protocol.req_path(f, 1), json.dumps(
            {"seq": 1, "kind": "ask", "key": "existing_review", "title": "Existing review found",
             "text": "x", "buttons": ["Overwrite", "Cancel"], "default": "Cancel",
             "token": protocol.current_token(f)}))
        return win, engine_on

    app, engine_on = existing_review_window("ui_cancel")
    check(at_ask("existing_review") and app.card["mouse_only"], "(set-up) the question is up")
    app._card_choose("Cancel")
    app.quit()                                  # the close button while MATLAB is still on its way out
    check(app.closing and app.card is None
          and any("left untouched" in ln for ln in app.report),
          "closing the window right after 'Cancel' closes it: no 'Stop MATLAB too?' card")
    app, engine_on = existing_review_window("ui_cancel2")
    at_ask("existing_review")
    app._card_choose("Cancel")
    engine_on["alive"] = False
    check(pump(lambda: app.mode == "dead") and app.card is not None
          and app.card["title"] == "Cancelled -- nothing was changed"
          and "left exactly as it is" in card_text() and "before the review was saved" not in card_text()
          and "cancelled" in app.var_banner.get()
          and any("left untouched" in ln for ln in app.report)
          and not any("stopped before the review was saved" in ln for ln in app.report),
          "when MATLAB has ended, the card says that nothing was changed, not that MATLAB "
          "stopped before the review was saved")
    ViewerApp.quit(app)
    app, engine_on = existing_review_window("ui_overwrite")
    at_ask("existing_review")
    app._card_choose("Overwrite")
    engine_on["alive"] = False
    check(pump(lambda: app.mode == "dead") and app.card["title"] == "MATLAB has stopped",
          "an engine that ends after 'Overwrite' still gets the plain 'MATLAB has stopped' card")
    ViewerApp.quit(app)

    print("on autopilot a request that fails to show still ends the run with exit code 1")
    folder, fake, app = open_review("ui_auto", autopilot={"answers": [], "passes": []})

    def load_fails(req):
        raise RuntimeError("test: no state")

    app._load_request_set = load_fails
    fake.start()
    app.run()
    check(app.exit_code == 1 and any(ln.startswith("ERROR") for ln in app.report)
          and app.failed is None and app.seen_seq == 0
          and not protocol.rep_path(folder, 1).exists(),
          "exit code 1, the error in the report, no card and no reply: as before the fix")
    E.stop(folder=folder)
    fake.join(timeout=10)

print(f"\nRESULT: {'ALL PASS' if not fails else str(len(fails)) + ' FAILURE(S)'}")
sys.exit(1 if fails else 0)
