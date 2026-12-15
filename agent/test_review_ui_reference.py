"""
Tests for the statistics reference of the review window:
  agent/review_ui/reference.py        ranges, marks, explanations
  agent/review_ui/model.py            stats_rows (the panel's lines)
  agent/review_stats_reference.py     the measurement on labelled sessions

Everything runs on a synthetic data root in a temp folder; the real data root
is never opened.

Run:  <PYTHON_EXE> agent/test_review_ui_reference.py
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import scipy.io as sio

AGENT = Path(__file__).resolve().parent
sys.path.insert(0, str(AGENT))

import review_stats_reference as B  # noqa: E402
from review_ui import reference as R, synth  # noqa: E402
from review_ui.model import ReviewModel  # noqa: E402
from review_ui.movie import Movie, compute_movie_stats  # noqa: E402
from review_ui.session_files import load_session  # noqa: E402

fails = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        fails.append(msg)


def entry(keep, delete, below=0.0, above=0.0, auc=0.5):
    def grp(v):
        return {"n": 100, "p5": v[0], "p25": v[0], "p50": v[1], "p75": v[2], "p95": v[2]}
    return {"keep": grp(keep), "delete": grp(delete), "auc_keep_over_delete": auc,
            "delete_below_keep_p5": below, "delete_above_keep_p95": above,
            "kept_share_below_keep_p5": 0.04, "kept_share_above_keep_p95": 0.10}


print("reference: ranges and marks")
js = {"schema": 1, "area": "TEST", "made": "2026-01-01 00:00:00", "n_sessions": 3,
      "n_candidates": 400, "groups": {"keep": 100, "delete": 280, "motion": 5, "duplicate": 15},
      "stats": {
          "ev_per_1000": entry((0.5, 1.0, 4.0), (0.0, 0.1, 3.0), below=0.50, above=0.02, auc=0.80),
          "top_share": entry((0.15, 0.30, 0.40), (0.20, 0.50, 1.0), below=0.01, above=0.35, auc=0.30),
          "z_median": entry((5.2, 5.8, 7.0), (5.1, 5.7, 7.4), below=0.19, above=0.07, auc=0.52),
          "dff_peak": entry((0.08, 0.12, 0.21), (0.06, 0.09, 0.16), below=0.30, above=0.0, auc=0.70),
          "sigma": {"keep": {"n": 0}, "delete": {"n": 0}},
      }}
ref = R.Reference(js)
check(ref.kept_range("ev_per_1000") == (0.5, 4.0), "kept range = 5th to 95th percentile of the kept group")
check(ref.kept_range("sigma") is None and ref.kept_range("nope") is None,
      "a statistic without measured percentiles has no range")
check(ref.telling("ev_per_1000") == (True, False) and ref.telling("top_share") == (False, True),
      "a side is marked only where deleted candidates are at least 4x as common as kept ones")
check(ref.telling("z_median") == (False, False),
      "19 of 100 deleted below the range (under 4 x 5) marks nothing")
check(ref.flag("ev_per_1000", 0.2) == "LOW" and ref.flag("ev_per_1000", 9.0) == ""
      and ref.flag("ev_per_1000", 1.0) == "", "LOW below the range; nothing above it on an unmarked side")
check(ref.flag("top_share", 0.9) == "HIGH" and ref.flag("top_share", 0.05) == "",
      "HIGH above the range; nothing below it on an unmarked side")
check(ref.flag("ev_per_1000", float("nan")) == "" and ref.flag("sigma", 1.0) == ""
      and ref.flag("z_median", 1.0) == "", "no mark for a missing value or an unmarked statistic")
check(ref.flag("ev_per_1000", 0.5) == "" and ref.flag("top_share", 0.40) == "",
      "a value exactly on the end of the range is inside it")
check(ref.range_text("ev_per_1000") == "[0.50 to 4]", f"range text: {ref.range_text('ev_per_1000')}")
check(R._num(1.0832) == "1.08" and R._num(10.44) == "10.4" and R._num(984.3) == "984"
      and R._num(-0.0485) == "-0.05" and R._num(10.0) == "10",
      "numbers are printed with three significant digits at most")
check(ref.range_text("dff_peak") == "[8 to 21]" and ref.range_text("top_share") == "[15 to 40]",
      "ranges are printed in the panel's units (dF/F and shares in percent)")
ln = ref.lines("ev_per_1000")
check(any("deleted outside it: 50 in 100 below, 2 above" in s for s in ln)
      and any("kept one is higher in 80 of 100 kept-deleted pairs" in s for s in ln), f"measured lines: {ln}")
check(any("of all candidates below it, 4 in 100 were kept" in s for s in ln)
      and not any("candidates above it" in s for s in ln),
      "a marked side also says how many of the candidates there were kept; an unmarked side does not")
check(any("kept one is lower in 70 of 100 kept-deleted pairs" in s for s in ref.lines("top_share")),
      "a statistic that is lower in kept cells is worded that way")
check(any("neither group is higher on average (52 of 100 pairs)" in s for s in ref.lines("z_median")),
      "52 of 100 pairs is reported as no separation")
about = "\n".join(ref.about())
check("3 labelled TEST sessions" in about and "100 kept" in about and "280 deleted" in about
      and "25 in 100 of all of" in about and "not a verdict" in about, "the closing block names the source, the counts and what a mark is not")
check("Marks per candidate" not in about, "no sentence about marks when the file has no count of them")
jm = dict(js, marks={"flag_ratio": R.FLAG_RATIO, "tail": R.TAIL, "statistics": ["ev_per_1000"],
                     "by_group": {"keep": {"n": 100, "0": 0.74, "1": 0.12, "2": 0.06, "3+": 0.08},
                                  "delete": {"n": 280, "0": 0.17, "1": 0.13, "2": 0.12, "3+": 0.58}},
                     "by_marks": {"0": {"n": 120, "kept": 0.47}, "1": {"n": 50, "kept": 0.21},
                                  "2": {"n": 40, "kept": 0.13}, "3+": {"n": 190, "kept": 0.04}}})
am = " ".join(line.strip() for line in R.Reference(jm).about())
check("of the kept, 74 in 100 carry none and 8 in 100 carry three or more" in am
      and "no mark, 47 in 100 were kept; with three or more, 4 in 100" in am
      and "no mark is not by itself a reason to keep" in am, "the closing block reports the marks per candidate")
stale = dict(jm, marks=dict(jm["marks"], flag_ratio=R.FLAG_RATIO + 1))
check("Marks per candidate" not in "\n".join(R.Reference(stale).about()),
      "a count of marks made with another rule is not shown")
bad = dict(js, schema=99)
try:
    R.Reference(bad)
    check(False, "a reference of another schema is refused")
except ValueError:
    check(True, "a reference of another schema is refused")

with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    print("reference: files")
    rd = td / "refs"
    rd.mkdir()
    (rd / "TEST.json").write_text(json.dumps(js), encoding="ascii")
    (rd / "BROKEN.json").write_text("{not json", encoding="ascii")
    check(R.load("TEST", rd).area == "TEST" and R.load("NONE", rd) is None
          and R.load("BROKEN", rd) is None and R.load(None, rd) is None,
          "load: the area's file, or None when absent or unreadable")
    check(R.area_of(td / "x" / "y" / "z", "TEST") == "TEST" and R.area_of(td / "x" / "y" / "z") is None,
          "area: the override, else none for a folder that is not under an area with a file")

    print("panel lines")
    cells = [{"r": 30, "c": 40, "onsets": list(range(60, 1100, 110)), "amp": 5.0},
             {"r": 32, "c": 45, "onsets": list(range(100, 1100, 190)), "amp": 4.0},
             {"r": 90, "c": 120, "onsets": [40, 45, 50, 330], "amp": 6.0},
             {"r": 70, "c": 30, "onsets": [], "amp": 0.0},
             {"r": 110, "c": 60, "onsets": [500, 800], "amp": 7.0}]
    root = td / "data"
    task = root / "AREA1" / "task1"
    task.mkdir(parents=True)
    sd, truth = synth.make_session(task, d1=128, d2=160, T=1200, cells=cells, auto_rejected=(3,))
    sess = load_session(sd)
    mv = Movie(sd)
    ms = compute_movie_stats(mv, n_pairs=150)
    model = ReviewModel(sess)
    model.attach_movie_stats(ms)
    for k in range(sess.K):
        model.store_eta(model.compute_eta(k, mv, ms))
    mv.close()
    plain = model.stats_rows(0)
    check(model.stats_text(0) == "\n".join(t for t, _ in plain) and not any("[" in t and " to " in t for t, _ in plain),
          "without a reference the panel has no ranges, and stats_text is the same lines")
    check(all(tag in ("", "head") for _, tag in plain), "without a reference nothing is marked")
    with_ref = model.stats_rows(2, ref=ref)        # the early-burst cell: half its events in one block
    line = [t for t, tag in with_ref if "busiest block" in t]
    tag = [tag for t, tag in with_ref if "busiest block" in t]
    check(len(line) == 1 and "[15 to 40]" in line[0] and line[0].rstrip().endswith("HIGH") and tag == ["warn"],
          f"with a reference: range and mark on the line -- {line[0].strip() if line else ''}")
    quiet = model.stats_rows(0, ref=ref)
    q = [(t, tag) for t, tag in quiet if "per 1000 fr" in t]
    check(len(q) == 1 and "[0.50 to 4]" in q[0][0] and q[0][1] == "" and "LOW" not in q[0][0]
          and "HIGH" not in q[0][0], f"a value inside the range is not marked -- {q[0][0].strip()}")
    check(not any("[" in t for t, _ in quiet if "trace sigma" in t),
          "a statistic without a measured range gets none")
    longest = max(len(t) for k in range(sess.K) for t, _ in model.stats_rows(k, ref=ref, explain=True))
    check(longest <= 58, f"no line is wider than the panel (58 characters): longest {longest}")
    full = model.stats_rows(2, ref=ref, explain=True)
    text = "\n".join(t for t, _ in full)
    check(all(ord(ch) < 128 for ch in text), "explanations and measured lines are ASCII")
    check(sum(1 for _, tag in full if tag == "note") > 40 and sum(1 for _, tag in full if tag == "ref") >= 8,
          "explain mode adds the meaning under each number and the measured lines where there are any")
    check("ACORN's own" in text and "by chance" in text and "REFERENCE" in text and "not a verdict" in text,
          "it says whose detector the events are, how to read the whole-field share, and what a mark is")
    no_ref = "\n".join(t for t, _ in model.stats_rows(2, explain=True))
    check("None for this session's area" in no_ref, "explain mode without a reference says there is none")
    shown = set()
    for k in range(sess.K):
        for t, _ in model.stats_rows(k, explain=True):
            shown.add(t.strip())
    missing = [key for key, txt in R.EXPLAIN.items() if R.wrap(txt)[0].strip() not in shown
               and R.wrap(txt, "")[0].strip() not in shown and R.wrap(txt, "  ")[0].strip() not in shown]
    check(missing == [], f"every explanation is shown somewhere in the panel (unused: {missing})")

    print("measurement on labelled sessions (synthetic data root)")
    check(abs(B.auc([3, 4, 5], [1, 2]) - 1.0) < 1e-12 and abs(B.auc([1, 2], [1, 2]) - 0.5) < 1e-12
          and abs(B.auc([1, 3], [2, 2]) - 0.5) < 1e-12 and np.isnan(B.auc([], [1])),
          "auc: 1 when every kept value is higher, 0.5 for the same values, nan for an empty group")
    # a labelled session = the candidate files moved into .pre_ingest + labels.mat
    pre = sd / ".pre_ingest"
    pre.mkdir()
    for name in ("C_raw.txt", "C.txt", "S.txt", "spatial_footprints.mat"):
        shutil.copy2(sd / name, pre / name)
    sio.savemat(str(sd / "labels.mat"), {"labels": np.array([1, 0, 0, 1]),
                                         "motion_delete": np.array([0, 0, 1, 0])})
    st = (sd / "labels.mat").stat()
    (sd / "review_duplicates.json").write_text(json.dumps({
        "n_candidates": 5, "status": "ok", "labels_sig": [int(st.st_size), int(st.st_mtime_ns)],
        "duplicate_candidate_indices": [1]}), encoding="ascii")
    (sd / "labels_provenance.txt").write_text("reviewer: Tester\n", encoding="ascii")
    s2, lab, mot = B.load_candidates(sd)
    check(s2.K == 4 and s2.cand_no.tolist() == [1, 2, 3, 5] and lab.tolist() == [1, 0, 0, 1]
          and mot.tolist() == [0, 0, 1, 0], "candidates come from the snapshot, in the order of labels.mat")
    t = B.session_table(sd, use_movie=True)
    check(t["group"].tolist() == ["keep", "duplicate", "motion", "keep"],
          f"groups: keep, second copy of a kept cell, motion, keep -- {t['group'].tolist()}")
    check(t["movie"] is None and np.isfinite(t["eta_r"]).sum() >= 3,
          "the movie statistics are measured when the movie is there")
    check(np.allclose(t["ev_per_1000"], model.tab["ev_per_1000"]) and np.allclose(
        t["occupancy"], model.tab["occupancy"]), "the numbers are the window's own (same code, same values)")
    # an unlabelled session, one without a snapshot, and one whose labels do not fit
    for name in ("AVG5x-TSeries-010226-syn1-100um-3z-000", "AVG5x-TSeries-010326-syn1-100um-3z-000",
                 "AVG5x-TSeries-010426-syn1-100um-3z-000"):
        shutil.copytree(sd, task / name)
    (task / "AVG5x-TSeries-010226-syn1-100um-3z-000" / "labels.mat").unlink()
    shutil.rmtree(task / "AVG5x-TSeries-010326-syn1-100um-3z-000" / ".pre_ingest")
    sio.savemat(str(task / "AVG5x-TSeries-010426-syn1-100um-3z-000" / "labels.mat"),
                {"labels": np.array([1, 0, 0])})
    (task / ".hidden").mkdir()
    before = sorted((str(p.relative_to(root)), p.stat().st_size, p.stat().st_mtime_ns)
                    for p in root.rglob("*") if p.is_file())
    out = td / "out" / "AREA1.json"
    rc = B.main(["build", "--area", "AREA1", "--data-parent", str(root), "--out", str(out),
                 "--table", str(td / "out" / "AREA1.csv")])
    after = sorted((str(p.relative_to(root)), p.stat().st_size, p.stat().st_mtime_ns)
                   for p in root.rglob("*") if p.is_file())
    check(rc == 0 and before == after, "the build leaves the data root exactly as it was")
    made = json.loads(out.read_text(encoding="ascii"))
    check(made["n_session_folders"] == 4 and made["n_labelled"] == 3 and made["n_sessions"] == 1,
          f"4 folders, 3 labelled, 1 usable: {made['n_session_folders']}, {made['n_labelled']}, {made['n_sessions']}")
    check(made["skipped"] == [["AVG5x-TSeries-010426-syn1-100um-3z-000",
                               "labels.mat has 3 entries, the review set has 4"]],
          f"the session whose labels do not fit the review set is skipped and named: {made['skipped']}")
    check(made["groups"] == {"keep": 2, "delete": 0, "motion": 1, "duplicate": 1}
          and made["sessions"][0]["reviewer"] == "Tester", "group counts and the reviewer are recorded")
    check(made["stats"]["ev_per_1000"]["keep"]["n"] == 2 and "p50" in made["stats"]["ev_per_1000"]["keep"]
          and "auc_keep_over_delete" not in made["stats"]["ev_per_1000"],
          "percentiles per group; no separation figure when a group is empty")
    tabs = {"a": {key: np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 0.0, 0.5, 0.2, 20.0])
                  for key in B.KEYS}}
    tabs["a"]["group"] = np.array(["keep"] * 10 + ["delete"] * 2 + ["motion", "duplicate"], dtype=object)
    e = B.summarize(tabs)["wander"]
    check(e["keep"]["p5"] == 1.45 and e["delete_below_keep_p5"] == 1.0 and e["motion_below_keep_p5"] == 1.0
          and e["n_below_keep_p5"] == 4 and e["kept_share_below_keep_p5"] == 0.25
          and e["n_above_keep_p95"] == 2 and e["kept_share_above_keep_p95"] == 0.5
          and e["auc_keep_over_delete"] == 1.0,
          "summary by hand: both deletes and the motion tag lie below the kept range; of the 4 "
          "candidates below it 1 was kept, of the 2 above it 1 was kept")
    one = {key: B.summarize(tabs)[key] for key in B.KEYS}
    mk = B.count_marks(tabs, one)
    n_stats = len(B.KEYS)
    check(mk["statistics"] == list(B.KEYS) and mk["flag_ratio"] == R.FLAG_RATIO
          and mk["by_group"]["keep"] == {"n": 10, "0": 0.9, "1": 0.0, "2": 0.0, "3+": 0.1}
          and mk["by_group"]["delete"]["3+"] == 1.0 and mk["by_group"]["duplicate"]["0"] == 1.0
          and mk["by_marks"]["0"] == {"n": 10, "kept": 0.9} and mk["by_marks"]["3+"] == {"n": 4, "kept": 0.25},
          f"marks by hand ({n_stats} identical statistics; only the low end is marked, no delete lies "
          f"above): the lowest kept, both deletes and the motion tag carry {n_stats} marks, the "
          f"other 9 kept and the high duplicate none")
    r2 = R.Reference(made)
    check(r2.kept_range("ev_per_1000") is not None and r2.telling("ev_per_1000") == (False, False)
          and made["marks"]["statistics"] == [] and made["marks"]["by_group"]["keep"]["0"] == 1.0,
          "the window reads the file the build wrote (no deleted group here, so nothing is marked)")
    rows = (td / "out" / "AREA1.csv").read_text(encoding="ascii").splitlines()
    check(len(rows) == 5 and rows[0].startswith("session,candidate,group,ev_per_1000"),
          "the per-candidate table has one row per reviewed candidate")
    try:
        B.main(["build", "--area", "AREA1", "--data-parent", str(root), "--out",
                str(B.DATA_PARENT / "x.json")])
        check(False, "an output under the real data root is refused")
    except SystemExit as exc:
        check("must not be under DATA_PARENT" in str(exc), "an output under the real data root is refused")

print()
if fails:
    print(f"RESULT: {len(fails)} FAILED")
    for f in fails:
        print("  - " + f)
    sys.exit(1)
print("RESULT: ALL PASS")
