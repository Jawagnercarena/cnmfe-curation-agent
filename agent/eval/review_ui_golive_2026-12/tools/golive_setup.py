"""Go-live check of the script edit, set-up: two engine roots in scratch that
differ in ONE file, the test doubles, and the scripted reviews.

    golive_setup.py <scratch> <.review_ui folder holding state_0001.mat of the mini session>

The question: when the edit of review_engine/CNMFe_final_save_review_ui.diff is
applied to the live CNMFe_final_save.m, does a review with the MATLAB front
end (REVIEW_UI unset: the remote reviewers' path) still give what the live
script gives today?

  <scratch>/root_orig/   ca_source_extraction, cnmfe_scripts, cvx, deconvolveCa
                         and the LIVE CNMFe_final_save.m, copied from this
                         checkout
  <scratch>/root_edit/   the same four folders, the EDITED script (built by
                         review_engine/dev_tools/make_edited_script.py from the
                         live one) and review_engine/AcornReviewUI.m: what the
                         checkout holds after go-live
  both roots:            cnmfe_scripts/cnmfe_manual_merge.m replaced by the
                         merge double (the merge figure cannot be clicked
                         under -batch)
  <scratch>/doubles/     input.m, questdlg.m, imfreehand.m, written from the
                         .m.txt files of review_engine/dev_tools (a double
                         never lives in the repo as .m)
  <scratch>/specs/       the scripted reviews (below)

Nothing in the repo is written.  The folders must not exist yet.

The scripted reviews, in the form the doubles read (positions are viewer
columns, 1-based):

  full       every question of a review answered so that every branch the
             edit wraps is taken: intermediate update, pre-video merge with a
             group, two video passes, manual merge with a group; in the final
             loop a delete with a video check (two video passes), then a merge
             with a video check, then "Save now".  The first pass deletes,
             motion-deletes, splits (four outlines) and trims (two).
  stop       the same up to the first "Final Check", which is not in the
             spec: the questdlg double raises, the script ends there and
             leaves its checkpoint (stage 6), as a crash would.
  resume     "Resume Review" -> Resume, then the rest of `full`.
  startover  "Resume Review" -> Start over, then all of `full`.
  cancel     "Existing review found" -> Cancel.
  overwrite  "Existing review found" -> Overwrite, then all of `full`.
"""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
DEV = REPO / "review_engine" / "dev_tools"
sys.path.insert(0, str(REPO / "agent"))
from review_ui import orient, protocol  # noqa: E402

LIVE_SHA = "DB2039FD8BC2816E"
EDIT_SHA = "B1D4A1C7CAB91C34"
FOLDERS = ["ca_source_extraction", "cnmfe_scripts", "cvx", "deconvolveCa"]
DOUBLES = {"input.m": "double_input.m.txt", "questdlg.m": "double_questdlg.m.txt",
           "imfreehand.m": "double_imfreehand.m.txt"}
MERGE_DOUBLE = DEV / "double_cnmfe_manual_merge.m.txt"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def main(argv) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    scratch, ui = Path(argv[0]).resolve(), Path(argv[1]).resolve()
    low = str(scratch).lower()
    if low.startswith("d:\\julian_cnmfe") or low.startswith("\\\\") or low.startswith("x:") \
            or REPO in scratch.parents or scratch == REPO:
        print("REFUSED: the scratch folder is in a protected place or inside the repo")
        return 2
    orig, edit, dbl, specs = (scratch / n for n in ("root_orig", "root_edit", "doubles", "specs"))
    for p in (orig, edit, dbl, specs):
        if p.exists():
            print(f"REFUSED: {p} exists already")
            return 2
    live = REPO / "CNMFe_final_save.m"
    print(f"live CNMFe_final_save.m SHA-256 {sha(live)[:16]} (expected {LIVE_SHA})")
    if not sha(live).startswith(LIVE_SHA):
        print("REFUSED: the live script is not the one the diff was made for")
        return 1

    # ---- the two roots
    for root in (orig, edit):
        for f in FOLDERS:
            shutil.copytree(REPO / f, root / f)
    shutil.copyfile(live, orig / "CNMFe_final_save.m")
    diff_out = scratch / "script_edit.diff"
    subprocess.run([sys.executable, str(DEV / "make_edited_script.py"), str(REPO), str(edit),
                    str(diff_out)], check=True)
    (edit / "review_engine").mkdir()
    shutil.copyfile(REPO / "review_engine" / "AcornReviewUI.m",
                    edit / "review_engine" / "AcornReviewUI.m")
    same_diff = diff_out.read_bytes() == (REPO / "review_engine" /
                                          "CNMFe_final_save_review_ui.diff").read_bytes()
    print(f"edited script SHA-256 {sha(edit / 'CNMFe_final_save.m')[:16]} (expected {EDIT_SHA}); "
          f"its diff equals the repo's: {same_diff}")
    if not sha(edit / "CNMFe_final_save.m").startswith(EDIT_SHA) or not same_diff:
        print("the edited script is not the committed edit; stopping")
        return 1
    for root in (orig, edit):
        n = bad = 0
        for f in FOLDERS:
            for p in (REPO / f).rglob("*"):
                if p.is_file():
                    n += 1
                    c = root / f / p.relative_to(REPO / f)
                    bad += 0 if (c.is_file() and sha(c) == sha(p)) else 1
        extra = sum(1 for f in FOLDERS for p in (root / f).rglob("*")
                    if p.is_file() and not (REPO / f / p.relative_to(root / f)).is_file())
        print(f"{root.name}: {n} library files, {bad} differ from the repo, {extra} only in the copy")
        if bad or extra:
            return 1
        target = root / "cnmfe_scripts" / "cnmfe_manual_merge.m"
        shutil.copyfile(MERGE_DOUBLE, target)      # the one library file of the COPY replaced
        print(f"{root.name}: cnmfe_manual_merge.m replaced by the merge double "
              f"({sha(target)[:16]} = {sha(MERGE_DOUBLE)[:16]})")
    only = sorted(str(p.relative_to(edit)) for p in edit.rglob("*") if p.is_file()
                  and (not (orig / p.relative_to(edit)).is_file()
                       or sha(orig / p.relative_to(edit)) != sha(p)))
    print(f"files of root_edit that root_orig does not hold, or holds differently: {only}")
    if only != ["CNMFe_final_save.m", str(Path("review_engine") / "AcornReviewUI.m")]:
        print("the two roots differ in more than the script and the engine class; stopping")
        return 1

    dbl.mkdir(parents=True)
    for name, src in DOUBLES.items():
        shutil.copyfile(DEV / src, dbl / name)
        print(f"double {name}: SHA-256 {sha(dbl / name)[:16]}")

    # ---- the scripted reviews: outlines cut from the footprints of the first pass
    st = protocol.load_state(ui, 1)
    d1, d2 = st["d1"], st["d2"]
    imgs = orient.fcols_to_images(st["A"].toarray(), d1, d2)
    print(f"first pass of the mini session: {st['K']} neurons, frame {d1} x {d2}")

    def bbox(pos):
        rr, cc = np.nonzero(imgs[pos - 1] > 0)
        return int(rr.min()), int(rr.max()) + 1, int(cc.min()), int(cc.max()) + 1

    def share(pos, box):
        r0, r1, c0, c1 = box
        return float(imgs[pos - 1][r0:r1, c0:c1].sum() / imgs[pos - 1].sum())

    def mbox(pos, box):                              # 1-based, inclusive, as the doubles read it
        r0, r1, c0, c1 = box
        return [pos, r0 + 1, r1, c0 + 1, c1]

    r0, r1, c0, c1 = bbox(2)
    w = c1 - c0
    s2a = [r0, r1, c0, c0 + w // 3]                  # left third of neuron 2
    s2b = [r0, r1, c1 - w // 3, c1]                  # right third of what is left
    r0, r1, c0, c1 = bbox(6)
    s6 = [r0, r0 + (r1 - r0) // 2, c0, c1]           # top half of neuron 6 (motion-deleted too)
    r0, r1, c0, c1 = bbox(7)
    s7 = [r0, r1, c0, c0 + (c1 - c0) // 2]           # left half of neuron 7 ...
    t7 = [r0 + (r1 - r0) // 4, r1 - (r1 - r0) // 4, c0, c1]   # ... trimmed top and bottom as well
    r0, r1, c0, c1 = bbox(5)
    t5 = [r0 + 4, r1 - 4, c0 + 4, c1 - 4]            # neuron 5 loses a 4 px rim
    for name, pos, box in (("split 2a", 2, s2a), ("split 2b", 2, s2b), ("split 6", 6, s6),
                           ("split 7", 7, s7), ("trim 7", 7, t7), ("trim 5", 5, t5)):
        print(f"  {name}: neuron {pos} bbox {bbox(pos)}, outline {box}, "
              f"{100 * share(pos, box):.0f}% of the footprint's weight inside")
        assert 0.02 < share(pos, box) < 0.98, name

    first_pass = {"del": [3, 10], "motion": [6, 12],
                  "split": [mbox(2, s2a), mbox(2, s2b), mbox(6, s6), mbox(7, s7)],
                  "trim": [mbox(5, t5), mbox(7, t7)]}

    def plain(dele=(), motion=()):
        return {"del": list(dele), "motion": list(motion), "split": [], "trim": []}

    head = [["Intermediate Update", "Yes"], ["Pre-Video Merge", "Yes"],
            ["Video Review", "Yes, go again"], ["Video Review", "No, continue"],
            ["Manual Merge", "Yes"]]
    tail = [["Final Check", "Delete neurons"], ["Video Check", "Yes"],
            ["Video Review", "Yes, go again"], ["Video Review", "No, continue"],
            ["Final Check", "Merge neurons"], ["Video Check", "Yes"],
            ["Video Review", "No, continue"], ["Final Check", "Save now"]]
    passes_head = [first_pass, plain(dele=[2]), plain(motion=[1])]
    passes_tail = [plain(dele=[4]), plain(), plain(), plain()]
    merges_head = [{"groups": [{"pos": [1, 4]}]}, {"groups": [{"pos": [2, 3]}]}]
    merges_tail = [{"groups": [{"pos": [1, 2]}]}]
    full = {"answers": head + tail, "passes": passes_head + passes_tail,
            "merges_m": merges_head + merges_tail}
    made = {
        "full": full,
        "stop": {"answers": head, "passes": passes_head, "merges_m": merges_head},
        "resume": {"answers": [["Resume Review", "Resume"]] + tail, "passes": passes_tail,
                   "merges_m": merges_tail},
        "startover": dict(full, answers=[["Resume Review", "Start over"]] + full["answers"]),
        "cancel": {"answers": [["Existing review found", "Cancel"]], "passes": [], "merges_m": []},
        "overwrite": dict(full, answers=[["Existing review found", "Overwrite"]] + full["answers"]),
    }
    specs.mkdir(parents=True)
    for name, spec in made.items():
        (specs / f"{name}.json").write_text(json.dumps(spec, indent=1), encoding="ascii")
        print(f"spec {name}: {len(spec['answers'])} answers, {len(spec['passes'])} viewer passes, "
              f"{len(spec['merges_m'])} merge steps")
    print("SET-UP DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
