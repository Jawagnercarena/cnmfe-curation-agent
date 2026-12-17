# The Python review window: where it stands (2026-12-15)

Read this first when you pick up work on the review window. It replaces
reading the four briefs and the four reports of December 2026; those are
records now (listed at the end). Every path, hash and number below was checked
on 2026-12-15; re-check before you rely on one. The running log of decisions is
the memory file `project_review_ui_2026-12-09.md`.

## What it is

Julian reviews CNMF-E candidates with `CNMFe_final_save.m`: keep / delete /
motion for each candidate, split, trim, merge, with MATLAB's own viewers. The
review window is a second front end for that same script. A Python window
(Tk + matplotlib) is the screen and the keyboard; MATLAB still computes
everything.

The window starts the script under `matlab -batch` with `REVIEW_UI` set (until
2026-12-17 an edited copy of it; since then the edit is in the repo's script,
below). At each prompt, viewer or merge figure the script writes its neuron set and a request
into `<session>/.review_ui/`, waits for the window's reply file, applies it
with the statements the MATLAB viewers use, and carries on. The step sequence,
the updates, the checkpoints, the label rule and the save are the script's.

The live `CNMFe_final_save.m` carries the edit since 2026-12-17 (Julian: "yes,
apply the edit and rewrite section 3c"), so the checkout itself is the window's
engine (below).

Two things are not done on purpose:

- Remote reviewers keep the MATLAB tool. Their path must behave exactly as
  before. Since 2026-12-15 `docs/REVIEW_SETUP.md` section 3c also tells a
  reviewer how to use the window instead (Python from `environment.yml`; no
  engine copy since 2026-12-17). No reviewer machine has run it, and the section
  tells reviewers to ask the operator first.
- Nothing of this is pushed or merged. It was committed on 2026-12-15 on
  branch `review-window-2026-12-15`, which starts from commit 5519583 of
  `valence-pnb99-mincorr060-2026-12-08` (one commit ahead of main).

## How to start it

Python is `PYTHON_EXE` in `agent/local_config.py`, written `<PYTHON_EXE>`. That
is the `valence` environment on the central machine. Reviewer machines get the
environment `ACORN` from `environment.yml`; on 2026-12-15 the seven test files
also passed with the central machine's own `ACORN` environment, after
scikit-image 0.25.2 and tifffile 2025.2.18 were added to it.

| Command | What it does |
|---|---|
| `<PYTHON_EXE> agent/review_gui.py view <session>` | Read-only viewer on a pending session. No MATLAB, nothing written into the session folder. |
| `... review <session> --fake` | The review window against a Python stand-in for MATLAB. Nothing is computed or saved. For trying the screen, never for judging traces. |
| `... review <session folder> --area vCA1` | The real review, MATLAB as the engine, run from this checkout. Writes the same outputs into the session folder as a MATLAB review. `--engine-root <folder>` runs it from another root instead (a test copy). |
| `... status <session>` / `... stop <session>` | What is known about the session's engine / ask it to stop (it keeps its checkpoint). |

`<session>` is a folder, or a bare name that is looked up under the data root:
a bare name opens the REAL session. So far every real review ran on a scratch
copy, given as a full path. `--area` is needed for a folder outside the data
root. Do not pass `--pool` at full size (it makes the background step run
serially). The launcher's docstring lists every option.

**The script edit (applied 2026-12-17).** Until that day the live script was
left alone and the window ran from an "engine copy" in scratch: the four
library folders, `review_engine/AcornReviewUI.m` and an edited script built by
`review_engine/dev_tools/make_edited_script.py`. On 2026-12-17, at Julian's
word, the edited script was put in place of the live one: SHA-256
`DB2039FD8BC2816E...` before, `B1D4A1C7CAB91C34...` after, which is the script
the go-live check ran (table below). The change is the committed diff
`review_engine/CNMFe_final_save_review_ui.diff` (`BD0D9CECB715A611...`): 94
lines added, 25 removed. The engine class is `AF24613C58FD31F0...`.

What follows from it:

- `review` needs no `--engine-root`: the launcher runs the script of this
  checkout (`engine.engine_root_default`). The engine copies under
  `C:\acorn_scratch` are not needed any more (`realpass2_pnb102\engine_root`
  held this script and class on 2026-12-16; the one under `realpass_pnb106` is
  older). A copy is stale as soon as the repo's code changes.
- A MATLAB review (`run_final_review.m`, or the script by hand) runs the same
  file with `ui` empty: MATLAB's own dialogs, viewers and merge figure, as
  before.
- The checkout is the engine, as it always was for a MATLAB review: do not
  switch branches or pull while a review runs from it.
- A review started from the checkout writes the commit into `review_meta.txt`
  (`repo_hash`); from an engine copy it was `unknown`. The hash names the
  commit, not uncommitted changes.
- `make_edited_script.py` starts from the unedited script and now stops with
  an `AssertionError` on this checkout; it and the diff file are records.

**Julian's reviews on the central machine (decided 2026-12-16: "scratch plus
ingest").** A session is reviewed on a scratch copy and then ingested, never
in its real folder. The ingest keeps the headless outputs in `.pre_ingest\`,
which the trainer's duplicate check and the statistics reference read (a
review done in place leaves none), and the real folder is untouched until the
review is finished. Per session, from the repo folder:

    <PYTHON_EXE> agent/eval/review_ui_realpass2_2026-12/tools/copy_session.py "D:\Julian_CNMFe\vCA1\Block_Valence\<session>" "C:\acorn_scratch\valence\<session>"
    <PYTHON_EXE> agent/review_gui.py review "C:\acorn_scratch\valence\<session>\session\<session>" --area vCA1
    <PYTHON_EXE> agent/ingest_returns.py "C:\acorn_scratch\valence\<session>\session\<session>" --dry-run

The copy tool refuses a session that already holds `labels.mat` or
`.review_ui`, reads every copy back (SHA-256) and puts a MATLAB checkpoint
aside. The ingest is Julian's to run (then without `--dry-run`; the server
must be mapped; an explicit path records no reviewer). The record of the
decisions (`.review_ui\`, 27 to 139 MB in the reviews so far) stays in the
scratch copy: ingest skips dot folders. On 2026-12-16 ten Block_Valence
sessions had no labels; none had a MATLAB checkpoint or an assignment.

## Where things are

| What | Where |
|---|---|
| Launcher | [agent/review_gui.py](../agent/review_gui.py) |
| Window code | [agent/review_ui/](../agent/review_ui/): `app.py` (viewer), `review_app.py` (the review), `panels.py`, `merge_panels.py`, `model.py`, `stats.py`, `protocol.py` (the files both sides exchange), `engine.py`, `fake_engine.py`, `scripted.py` |
| MATLAB side | [review_engine/AcornReviewUI.m](../review_engine/AcornReviewUI.m) and the script edit as [a diff](../review_engine/CNMFe_final_save_review_ui.diff) |
| Tests | `agent/test_review_ui_{orient,stats,panels,protocol,window,reference,winlog}.py`; on 2026-12-16, with the changes of that day: 18 / 53 / 105 / 100 / 185 / 48 / 24 checks, all `RESULT: ALL PASS` (with the final look only: 97, 89 and 157 in the third to fifth; before marking in the look: 168 in the fifth) |
| Tools for MATLAB checks | [review_engine/dev_tools/](../review_engine/dev_tools/) (mini session builder, test doubles as `.m.txt`, compare scripts, `look_vs_saved.m` for the final look); the comparison's newer doubles and replay tools are in `agent/eval/review_ui_compare_2026-12/tools/` |
| Kept-cell ranges in the statistics panel | `agent/review_stats_reference.py`, result `agent/review_ui/reference/vCA1.json` (vCA1 only) |
| Approved plan (2026-12-09) | `C:\Users\julia\.claude\plans\i-want-to-update-lexical-allen-of-3b8a7503-3a10-4bb8-8681-9aed8eb917bf.md` |

## What has been checked

| Step | Date | Result | Record |
|---|---|---|---|
| Small crops, real MATLAB | 12-10, 12-11 | Original script with its viewers and the window path give identical outputs, with deletes, splits, trims and merges | memory log |
| Red team | 12-13 | Three blocking faults in the window; nine other findings | `agent/eval/review_ui_redteam_2026-12/redteam_report.md` |
| Fixes | 12-13 | The three faults and an engine-side guard; all checks pass | `agent/eval/review_ui_fixes_2026-12/fix_report.md` |
| Real pass | 12-14 | Julian reviewed `AVG5x-TSeries-091526-pnb106-235um-4z-000` at full size on a scratch copy and saved it: 87 min, no error, 104 candidates -> 18 saved | `agent/eval/review_ui_realpass_2026-12/realpass_report.md` |
| Full-size comparison | 12-14 | His decisions replayed through the window path and twice through the original script and viewers: all three pairs identical, labels included | `agent/eval/review_ui_compare_2026-12/compare_report.md` |
| Four small changes | 12-15 | Tests above; on a small crop with real MATLAB the outputs equal the reference run | memory log (the logs were in a session scratch folder and may be gone) |
| Final look | 12-15 | Tests above. Real MATLAB on the non-square small crop (160 x 224, 2,000 frames, 34 candidates), four reviews. New engine against the reference run of 12-13, once with the scripted reviewer and once through the real window on autopilot: outputs identical. A review with three "Final Check" questions, old engine against new engine: outputs identical; its three looks had 6, 1 and 1 changed cells. In every run with a look, the set sent with the last "Final Check" is the saved set (A, C, C_raw, S equal). Eleven mutants of the window code, each caught by the tests | `agent/eval/review_ui_finallook_2026-12/README.md` |
| Second real pass | 12-16 | Julian reviewed `AVG5x-TSeries-091526-pnb102-486um-3z-000` at full size on a scratch copy and saved it: 80.8 min, no error, 177 candidates -> 52 saved. Five final looks, each loaded in 1 to 2 s; the last one is the saved set. The notice named #122 (it looked like the motion-deleted #7); he opened the look and deleted it. Compared with his unfinished MATLAB review of the same session at its stage 4: same decision for 133 of 177 candidates | `agent/eval/review_ui_realpass2_2026-12/report.md` |
| Five changes after the second pass | 12-16 | Window side only; engine class and script edit are as committed, so no MATLAB run was needed. Tests above. The new notice rule replayed on both recorded real passes: it names #135 from the first "Final Check" after #205 was deleted and the first pass's #137, and two more cells, at the 18 requests of the two reviews that came with a neuron set. The changed panels rendered off-screen from the recorded review and looked at. Twelve mutants | `agent/eval/review_ui_requests_2026-12/README.md` |
| Marking in the final look | 12-16 | Window side only, engine unchanged. Tests above. Real MATLAB on the non-square small crop, two reviews: two cells deleted in a pass (scripted reviewer) against the same two marked in the final look (the real window on autopilot): outputs identical, labels and motion tags included; MATLAB took the pass the window answered by itself. Eight mutants | `agent/eval/review_ui_requests_2026-12/README.md` |
| Second pass replayed with one more delete | 12-16 | At Julian's word ("yes, do the replay"). His recorded answers were given to MATLAB again on a fresh copy: every request and all 13 neuron sets equal the record value for value up to the last "Final Check", the saved 52. There #135, the motion-deleted #205 under another number, was deleted as motion (the reply a mark in the final look sends). After the update: 51 neurons, lowest similarity 0.990, the notice names no cell, saved. The other 51 against his saved set: footprint cosine 0.990 at the lowest, raw-trace r 0.9989; no saved neuron near the deleted signal (closest footprint 0.06). `labels.mat` differs in one candidate (#205: keep to delete, with a motion tag). 8.5 min. The tool was first checked on the small crop against the real window marking the same cell: identical | `agent/eval/review_ui_realpass2_2026-12/plus_one/README.md` |
| Go-live check of the script edit | 12-16 | At Julian's word ("run the go-live check"). Real MATLAB on the non-square small crop, MATLAB front end, `REVIEW_UI` unset, eleven scripted reviews from two roots that differ only in the script (live against edited) and the engine class. All eleven dialogs, both viewers with deletes, motion deletes, four splits and two trims, and all three merge steps were taken. Six comparisons, all identical, labels, motion tag and merge logs included: the full review; a review stopped at "Final Check" and resumed; the same stopped by the LIVE script and resumed by the EDITED one; "Start over"; "Overwrite" of an existing review. "Cancel" leaves the folder unchanged. No `.review_ui` folder and no `ui:` line on this path. Small crop only | `agent/eval/review_ui_golive_2026-12/README.md` |
| Script edit applied | 12-17 | At Julian's word ("yes, apply the edit and rewrite section 3c"). The live script now is the script the go-live check ran (hash equal). With the checkout itself as the root, on the non-square small crop with real MATLAB: a review through the real window on autopilot, no `--engine-root`, equals the same review run from an engine copy on 12-16, and its last final look is the saved set; a scripted review with the MATLAB front end (deletes, motion deletes, four splits, two trims, a delete at "Final Check"; no merge step) equals the original script's. The seven test files pass. The runs wrote nothing into the checkout | `agent/eval/review_ui_golive_2026-12/README.md`, "Applied" |

Measured at full size (one session, 512 x 512, 15,506 frames):

| | Window path | Original script and viewers |
|---|---|---|
| Highest memory of the MATLAB process tree | 115.6 GB, during the load | 152.1 GB, at the save |
| Held while the reviewer works in pass 1 | 66 GB | 96.5 GB |
| Launch to the first pass | about 2.5 min | about 2.2 min |

Not checked: the script in the checkout at full size (the next real review
is its first); a person at the window as changed on 2026-12-16 (the
standard-deviation image, the whole-field band, the merge screen's outlines,
its light under the mouse and its stacked traces, the wider notice, marking in
the final look: seen in off-screen renders and driven in a hidden window
only); marking in the look at full size; a trim at full size, a
split around everything a trim keeps, a number key on "Final Check" and a
stop-and-resume, none of which came up in either real pass; BLA and DG_AL; another MATLAB release than R2023b; a
reviewer machine; a pulled review bundle in place of a copy of the central
session folder (by the code, `review` needs only what a bundle carries, while
`view` and `--fake` need the central trace files); an environment built from
`environment.yml` (conda solves it on Windows, dry run only).

## What a reviewer has to know

**A delete does not remove the signal.** An update re-fits every footprint to
the movie, and it can move a kept cell onto the signal of a neighbour that was
deleted. In the real pass the saved neuron #137 was, to 0.99 in footprint and
1.00 in trace, the cell Julian had deleted as #122; the cell he kept as #137
was not in the result. The MATLAB path does exactly the same and gives no sign
of it. The cause is the update code both front ends share, not the window.

Since 2026-12-15 the window says so: when a pass or a merge step opens it
lists every footprint an update changed strongly (similarity to the footprint
last gone through, below 0.60) and names the deleted cell it now looks like.

Since 2026-12-16 it also names a cell that was TAKEN OVER: one that matches a
cell deleted in this review by 0.10 or more above its match to itself as last
gone through (and at 0.60 or more). The similarity alone missed that case in
the second real pass: the saved #135 was, by footprint (0.98 against 0.76) and
by trace (r 0.95 against 0.78), the #205 Julian had motion-deleted and not the
#135 he had kept. The two candidates overlapped from the start, so #135's
similarity to itself only fell to 0.81 and nothing was said. That pass was
saved before the rule existed. The same day the review was replayed with
#135 deleted as motion (51 neurons), and that result is the one ingested.

**The final look (since 2026-12-15).** The script always runs an update after
the last pass, so what "Save now" writes used to be on screen only if the
reviewer answered "Yes" to "Video Check", whose default is "Skip". Now the
engine sends the neuron set with every "Final Check" question (nothing changes
the footprints or the traces between that answer and the save), and the window
loads it behind the card. The card keeps the script's three buttons; its note
names the cells an update changed, and "Look at them first" puts the card
aside so that the set can be gone through, opening on the first changed cell.
`e` brings the card back. If the set cannot be shown, the question is asked
without it and the card says so. The MATLAB front end has no such look.

Cells can be marked in the look (`k` / `d` / `m`, `u`; since 2026-12-16). The
engine was not changed for it: while a mark is pending the card offers "Delete
neurons" only, and answering it makes MATLAB open the script's own footprint
pass on the very same set, which the window answers at once with those marks.
MATLAB then deletes, updates and asks "Final Check" again, with a new look. So
one delete costs one update and no second walk through the set. A split or a
trim is still made in a pass. A look in which nothing was marked is not a
pass: the notice stays for the pass that "Delete neurons" then opens.

One thing to know about the labels (open step 5, decided 2026-12-16: the rule
stays):

- `labels.mat` is made by footprint matching, the script's own rule, for both
  front ends. In the first real pass 8 of 17 keep labels sat on another
  candidate than the saved neuron's number, and one deleted candidate was
  labelled keep. That pass's result (091526-pnb106-235um, old engine, saved
  #137 = the deleted #122) is still in scratch and not ingested; whether it
  is ingested, replayed like the second pass, or reviewed again is open.

## Open steps, in the order proposed to Julian on 2026-12-15

1. Commit the work on its own branch. DONE 2026-12-15: branch
   `review-window-2026-12-15`, local only. Pushing it is a separate ask.
2. A final look before "Save now". BUILT 2026-12-15 on the design Julian
   approved that day ("Save now" left unlocked), and checked with real MATLAB
   on a small crop (table above). Committed that day (d727149); the card and
   the look were first seen on screen in step 3.
3. A second real pass by Julian. DONE 2026-12-16 on `091526-pnb102-486um`,
   his half-done MATLAB review, with a comparison at its stage 4: report in
   `agent/eval/review_ui_realpass2_2026-12/report.md`. The notice and the final
   look were used and worked; a trim, the refused split, a number key on "Final
   Check" and a resume did not come up. The same day the review was replayed
   with one more motion delete, #135 (table above): 51 neurons, in a second
   scratch copy.
4. Go live: apply the script edit to the live `CNMFe_final_save.m`. DONE
   2026-12-17 (Julian: "yes, apply the edit and rewrite section 3c"), after
   the check of 2026-12-16 and while no MATLAB was running. Checked afterwards
   from the checkout itself, both front ends, on the small crop (table above).
   Section 3c of `docs/REVIEW_SETUP.md` no longer has an engine copy. Committed
   that day on the review-window branch, local only. Reviewers get the script
   when the branch is merged and they pull.
5. The label rule for sessions reviewed in the window. DECIDED 2026-12-16
   (Julian: "keep the label rule"): `labels.mat` is made by the script's
   footprint matching, as for a MATLAB review, and a window review is
   ingested like any other. The first one, the second pass replayed with
   #135 deleted (51 neurons), he ingested that day at 18:36. Checked
   afterwards: the real folder's outputs are byte-identical to the replay
   copy (10 files hashed), `.pre_ingest\` holds the headless outputs, there
   is no `labels_provenance.txt` (an explicit path), and the vCA1 watcher
   retrained at 18:37 on 227 sessions.
6. A first window review on a reviewer machine (added 2026-12-15, after the
   reviewer instructions were written): an environment built from
   `environment.yml`, the merged branch pulled, a pulled bundle. None of it
   has been run. (The engine-copy recipe of the first version of section 3c
   is gone since 2026-12-17.)

Built on 2026-12-16 at Julian's word ("build all five"), from his requests of
the second real pass (`agent/eval/review_ui_realpass2_2026-12/notes_during_pass.md`):

- `i` steps the field image through Cn, mean, max and the standard deviation
  of the sampled frames;
- the whole-field change score is drawn along the whole-session trace too, in
  a band of its own above the trace and its marks;
- on the merge screen every outline has a dark edge, the picked ones are
  wider, and the outline under the mouse lights up with its number;
- on the merge screen `t` switches the picked traces between overlaid
  (see-through) and stacked (each on its own zero line);
- the notice names a cell taken over by a deleted one (above);
- cells can be marked in the final look ("build marking in the final look";
  in that pass he had pressed a mark key there, and the way to one delete was
  a pass over all 53 neurons).

Not built, none urgent: the classifier score reveal (`c`), before / after an
update (`w`), delete all from here (`D`), a decisions log, a label preview,
re-attaching a window to a running engine after a crash.

Known and not fixed:

- When the closing message fails to show and the person clicks "Stop MATLAB",
  the window is left with no card although the review is saved.
- Red-team findings 4 (wrong numbers when a review started in MATLAB is
  resumed in the window), 9 (the quit card's wording during the save), 11 (a
  review that deletes every neuron cannot be saved; both front ends) and 12
  (small things). Finding 10 (a trace baseline that looked strange in `--fake`)
  got no new observation in the real pass.

Separate tasks, not part of the window: the original script's 152 GB at its
save and the movie copy it keeps through the review (the remote reviewers'
path); the zero row in `C_df.txt`; a lookup of the same cell in earlier
sessions.

## Rules that have bitten

- Never test on a session with a review in progress, and run full size only on
  a scratch copy outside `D:\Julian_CNMFe`, given as a full path.
- One full-size MATLAB at a time. Check free memory first; a watcher may
  start a headless run meanwhile (about 75 GB by the machine note in memory,
  not measured for this page).
- A MATLAB test double never lives in the repo as `.m` (it would shadow
  `input`, `questdlg`, `imfreehand`); keep it as `.m.txt` and write the `.m`
  into scratch. The legacy checkout `C:\code\CNMF_E_legacy_Biane` is second on
  the MATLAB path for several names: check with `which -all`.
- Both MATLAB viewers catch every error inside their loop and go on. A double
  that wants to stop a run has to end MATLAB, not raise an error.
- Bit-for-bit identity between the two front ends held for the one review
  compared. It is not guaranteed: the real merge figure draws random numbers
  that the window path does not (red-team finding 7).
- Three MATLAB processes started in the same second by `Code.exe` are the
  VS Code MATLAB extension, not a review.
- `--fake` computes nothing. Nothing seen in it after an edit says anything
  about traces, updates or labels.

## Records

Finished briefs, in [archive/](archive/), each with a banner:
`HANDOFF_2026-12-13_REVIEW_UI_REDTEAM.md`,
`HANDOFF_2026-12-13_REVIEW_UI_FIXES.md`,
`HANDOFF_2026-12-14_REVIEW_UI_REAL_PASS.md`,
`HANDOFF_2026-12-14_REVIEW_UI_FULLSIZE_COMPARISON.md`. The reports and tools
written before 2026-12-15 name them by their old place, `docs/`.

Reports, each with its logs and tools: the four folders
`agent/eval/review_ui_{redteam,fixes,realpass,compare}_2026-12/`.

The machine's name is not in the records. Where a log or a kept
`review_meta.txt` had it (the `machine:` field; 22 files under `agent/eval/`),
it reads `name-removed`. This was done on 2026-12-17, before the branch was
published, by rebuilding the branch's eight commits with that one word
replaced; nothing else in them changed, but their hashes did:
3ec3645 -> 7a43675, 2a1e2de -> dc67071, 774aaa5 -> d727149, 34f31a4 ->
900f8bd, 65b4a37 -> 7ae7cbc, a6eb23d -> 3390beb, 5e63ed4 -> 02d0c9b,
09c9aa1 -> 074b979. The old hashes exist on no server. The logs of the
go-live runs of 2026-12-17 still show `repo_hash: 5e63ed4`, which is what
MATLAB wrote at the time.

Scratch on `C:`, kept on 2026-12-15, Julian decides what goes:

- `C:\acorn_scratch\realpass_pnb106\` (7.2 GB): the session copy of the real
  pass with its saved result and the full record of Julian's decisions
  (`.review_ui\`), and the engine copy it ran on (old engine class).
- `C:\acorn_scratch\compare_pnb106\` (22 GB): the comparison's three run
  copies, its engine copy of the original script, doubles and snapshots.
- `C:\acorn_scratch\realpass2_pnb102\` (about 7.7 GB when set up): the second
  real pass with its saved result and the full record of Julian's decisions
  (`.review_ui\`), the frozen copy of his MATLAB review in progress
  (`matlab_halfway\`) and the comparison (`compare\`). Its result (52 neurons)
  is not the one to ingest: see the next folder.
- `C:\acorn_scratch\replay_pnb102_135\` (7.5 GB, 2026-12-16): the second pass
  replayed with #135 deleted as motion, 51 neurons saved, with its record
  (`.review_ui\`) and run logs (`out\`). Julian ingested this copy on
  2026-12-16.

The small-crop rigs of the earlier sessions are in temp folders and may be
gone; `agent/eval/review_ui_redteam_2026-12/redteam_report.md` section 5 says
how to rebuild one.
