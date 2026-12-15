# Handoff: red team of the Python review window (2026-12-13)

> **DONE 2026-12-13. The red team this brief asked for was carried out; its report is [redteam_report.md](../../agent/eval/review_ui_redteam_2026-12/redteam_report.md). Record only: this file lay in `docs/` until 2026-12-15, and its paths, hashes and numbers are those of 2026-12-13. Current state: [REVIEW_WINDOW.md](../REVIEW_WINDOW.md).**

For a fresh session in this repo. CLAUDE.md and the memory index load on their
own; this file is everything else you need. Written 2026-12-13 on the central
machine. Every path and line number below was checked that day; re-check a line
number before you lean on it.

## The job

Julian reviews CNMF-E candidates with `CNMFe_final_save.m`: MATLAB prompts, the
two MATLAB viewers and the MATLAB merge figure. A Python window (Tk + matplotlib)
has been built to replace the screen and the keyboard. MATLAB still computes
everything: the window starts `CNMFe_final_save.m` under `matlab -batch`, and at
each prompt, viewer or merge figure the script writes its neuron set and a
request into `<session>/.review_ui/`, waits for the window's reply file, applies
the reply and carries on. The save section, the checkpoints and `labels.mat` are
the script's own.

Before he spends a real review pass on it, Julian wants an independent attempt to
break it: the design, and the computations on both sides. That is this job. Try
to show that it is wrong. A finding is worth more than a confirmation, and a
confirmation is only worth something if you say how you tested it.

Report, do not fix. Nothing under `agent/review_ui/`, `agent/review_gui.py`,
`review_engine/` or the MATLAB sources is to be edited; propose the fix in the
report. What happens next depends on your report: a go / no-go for a first real
pass on a scratch copy of a full-size session (a later handoff), and the list of
fixes to make before it.

## Where things are

Nothing is committed. All of it is untracked on branch
`valence-pnb99-mincorr060-2026-12-08`; do not commit and do not switch branch.

| What | Where |
|---|---|
| The approved plan (design, protocol, verification intent) | `C:\Users\julia\.claude\plans\i-want-to-update-lexical-allen-of-3b8a7503-3a10-4bb8-8681-9aed8eb917bf.md` |
| Running status log, decisions, what was verified when | memory file `project_review_ui_2026-12-09.md` |
| Launcher | `agent/review_gui.py` (`view`, `review`, `status`, `stop`) |
| Window code | `agent/review_ui/` (`app.py`, `review_app.py`, `panels.py`, `merge_panels.py`, `model.py`, `stats.py`, `contours.py`, `movie.py`, `orient.py`, `protocol.py`, `engine.py`, `display.py`, `reference.py`, `winlog.py`, `session_files.py`) |
| Stand-ins for tests | `agent/review_ui/fake_engine.py`, `scripted.py`, `synth.py` |
| MATLAB side | `review_engine/AcornReviewUI.m` |
| The script edit, as a diff only | `review_engine/CNMFe_final_save_review_ui.diff`, built by `review_engine/dev_tools/make_edited_script.py` |
| What the engine is meant to mirror | `ca_source_extraction/@Sources2D/viewNeurons.m`, `viewNeuronsVideo.m`, `cnmfe_scripts/cnmfe_manual_merge*.m` (five files) |
| Tests | `agent/test_review_ui_{orient,stats,panels,protocol,window,reference,winlog}.py` |
| Test drivers and doubles | `review_engine/dev_tools/` |

The live `CNMFe_final_save.m` does NOT contain the edit. `review_gui.py review`
refuses the live checkout and needs `--engine-root <a copy that has the edit>`.

## What has been checked, and how far that evidence goes

Treat this as a map of what is thin, not as reassurance.

1. Seven Python test files, re-run 2026-12-13: 18 / 46 / 97 / 70 / 85 / 48 / 24
   checks, all `RESULT: ALL PASS`. They run on synthetic data (`synth.py`) and on
   the stand-in engine. They show the window's bookkeeping. They show nothing
   about MATLAB's numerics, and I wrote both the code and the tests. The
   protocol test prints a NumPy deprecation warning (array to scalar
   conversion) that nobody has looked into.
2. Real MATLAB (R2023b) on a mini session: 192 x 192 px, 2000 frames, 35 neurons
   cropped read-only from 091526-pnb106. Three paths were driven with the same
   decisions: the original script with its own viewers and merge figure (answered
   by test doubles), the edited script answered by `ScriptedReviewer`, and the
   edited script answered by the hidden window on autopilot. Outputs were equal:
   `A`, `C`, `C_raw`, `S`, `C_df` max difference 0; labels and motion deletes
   equal; the six text files byte-identical; both merge logs equal. One property
   of the saved neuron object (`kernel`, a function handle) compares unequal, as
   it does between two loads of one file. Decision sets: `spec_b` (4 splits, 2
   trims, deletes incl. motion, 2 merge steps; 29 final neurons) and `spec_c`
   (one neuron split twice, its remainder deleted; 32 final neurons).
   Limits of that evidence:
   - the frame is square, so a transposed mask or image has the right shape;
   - the decisions for BOTH sides came from one generator I wrote
     (`dev_tools/make_spec_edits.py`): a mistake shared by both sides cannot show;
   - 35 neurons and 2000 frames may never reach code paths a full session
     reaches (automatic merges inside an update, deleted columns, many stacked
     near-duplicates);
   - every run was a fresh `-batch` start on one machine and one MATLAB release.
3. Engine life cycle on mini-session copies (2026-12-10): stop, resume from a
   checkpoint, start over, window gone, wrong token. All behaved as designed.
4. Bugs already found this way, so you know the kind that was there: neuron ids
   were matched by "most similar footprint", which swaps stacked near-duplicates
   after an update; a request left by a stopped engine looked pending to the next
   window.

Never checked: a full-size session; a visible window with the real engine and a
person at the keyboard; MATLAB R2017b / R2022b (remote reviewers keep the MATLAB
front end of this same script); restoring a half-finished pass after a crash
(the journal is written per keystroke, the restore is not built).

## Where I would attack

This list is mine, so it has my blind spots. Use it as a start and spend part of
the effort on what is not on it.

1. **A pass is applied exactly as the viewers apply it.**
   `AcornReviewUI.apply_pass` (`review_engine/AcornReviewUI.m:287`) is a hand copy
   of statements in `viewNeurons.m` (split :129-143, trim :144-156, end of pass
   :188-194) and is used for the video viewer too (`viewNeuronsVideo.m` :243-270,
   :317-320). In the viewers a split changes the set in the middle of the loop;
   the window collects everything and sends it when the pass ends. Order matters
   in: split then trim of one cell, trim then split, two splits of one cell, a
   split cell that is later deleted or tagged motion, trim cancel, an outline
   that covers nothing or the whole footprint, `da`. Separately: what the window
   SHOWS after a split or trim (`model.py`: `current_fp`, `split_parts`,
   `add_edit`) has to be what MATLAB will produce.
2. **A merge is applied exactly as the merge figure applies it.**
   `apply_merge` (:330) against `cnmfe_manual_merge.m` and its four callback
   scripts: groups fitted to the backup, what the figure allows that the window
   forbids and the reverse (a cell in two groups, cancel, remove, closing without
   FINISH), and what goes into `merge_log_*.mat`.
3. **Pixel order.** One module converts between MATLAB column order and numpy
   images (`agent/review_ui/orient.py`). Outlines travel as sparse pixel columns
   (`protocol.py:_mask_columns` :325, `reply_pass` :341; read back in
   `AcornReviewUI.read_masks` :483). Is the region a reviewer outlines on screen
   the set of pixels MATLAB cuts? Follow it from the mouse event through
   `contours.polygon_mask` (:85) and the panel axes to the column MATLAB reads,
   on a NON-square frame.
4. **Neuron identity across an update.** `Sources2D` has no ids. `sync` (:72),
   `match_identical` (:358) and `match_in_order` (:376) rest on one claim, written
   in the comment at :74-84: an update block only ever removes columns and never
   re-orders them. Test that claim against `quickMerge.m`, `MergeNeighbors`,
   `trimSpatial`, `compactSpatial`, the delete at the end of
   `updateSpatial_endoscope.m`, and `orderROIs`. Then say what breaks if it is
   false: only the candidate number on screen and the restored marks, or can a
   keep / delete / split land on the wrong neuron?
5. **The file exchange.** `protocol.py` and `engine.py` against
   `AcornReviewUI.m` (`write_request` :460, `export_state` :465, `heartbeat`
   :503, `wait_reply` :511, `check_abort` :448). Partial reads, a reply or
   request from an earlier run, two windows or two engines on one session, the
   window dying inside a pass, MATLAB dying inside an update, and time: the
   engine gives up after 600 s without a window heartbeat
   (`AcornReviewUI.m:25`, env `ACORN_REVIEW_GRACE`), and an update at full size
   takes minutes during which MATLAB writes no heartbeat of its own. Who is
   allowed to conclude the other side is dead, and when is that wrong?
6. **The script edit.** `review_engine/CNMFe_final_save_review_ui.diff`. Claim A:
   with `REVIEW_UI` unset, every statement that runs is one that ran before the
   edit, on every MATLAB release the reviewers use. Claim B: with it set, the
   only differences are the front end plus `clear Ybg`, two skipped dead lines,
   `review_meta.ui`, and "start over" moving the checkpoint instead of deleting
   it. Also: a review started in one front end and resumed in the other.
7. **The window's own numbers.** `stats.py` (`noise_sigma` :65, `detect_events`
   :77, `block_stats` :126, `compute_f0` :175, `zeroed_by_save` :202),
   `model.py` (`attach_movie_stats` :139, `merge_suggestions` :381,
   `merge_preview` :402), `contours.py`, `movie.py`. Several are ports:
   `features.event_features_b`, `utilities/find_trace_transients.m`,
   `extract_DF_F.m`, the 80%-energy contour in `Sources2D.m`. The kept-cell
   ranges on screen come from `agent/review_ui/reference/vCA1.json`, built by
   `agent/review_stats_reference.py` from 43 labelled vCA1 sessions.
   An open lead from Julian (2026-12-13), after a `--fake` run on 091526-pnb106
   in which he made edits: "some of the baseline trace computation was a little
   strange". He has not said which cell or panel. Fake mode recomputes nothing
   (item 10), and what I measured on that session did not explain a strange
   baseline (merged cells: the raw-to-denoised baseline gap was 0.2-0.3 noise SD,
   the same size as on unedited cells). Baselines are computed or drawn in:
   `stats.detect_events` (median of the 3-frame smoothed raw trace),
   `stats.block_stats` (20th percentile per block), `stats.compute_f0`,
   `movie.py` (per-pixel median), `panels.py:_scale` and the trace drawing near
   :501, `merge_panels.py:258-283`. Compare with what the MATLAB viewers plot and
   with how `updateTemporal_endoscope.m:47-71` removes a baseline.
8. **Labels.** The save section (`CNMFe_final_save.m:672-725`) is unchanged: a
   review candidate is labelled keep when a final footprint matches it at cosine
   above 0.60, one to one. Split and trim are now a mouse drag away. What label
   does a split parent get, its parts, a trimmed cell, a merged cell, and is that
   what a reviewer who kept them means? This is existing behaviour, but these
   labels train the classifier, so say how often the new window could make it
   bite.
9. **MATLAB against itself.** `deconvolveCa/functions/estimate_time_constant.m`
   :62-64 draws unseeded random numbers for some cells. "Identical outputs" was
   only ever shown between fresh `-batch` starts. What does that do to the
   resume path and to any claim of equivalence?
10. **The stand-in engine as evidence.** `fake_engine.py` does no numerics:
    `update` (:244) only re-sorts, the update the real script runs after a
    pre-video merge (`CNMFe_final_save.m:483-503`) is skipped in `sequence`
    (:260), and after a merge (:210) the denoised trace is left stale and the
    raw trace is written into `S`. Which tests, and which things Julian has
    looked at, lean on it for more than bookkeeping?

## Test rig

Python tests, one file per command (the tracebacks the winlog test prints are
provoked on purpose):

    C:\ProgramData\anaconda3\envs\valence\python.exe agent\test_review_ui_protocol.py

The mini session and an engine root that already has the edit are in the
previous session's scratchpad. It survives until a reboot or a temp clean-up;
check before relying on it:

    C:\Users\julia\AppData\Local\Temp\claude\s\904630684320\scratchpad\phase2\sessions\mini_pnb106_a
    C:\Users\julia\AppData\Local\Temp\claude\s\904630684320\scratchpad\phase2\engine_root
    C:\Users\julia\AppData\Local\Temp\claude\s\904630684320\scratchpad\phase3\root_orig     (original script + merge-figure double)
    C:\Users\julia\AppData\Local\Temp\claude\s\904630684320\scratchpad\phase3\doubles       (input.m, questdlg.m, imfreehand.m)
    C:\Users\julia\AppData\Local\Temp\claude\s\904630684320\scratchpad\phase3\runs          (earlier runs and compare logs)

Treat those folders as read-only inputs: copy what you need into your own
scratch folder on C: and run there. If they are gone, everything can be rebuilt
from `review_engine/dev_tools/`: `make_mini_session.m` (read-only on its source
session; `mini_truth.mat` in the existing mini session records the rows, columns
and frames used), `make_edited_script.py` (writes an edited COPY of the script),
and the doubles, stored there as inert `*.m.txt`. Each driver's usage line is in
its header: `run_frontend.py` (original script + doubles), `run_window_path.py`
(edited script + `ScriptedReviewer`), `review_gui.py review ... --autopilot SPEC
--report FILE` (the hidden window), `run_engine_checks.py`, `compare_runs.m`,
`compare_merge_logs.m`. Decision sets: `spec_a.json`, `spec_b.json`,
`spec_c.json` and their `_matlab` twins.

A square mini session cannot answer item 3. A non-square one is yours to build.

## Constraints particular to this job

- **The test doubles shadow `input`, `questdlg` and `imfreehand`.** They live in
  the repo only as `.m.txt`. Copy them to a scratch folder and rename there.
  Never leave a `.m` copy in the repo or on a saved MATLAB path.
- **Do not edit the live `CNMFe_final_save.m`.** Julian's interactive MATLAB
  (PID 5444, started 2026-12-08) was still open on 2026-12-13 and runs that
  script from this checkout.
- **MATLAB: mini sessions only.** No full-size run; that is the next handoff. One
  MATLAB run of yours at a time, each a fresh `-batch` process, and confirm the
  worker is gone before the next (the launcher's PID is not the worker's;
  `.review_ui/engine.json` holds the real one).
- **Session folders under `D:\Julian_CNMFe` are read-only for this job.** Never
  run a review, real or `--fake`, against one in place except read-only `view`,
  and give `view` a `--log-dir` in your scratch folder: without it the first
  real `view` creates `D:\Julian_CNMFe\.review_logs`, which Julian has not yet
  agreed to. Leave `091526-pnb99-442um` alone entirely (a review of it was in
  progress on 2026-12-09; not re-checked since).
- **No visible windows.** A plain `view` or `review` opens on Julian's screen.
  `review --autopilot SPEC` and `view --selfcheck OUTDIR` run with the window
  hidden (`review_app.py:139`, `app.py:122`), as do the tests (`hidden=True`).
- Write only inside your own scratch folder and the report folder below.

## What to hand back

A folder `agent/eval/review_ui_redteam_2026-12/` holding `redteam_report.md` and
the scripts and logs behind it (the convention of `agent/eval/redteam_2026-08/`).
The report, in this order:

1. The verdict in one or two sentences: go or no-go for a first real pass on a
   scratch copy, and which findings block it.
2. Findings, most serious first. For each: the claim it breaks, file and line,
   a concrete scenario (these inputs give this wrong result), the consequence
   (a wrong output file, a wrong label, lost work, or display only), a proposed
   fix, and one of three marks:
   REPRODUCED (with the command and its output),
   READ ONLY (argued from the code, not run), or
   COULD NOT TEST (say what was missing).
3. What you attacked and found sound, with how you tested it, so that the
   absence of a finding means something.
4. What you did not get to.

Keep REPRODUCED and READ ONLY apart everywhere; the next session will act on the
first without re-checking and will re-check the second.
