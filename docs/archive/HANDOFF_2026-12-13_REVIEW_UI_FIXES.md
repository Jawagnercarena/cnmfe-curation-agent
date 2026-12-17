# Handoff: fixes after the red team of the Python review window (2026-12-13)

> **DONE 2026-12-13. The fixes this brief asked for are in the code; the report is [fix_report.md](../../agent/eval/review_ui_fixes_2026-12/fix_report.md). Record only: this file lay in `docs/` until 2026-12-15, and its paths, hashes and numbers are those of 2026-12-13 (the window and the engine class have changed since). Current state: [REVIEW_WINDOW.md](../REVIEW_WINDOW.md).**

For a fresh session in this repo. CLAUDE.md and the memory index load on their
own; this file is everything else you need. Written 2026-12-13 on the central
machine. Every path and line number below was checked that day against the
working tree; re-check a line number before you edit at it.

## The job

Julian reviews CNMF-E candidates with `CNMFe_final_save.m`. A Python window
(Tk + matplotlib) has been built to replace the screen and the keyboard; MATLAB
still computes everything. The window starts the script under `matlab -batch`,
and at each prompt, viewer or merge figure the script writes its neuron set and
a request into `<session>/.review_ui/`, waits for the window's reply file,
applies it and carries on.

A separate session tried to break it. Its report is
`agent/eval/review_ui_redteam_2026-12/redteam_report.md`: read sections 1 and 2
(findings 1, 2, 3) before anything else. The verdict was: no first real review
pass until three faults in the window are fixed. I re-ran all three on
2026-12-13 and they reproduce.

Your job is to make four small changes (the three fixes, plus one guard on the
MATLAB side that belongs to the first), prove each with the checks listed
below, and report. Nothing else: no other finding, no clean-up, no real pass.

## Decided already -- do not re-open

- Scope is the four changes below. Julian approved it on 2026-12-13.
- The two question cards whose answer cannot be taken back are answered with
  the mouse only; every other card keeps its number keys (change 3).
- The update code itself (`updateTemporal_endoscope.m` and the rest) is not
  made tolerant of an empty footprint. That would change the remote reviewers'
  path and is a later decision.

## Where things are

Nothing is committed. All of it is untracked on branch
`valence-pnb99-mincorr060-2026-12-08`; do not commit and do not switch branch.

| What | Where |
|---|---|
| Window code | `agent/review_ui/` -- you will edit `review_app.py`, perhaps `app.py` and `fake_engine.py` |
| MATLAB side | `review_engine/AcornReviewUI.m` |
| The script edit, as a diff only | `review_engine/CNMFe_final_save_review_ui.diff` (must come out of this job unchanged) |
| Tests | `agent/test_review_ui_{orient,stats,panels,protocol,window,reference,winlog}.py`; on 2026-12-13: 18 / 46 / 97 / 70 / 85 / 48 / 24 checks, all `RESULT: ALL PASS` |
| Red-team record | `agent/eval/review_ui_redteam_2026-12/` (report, scripts, specs, logs) |
| Earlier brief, for background and the test rig | `docs/HANDOFF_2026-12-13_REVIEW_UI_REDTEAM.md` |
| Running status log and decisions | memory file `project_review_ui_2026-12-09.md` |

Python is `PYTHON_EXE` in `agent/local_config.py`; written `<PYTHON_EXE>` below.

## The four changes

### 1. Window: no edit may leave a kept cell with an empty footprint

Red-team finding 1. A trim, then a split whose outline holds everything the trim
keeps: the window accepts both and the cell is left with no pixel. The next
MATLAB update then deletes every neuron and MATLAB dies with an access
violation, again on every resume.

- Cause: `finish_outline` (`agent/review_ui/review_app.py:435-476`) judges a
  split against `self.m.current_fp(k, ("trim", None))` (:450), the footprint
  WITHOUT the standing trim. `ReviewModel.current_fp` (`model.py:263-281`)
  already gives what the cell will be after all its edits plus one more:
  splits first, then the trim, which is the order MATLAB applies them in.
- Fix, part a: refuse an outline when the cell would keep no positive pixel
  after ALL its edits. The message has to say why and what to do (the trim
  already drawn is the reason; cancel it with `T` or draw a smaller split).
  A refused outline adds nothing to `model.edits` and nothing to the journal.
- Fix, part b: `_ask_end_pass` (:613-631) must not offer "End the pass" while a
  cell that is not marked delete or motion has an empty `current_fp`. It names
  the cell (candidate number) instead. Edits restored from the journal
  (`_start_pass`, :337-343) go in through `model.add_edit` without
  `finish_outline`, so part a alone does not cover them.
- Keep the guard in the window, not in `protocol.reply_pass`
  (`protocol.py:341`): the scripted reviewer (`scripted.py:86`) writes replies
  through it and must stay able to send the bad one, which is how change 2 is
  tested.

### 2. Engine: an empty footprint never reaches an update

The same fault from the MATLAB side, so that no reply from any source can
trigger it.

- Where: `AcornReviewUI.pass` (`review_engine/AcornReviewUI.m:181-224`), after
  `apply_pass` and the id bookkeeping (:205-216). NOT inside `apply_pass`
  (:287-328): that is a hand copy of the MATLAB viewers' statements and stays
  one.
- What: remove every column of `neuron.A` that has no non-zero entry (the
  condition the update trips on: `aa(k)==0` at
  `ca_source_extraction/@Sources2D/updateTemporal_endoscope.m:37-43`, then a
  division by a zero noise level at :90-93), drop the same entries of `obj.ids`
  and `obj.sim`, refresh `obj.A_ref`, and print one line in the style of its
  neighbours (`  [review window] ...`) that names the removed neuron ids.
- It must be a no-op when no column is empty: no statement may touch `neuron`
  otherwise. Check 5 below is the proof.
- Mirror it in the stand-in engine (`fake_engine.py`, `do_pass`, :163-208),
  which does the same bookkeeping in Python, so a protocol-level test can pin
  the behaviour.
- The script diff does not change: the guard lives inside the class.

### 3. Window: a number key cannot answer a card that cannot be taken back

Red-team finding 2. While MATLAB computes, the last set stays on screen and
"12 Enter" jumps to candidate 12 (`app.py:702-727`). A card that MATLAB puts up
takes every key, and a digit answers it once it is 0.6 s old
(`review_app.py:1049-1055`, `CARD_GUARD` :91). The second digit of "13" can
answer "Final Check" with `[3] Save now`, which writes every output and clears
the checkpoint.

- The cards of the questions with key `final_check` and `existing_review`
  (the request's `key` field; names in
  `review_engine/CNMFe_final_save_review_ui.diff`) take NO number key at any
  age. Their buttons carry no `[n]` prefix (`show_card`, :222-248), and a digit
  pressed on them prints one line saying the question is answered with the
  mouse. Identify them by the request key, not by the title.
- Every other card keeps its number keys and the 0.6 s guard.
- When any card appears, the pending jump number (`self.digits`, `app.py:108`)
  is cleared.
- The autopilot answers cards through `_card_choose` and is not affected.
  Tests that answer "Final Check" with a digit have to change with the rule.

### 4. Window: a request that failed to show is shown again

Red-team finding 3. `_engine_poll` sets `seen_seq` before the handler runs
(`review_app.py:184-186`; the same pattern for a `done` request at :188-191).
An exception in `_begin_request` (:207-219) is caught at :197-204, printed as
one "WINDOW ERROR" line, and the request is never looked at again: the window
shows "waiting for MATLAB" and MATLAB waits for the window.

- Mark a request as seen only after its handler returned.
- When the handler fails and a person is at the window: show a card with the
  error text and two buttons, "Try again" and "Stop MATLAB". No automatic
  retry while the card is up (the poll runs every 150 ms, :205) and the window
  heartbeat goes on. "Try again" runs the handler once more; "Stop MATLAB"
  does what the quit card's stop does (`E.stop(folder=self.d)`, :1119). This
  card is mouse-only as well.
- On autopilot keep today's behaviour: exit code 1 and quit (:201-204).
- The trigger the red team used: a pass with zero neurons (every neuron deleted
  in pass 1; `ReviewModel` cannot be built for none, `model.py:44`). Answer a
  pass request with `n` = 0 at once with an empty reply and say so in the text
  pane; a merge request with `n` = 0 likewise (`protocol.reply_merge_none`,
  `protocol.py:378`). What MATLAB then does with an empty set is existing
  behaviour (finding 11) and out of scope.

## Checks to run and show

Show the real output of each in your report. A check that could not be run is
reported as not run, with the reason.

1. **New checks in `agent/test_review_ui_window.py`** (its convention:
   `check(cond, msg)`, a final `RESULT:` line, exit code 1 on failure) for
   changes 1, 3 and 4, and one in `agent/test_review_ui_protocol.py` for the
   stand-in engine's half of change 2. Cover at least: trim then split refused;
   split then trim still refused as before; an ordinary split and trim still
   accepted; a kept cell emptied through `model.add_edit` blocks "End the pass"
   and marking it delete unblocks it; a digit on `final_check` at any card age
   answers nothing; a digit on another card still answers after the guard; a
   pending jump number is gone once a card appears; a handler that raises once
   leaves `seen_seq` alone, puts up the error card, and "Try again" opens the
   pass; a zero-neuron pass is answered.
2. **All seven test files**, each `RESULT: ALL PASS`, with the new counts.
3. **The red team's two print-only scripts**, run in place, must no longer
   show the fault: `<PYTHON_EXE> agent\eval\review_ui_redteam_2026-12\py_digit_answers_card.py`
   (the engine must get no answer) and `...\py_lost_request.py` (a reply must
   be written). Do NOT run `py_window_attacks.py` in place: it rewrites its own
   `.out`, which is the red team's evidence. Its scenario is at :158-191; put
   it in the test file.
4. **Change 2 with real MATLAB.** Driver: the red team's `rt_run.py` (usage in
   its header; scratch root from env `RT_SCRATCH`; it copies the session, runs
   one MATLAB through the scripted reviewer, and waits until the worker is
   gone). Rig, in the red team's scratch (it survives until a reboot; check):

       C:\Users\julia\AppData\Local\Temp\claude\s\011395758387\scratchpad\rt\engine_root
       C:\Users\julia\AppData\Local\Temp\claude\s\011395758387\scratchpad\rt\sessions\mini_pnb106_a
       C:\Users\julia\AppData\Local\Temp\claude\s\011395758387\scratchpad\rt\sessions\mini_ns
       C:\Users\julia\AppData\Local\Temp\claude\s\011395758387\scratchpad\rt\runs\ns_window_vo\mini_ns   (reference run)

   Treat those as read-only inputs. In your own scratch folder on C: make a
   copy of `engine_root`, put the edited `AcornReviewUI.m` into its
   `review_engine\`, build an instrumented copy of that with `make_inst_root.py`
   (it only adds print statements, among them the `[delete]` lines this check
   reads), copy the two session folders into
   `<your scratch>\sessions\`, set `RT_SCRATCH` to your scratch root, and run

       <PYTHON_EXE> agent\eval\review_ui_redteam_2026-12\rt_run.py window fix_zero <your engine_inst> agent\eval\review_ui_redteam_2026-12\specs\spec_r2_zero.json

   Before the fix this run ended with `[delete] K=35 idx=[1 2 ... 35]`, an
   access violation and launcher exit code 3221225477
   (`logs/r2_zero.out`, `logs/r2_zero_engine_log_head.txt`). Required now: the
   engine's line naming the removed empty neuron; no delete of the whole set;
   the review reaches "Save now"; launcher exit code 0; `labels.mat` in the run
   folder. Report the final neuron count and the label the emptied candidate
   got.
5. **Change 2 leaves every other review alone.** Same driver:

       ... rt_run.py window fix_ns <your engine_inst> ...\specs\spec_ns_vieworder.json --session <your scratch>\sessions\mini_ns

   then `compare_runs(dir_a, dir_b, engine_root, label)`
   (`review_engine/dev_tools/compare_runs.m`, read-only, one short `-batch`
   call) against the reference run above, which was made with the class as it
   was before your edit (SHA-256 starting `72B6CA2DC3F07AA8`). Required: `A`,
   `C`, `C_raw`, `S`, `C_df` max difference 0; labels and motion deletes equal;
   `kernel` is the one property that compares unequal, as it does between two
   loads of one file. The reference ended with 31 final neurons, 20 kept and 14
   deleted of 34 candidates, 1 motion delete. If it is not identical, report
   that; do not explain it away.
6. **Nothing else moved.** `git status --short` shows the same four modified
   tracked files as before you started; `git diff --stat -- CNMFe_final_save.m
   ca_source_extraction cnmfe_scripts deconvolveCa utilities` is empty; the
   SHA-256 of `review_engine/CNMFe_final_save_review_ui.diff` still starts
   `D920CB934236C898`; no non-ASCII character in any line you wrote.

If the scratch rig is gone, section 5 of the red-team report and the "Test rig"
section of the earlier brief say how to rebuild it.

## Out of scope

Listed so that you leave them alone, not as a to-do list: red-team findings 4
(candidate numbers after a cross-front-end resume), 5 (the "reshaped
footprints" notice), 6 (labels of split and trimmed cells -- Julian's
decision), 7 (random numbers), 8 (`--pool`), 9 (quit card during the save),
10 (the baseline lead), 11 (a review with no neuron left cannot be saved), 12
(small things); and everything not yet built (score reveal, before / after an
update, delete-all, decisions csv, label preview, journal restore after a
crash). If one of the four changes seems to need any of these, or a file not
named above, stop and say so in the report.

## Constraints particular to this job

- **Do not edit the live `CNMFe_final_save.m`**, the MATLAB sources under
  `ca_source_extraction`, `cnmfe_scripts`, `deconvolveCa`, `utilities`, or the
  script diff. Julian's interactive MATLAB (PID 5444, started 2026-12-08) was
  still open on 2026-12-13 and runs that script from this checkout.
- **The reply file format does not change.** MATLAB reads it and the scripted
  reviewer writes it.
- **The red-team folder is a record.** Read it and run its drivers, but send
  their output to your own folder, and write no file into it.
- **MATLAB: mini sessions only**, one run at a time, each confirmed gone before
  the next. Four MATLAB processes were already running on 2026-12-13 and are
  not yours: PID 5444, and three started 2026-12-09 13:35 (identified earlier
  as the VS Code MATLAB language server; not re-checked).
- **No visible windows.** A plain `view` or `review` opens on Julian's screen.
  The tests and `review --autopilot` run hidden (`review_app.py:139`).
- **This job needs no run of the original MATLAB front end, so no test
  double.** If you find you need one: the doubles shadow `input`, `questdlg`
  and `imfreehand` and exist in the repo only as `.m.txt`; never as `.m` in the
  repo or on a saved MATLAB path.
- Nothing in this job reads or writes `D:\Julian_CNMFe` or the server. Write
  only inside your own scratch folder, the files named under "Where things
  are", and the report folder below.

## What to hand back

A folder `agent/eval/review_ui_fixes_2026-12/` holding `fix_report.md` and the
logs behind it. The report, in this order:

1. One or two sentences: are all four changes in, and did every check pass.
2. Per change: what was edited (file and line), and anything you did
   differently from this brief, with the reason.
3. Per check: the command and the output lines that decide it.
4. What was not done or could not be run.
5. Anything you noticed on the way that is outside the scope, one line each,
   not acted on.

Then add an entry to the status log in the memory file
`project_review_ui_2026-12-09.md` and bring its line in `MEMORY.md` up to date.
The decision to start the real pass is Julian's; the brief for it is not yours
to write.
