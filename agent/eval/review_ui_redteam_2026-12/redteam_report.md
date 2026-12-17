# Red team of the Python review window -- report (2026-12-13)

Brief: `docs/HANDOFF_2026-12-13_REVIEW_UI_REDTEAM.md`. Done on the central
machine, MATLAB R2023b, mini sessions only, every window hidden. Nothing under
`agent/review_ui/`, `agent/review_gui.py`, `review_engine/`, the MATLAB sources or
the live `CNMFe_final_save.m` was edited; nothing was written under
`D:\Julian_CNMFe`; nothing was committed. Everything behind a statement below is
in this folder (scripts at the top level, their outputs as `*.out`, run logs in
`logs/`, decision sets in `specs/`). How to re-run is at the end.

Marks, as the brief asks:

- **REPRODUCED** -- I ran it; the command and the output lines are given.
- **READ ONLY** -- argued from the code, not run. Re-check before acting.
- **COULD NOT TEST** -- with what was missing.

## 1. Verdict

**No-go as the code stands; go for a first real pass on a scratch copy once
findings 1, 2 and 3 are fixed.** All three are in the window (a few lines each);
nothing I found in the MATLAB engine, the file exchange, the pixel order or the
script edit blocks the pass.

- Finding 1 blocks because the pass is meant to try split and trim, and one
  ordinary-looking sequence of the two ends in every neuron deleted and MATLAB
  dead, again on every resume.
- Finding 2 blocks because one stray digit can save the review early, with no
  way back.
- Finding 3 blocks because any error while the window loads a pass leaves both
  sides waiting in silence; the fix is a few lines.

Findings 4 to 7 do not block the pass but change what the two later handoffs
should assume (neuron numbers after a cross-front-end resume, the labels of
edited cells, and what "identical outputs" can mean at full size).

## 2. Findings, most serious first

### Finding 1 -- A trim followed by a split of the same cell can leave an empty footprint; the next update then deletes every neuron and MATLAB crashes, again on resume

**REPRODUCED** (window acceptance: Python, stand-in engine; consequence: real
MATLAB on the mini session, three runs).

Claim it breaks: brief item 1 ("an outline that covers nothing or the whole
footprint"; "what the window SHOWS after a split or trim has to be what MATLAB
will produce"), and the window's own check that a split must leave something.

Where:
- `agent/review_ui/review_app.py:450-456`. The check for "nothing would be
  left" looks at `current_fp(k, ("trim", None))`, the footprint WITHOUT the trim.
  So after a trim, a split is judged against pixels the trim will remove.
- `agent/review_ui/review_app.py:613-631` (end-of-pass card) and `:633-652`
  (reply) do not look at what each kept cell is left with.
- `review_engine/AcornReviewUI.m:287-328` (`apply_pass`) applies whatever it
  is sent.
- The damage itself is in existing code, read but not traced in a debugger:
  `updateTemporal_endoscope.m:37-43` skips a zero-norm neuron, leaving its noise
  level 0, and `:91-93` then divides by it (0 x Inf = NaN in `C`);
  `utilities/HALS_spatial.m:29-37` multiplies every footprint by that NaN row and
  `max(0, NaN)` is 0, so every footprint becomes zero;
  `updateSpatial_endoscope.m:60` deletes them all; `MergeNeighbors.m:60` then
  calls the MEX `graph_connected_comp` on an empty matrix.

Scenario: on one cell, trim to the core (`t`, outline, Enter); then split the
core off (`s`, an outline that holds everything the trim keeps but not the whole
footprint, Enter); do not delete the cell. In the viewer order (split first, trim
second) the window refuses; in this order it accepts.

What happened:
1. Window (`py_window_attacks.py`, part B; output `py_window_attacks.out`):
   ```
   trim accepted: True
   split accepted: True  (preview said: split #1: the 117 px inside the outline (71% of the footprint's weight) would become a NEW neuron ...)
   what the cell keeps after BOTH edits (model.current_fp): 0 pixels, weight 0.000  -> EMPTY FOOTPRINT ACCEPTED
   end-of-pass card: End the footprint pass? | warns about an empty cell: False
   reply 1: split_ids [1.0], trim_ids [1.0], del_ids []  (the cell is KEPT)
   ```
   The next pass shows the empty neuron as an ordinary candidate (old trace, no
   outline, no warning); the window itself does not fail on it (part C).
2. MATLAB, window path, "Intermediate Update: Yes" (run `r2_zero`, decision set
   `specs/spec_r2_zero.json`, log `logs/r2_zero_engine_log_head.txt`):
   ```
   [review window] pass 1 applied: 0 delete(s), 0 of them motion; 1 split(s) -> 1 new neuron(s), 1 trim(s).
   [checkpoint] saved after stage 1 (36 neurons).
   --- Intermediate update (temporal + spatial, no BG re-estimation) ---
   [delete] K=35 idx=[1 2 3 ... 35]
   Access violation detected ...  graph_conn_comp_mex.mexw64 ... MATLAB is exiting because of fatal error
   launcher exit code: 3221225477
   ```
3. Resume from that checkpoint, this time skipping the intermediate update (run
   `r2_zero_resume`): the review goes on through the video pass, then the final
   update, which is not optional, deletes all 35 neurons and MATLAB crashes the
   same way. The checkpoint holds the empty neuron, so every resume ends there
   unless the reviewer deletes that neuron in a pass first, or starts over.
4. The original script with the MATLAB viewers, same split and trim (run
   `r2_zero_frontend`): the same two lines, the same crash. So the cause is not
   new; the window is where it is now a mouse drag away, and where a guard
   belongs. In the MATLAB viewer the simpler cases (a split outline around the
   whole footprint, or around nothing) do the same and are not guarded at all;
   the window does refuse those two.

Consequence: lost work. No wrong output file is written (MATLAB dies before the
save), but the pass and everything since the last checkpoint are gone, and the
session is in a crash loop that the window explains only as "MATLAB stopped
before the review was saved (exit code 3221225477)".

Proposed fix, three layers, the first is the blocker:
1. Window: in `finish_outline`, judge a split by what the cell keeps after ALL
   its edits (`self.m.current_fp(k, (kind, mask))` has a positive pixel), and a
   trim likewise. In `_ask_end_pass`, refuse to end the pass while a cell that is
   not marked delete has an empty `current_fp`, naming it.
2. Engine: in `AcornReviewUI.pass`, after `apply_pass`, delete any column with
   no positive pixel and say so in the log (and tell the window in the next
   state), so that no reply can put an empty footprint in front of an update.
3. Later, as a decision of its own because it changes the remote reviewers' path
   too: make the update tolerate a zero-norm neuron and an empty set.

Commands:
`<PYTHON_EXE> py_window_attacks.py`;
`rt_run.py window r2_zero <scratch>\engine_inst specs\spec_r2_zero.json`;
`rt_run.py window r2_zero_resume <scratch>\engine_inst specs\spec_r2_resume.json --resume-from r2_zero`;
`rt_run.py frontend r2_zero_frontend <scratch>\orig_inst specs\spec_r2_zero_matlab.json`.

### Finding 2 -- A digit typed while the window waits for MATLAB can answer the "Final Check" card with "Save now"

**REPRODUCED** (Python, stand-in engine, the window's real key handlers).

Claim it breaks: the plan's "closing a card never counts as an answer" intent --
an answer nobody meant to give.

Where: `agent/review_ui/review_app.py:1049-1055` (a card takes every key; a
digit answers it once the card is `CARD_GUARD` = 0.6 s old, `:91`). While MATLAB
computes, the last neuron set stays on screen and the viewer keys work, among
them "12 Enter = jump to candidate 12" (`agent/review_ui/app.py:710-714`).

Scenario: after "Manual Merge: Skip" MATLAB runs the final update (minutes at
full size). The reviewer browses the set and types `13` to jump. The "Final
Check" card arrives between the two digits; its buttons are
`[1] Delete neurons  [2] Merge neurons  [3] Save now`.

Output (`py_digit_answers_card.out`):
```
typed '1' -> 'jump to candidate: 1  (Enter to go, Esc to cancel)'
card up: 'Final Check' with buttons ['Delete neurons', 'Merge neurons', 'Save now']
typed '3' 0.7 s after the card appeared -> the engine got: ['ask final_check: Save now']; engine result: done
```

Consequence: with MATLAB as the engine, "Save now" writes `labels.mat` and every
output and clears the checkpoint. The review is over; changing anything means a
whole new review over "Existing review found -> Overwrite". The same mechanism
answers "Existing review found" with `[1] Overwrite` at start-up, though nobody
is likely to be typing then.

Proposed fix: no digit shortcut on a card that MATLAB put up while the window
was in "waiting" (mouse only, or a letter that is no navigation key), or at
least none on cards whose answer cannot be taken back ("Final Check",
"Existing review found"); and clear the pending jump digits when a card appears.

Command: `<PYTHON_EXE> py_digit_answers_card.py`.

### Finding 3 -- When the window fails to show a request it never looks at it again: both sides wait for ever

**REPRODUCED** (Python, stand-in engine, window hidden but not on autopilot).

Claim it breaks: brief item 5, "who is allowed to conclude the other side is
dead" -- here neither does.

Where: `agent/review_ui/review_app.py:184-186`. `seen_seq` is set BEFORE
`_begin_request` runs; an exception in it is caught at `:197-199`, printed as one
"WINDOW ERROR" line, and the request is skipped from then on. The mode stays
"waiting", the heartbeat goes on, so the engine waits too.

Scenario used to trigger it: the reviewer deletes every neuron in pass 1 (an
all-junk session). The script still opens the video pass, now with zero neurons
(the MATLAB viewer simply returns). `ReviewModel` cannot be built for zero
neurons (`agent/review_ui/model.py:44`).

Output (`py_lost_request.out`):
```
the engine's pending request: pass 4 with n = 0
window mode: 'waiting'; banner: 'REVIEW - waiting for MATLAB'; a card is up: False
WINDOW ERROR lines in the text output: 1; the last: WINDOW ERROR: ValueError: cannot reshape array of size 0 into shape (0,newaxis)
5 s later: mode 'waiting', engine waiting True, reply written: False
```
(On autopilot the same case ends the run with exit code 1: `py_zero_neurons.out`.)

Consequence: lost work in the general case (any failure while loading a pass
or a merge step leaves a window that looks like it is waiting for MATLAB; the
only way out is to quit, after which MATLAB gives up 600 s later). For the
zero-neuron trigger itself nothing more is lost, see finding 11.

Proposed fix: mark a request as seen only after its handler succeeded; on a
failure show a card with the error and two buttons, "Try again" and "Stop
MATLAB". Separately, answer a pass with zero neurons at once with an empty reply.

Commands: `<PYTHON_EXE> py_lost_request.py`; `<PYTHON_EXE> py_zero_neurons.py`.

### Finding 4 -- A review started in the MATLAB front end and resumed in the window shows wrong candidate numbers for almost every neuron, and says so only in MATLAB's log

**REPRODUCED** (real MATLAB, mini session).

Claim it breaks: brief items 4 and 6 (a review started in one front end and
resumed in the other); the comment at `review_engine/AcornReviewUI.m:74-84`
("exactly one of two things has happened").

Where: `AcornReviewUI.resume`, `:132-160`. Without a stored id file for the
checkpoint's stage it calls `sync` against the ORIGINAL review set (`:158`). The
checkpointed set has been re-ordered by `orderROIs('mean')`
(`CNMFe_final_save.m:426`) AND updated, so `sync` takes the order-preserving
branch (`match_in_order`, `:376-417`) on a set whose order was not preserved. The
same fallback runs when a window review was continued in MATLAB for a stage or
two and then comes back.

Scenario: original script and MATLAB viewers through pass 1 and the
intermediate update (checkpoint stage 2), stopped; then the window path with
"Resume". Truth: the same decisions through the window path from the start,
whose ids I checked against the logged lineage (section 3).

Output (`logs/cmp_resume_ids_r4.out`, `logs/r4_resume_engine_log_head.txt`):
```
[review window] no stored neuron numbers match the checkpoint of stage 2; matching the footprints to the original review set instead.
same neuron set (A identical, K 32 vs 32): True
ids after a MATLAB-started review is resumed in the window: 29 of 32 columns carry a wrong id
true ids  : [17, 1, 12, 3, 5, 34, 7, 19, ...]
shown ids : [1, 2, 3, 4, 5, 6, 7, 8, ...]
columns shown as 'new, not traceable' (id > 35): 0; true number of split-made columns: 1
columns with sim < 0.60 (the window's 'reshaped' warning): 0
```

Consequence: display only, but misleading. The number on screen is the one the
reviewer looks up in `review_report.pdf` and the red guide, and the one the
journal records. A keep, delete, split or merge still lands on the neuron shown:
within one request the ids are only labels of the exported columns, the window
refuses a state whose ids are not unique (`protocol.py:238`), and MATLAB maps
them back with the same vector (`AcornReviewUI.m:199`, `:256`).

Proposed fix: in the fallback, match by footprint similarity one to one over
the whole set (not in order), export the real similarity, and put a standing
line in the window ("numbers after a review resumed from MATLAB are matched by
footprint and may be off"). Until then: do not resume a MATLAB-started review in
the window if the numbers matter.

Commands: `rt_run.py frontend r4_front <scratch>\orig_inst specs\spec_r4_front_matlab.json`;
`rt_run.py window r4_resume <scratch>\engine_inst specs\spec_r4_resume.json --resume-from r4_front`;
`<PYTHON_EXE> cmp_resume_ids.py <scratch>`.

### Finding 5 -- The "MATLAB's last update reshaped N footprints" notice cannot fire after the main-sequence updates: the similarity sent to the window is always 1.0

**REPRODUCED** (real MATLAB, mini session).

Claim it breaks: the plan's "weak matches are flagged"; brief item 4.

Where: `AcornReviewUI.checkpoint`, `:112-130`, calls `sync` right after an
update, which computes the real similarities; the next `pass` or `merge` calls
`sync` again (`:183`, `:235`), now on an unchanged set, and overwrites them with
1.0. The window's notice reads that value (`review_app.py:354-360`, threshold
0.60). Only a video pass that follows an update inside the final loop, with no
checkpoint between them, still gets real values (READ ONLY for that case).

Output (`logs/sim_check_r1_window.out`; run `r1_window`):
```
request 0004 merge K  32: sim min 1.000000, max 1.000000 ... | true cosine to the same id in the previous exported set: min 0.000, below 0.999: 31, below 0.60: 8
request 0005 pass  K  30: sim min 1.000000, max 1.000000 ... | ... below 0.60: 4
request 0009 pass  K  29: sim min 1.000000, max 1.000000 ... | ... below 0.60: 2
```

Consequence: display only. The reviewer is not told which cells an update
changed strongly, which is also the one hint the window gives about cells that
are about to lose their keep label (finding 6). It also hid finding 4.

Proposed fix: keep the similarities of the last update until the next update
(do not overwrite them on an exact match), or better, export the cosine to the
ORIGINAL candidate, which is the quantity the label rule uses.

Command: `<PYTHON_EXE> sim_check.py <run>\.review_ui`.

### Finding 6 -- Labels of split, trimmed and merged cells: what the unchanged rule gives them, and how rare a mismatch is today

Mixed: the rule is **READ ONLY**, the numbers are **REPRODUCED** / measured.

Claim it touches: brief item 8.

The rule (`CNMFe_final_save.m:672-692`, unchanged): a review candidate is
labelled keep when a final footprint matches it at cosine above 0.60, one to
one, final neurons claiming in column order. For a footprint cut by a mask the
cosine is the square root of the share of SQUARED weight that is left. So, before
any update moves anything:

| Edit | Label of the candidate |
|---|---|
| Trim | keep while more than 36% of the squared weight is kept, else delete, although the reviewer kept the cell |
| Split, cell keeps more than 36% (squared) | keep, through the cell |
| Split, cell keeps less, one part has more than 36% | keep, through that part |
| Split into pieces none of which has 36% | delete, although every piece was kept |
| A part made by a split | has no candidate and no label; it is a saved neuron the classifier never sees |
| Merge | the merged neuron claims ONE of its candidates (whichever it resembles more, if above 0.60); every other member is labelled delete |
| Split, then the rest motion-deleted | the motion tag is matched with what the split LEFT (`viewNeurons.m:188-192`); below 0.60 it is dropped silently (`CNMFe_final_save.m:713-718`); seen in the earlier session's run: "1 tagged, 0 matched" |

The window reports the share of weight, not of squared weight
(`review_app.py:466-474`), so its message does not tell the reviewer which side
of the threshold an edit lands on. Example from the non-square run
(`logs/label_rule_on_edits_ns.out`): a split that leaves the cell 43% of the
weight leaves it 36% of the squared weight, cosine 0.60, exactly on the edge.

What the mini sessions show (`logs/label_table_*.out`): in the two runs, 10 of
27 and 8 of 28 candidates that are still in the final set are labelled delete,
edited or not, and both trimmed cells of the second run are among them although
the trims alone leave cosine 0.96 and 0.98. That is the 2000-frame crop: the
updates move footprints far more than on a real session. Do not read rates off
the mini session.

How often it bites today, measured read-only on real sessions
(`label_gap_real_sessions.out`): all 41 finished sessions that have a
`review_meta.txt` (all vCA1), 1,449 saved neurons, 1,447 keep labels. **2 saved
neurons without a keep label, 0.1%**; 39 of 41 sessions have none. (The count
cannot see the reverse error, a deleted candidate labelled keep.) So today the
rule and the reviewers' intent agree almost always, and splits or strong trims
are, at most, that rare. Every split made in the window adds one saved neuron
without a label, and every strong trim or three-way split flips a kept
candidate to delete. This is a new kind of label noise, not more of an old one.

Consequence: wrong label (classifier training), only once sessions reviewed
with split or trim are ingested. The scratch-copy pass ingests nothing.

Proposed decision (Julian's, before such a session is ingested): what a split
or trimmed candidate should be for training -- keep, delete, or left out. The
window can already say what the rule will do: show the cosine to the original
candidate in the edit preview and on the end-of-pass card ("label preview" in
the plan, not built).

Commands: `<PYTHON_EXE> label_table.py <run folder>`;
`<PYTHON_EXE> label_rule_on_edits.py <run>\.review_ui 1`;
`<PYTHON_EXE> label_gap_real_sessions.py`.

### Finding 7 -- The two front ends do not draw the same random numbers after a merge step, and a resumed run does not draw the ones an uninterrupted run draws; outputs were still identical in the case I could make

**REPRODUCED** for the mechanism; no difference in any saved number observed;
frequency on real data is an **estimate**.

Claim it qualifies: brief item 9, and every "identical outputs" statement.

Where:
- `deconvolveCa/functions/estimate_time_constant.m:62-64` draws `randn` when the
  estimated decay root is negative (for the sessions' `ar1` model: a trace with
  negative short-lag autocovariance).
- The real merge figure draws too: `cnmfe_manual_merge.m:7` calls
  `overlapA`, which calls `randi(6, 1, K)` (`Sources2D.m:717`), merge or no
  merge. The window path never calls it.
- The test double that stood in for the merge figure in the earlier equivalence
  runs (`review_engine/dev_tools/double_cnmfe_manual_merge.m.txt`) leaves that
  set-up out. So "MATLAB front end = window, max difference 0" was shown against
  a front end that consumes fewer random numbers than the real one.

What I ran (same decisions, `specs/spec_r1*.json`, instrumented copies that
print every draw; `logs/rng_lines_r1.txt`):
```
r1_window                  [rng] lt0 n=1 first=0.5376671395   (5 draws, in the post-merge update)
r1_frontend (old double)   [rng] lt0 n=1 first=0.5376671395   (the same 5)
r1_frontend_realsetup      [double] real set-up statements run: overlapA drew 32 random colours
                           [rng] lt0 n=1 first=-1.068870458   (5 different draws)
```
`logs/compare_r1.log`: all three runs give the same outputs all the same (`A`,
`C`, `C_raw`, `S`, `C_df` max difference 0, labels equal, six text files
byte-identical). The draws hit a neuron I had made on purpose by merging two
unrelated cells; I did not find out why its random start left no trace (most
likely it deconvolves to zero either way).

How often on real traces (`rng_branch_estimate.out`, a Python port of the
estimator on saved `C_raw.txt`, read-only; the port gives a negative root for
53% of pure-noise traces, as it should): 0 of 506 traces in three pending review
sets, 0 of 272 kept traces in ten finished sessions. The trace MATLAB hands the
estimator inside an update is not the saved one, so this says such traces are
rare, not that no update ever draws.

Consequence: none on outputs that I could show. For the later full-size
comparison (replaying a window review through the MATLAB viewers): bit-identical
outputs are the likely result but cannot be the pass criterion, because the
first draw after a merge figure, or after a resume, comes from a different
place in the stream. Resume is argued from the same mechanism, not run (READ
ONLY): a resumed MATLAB starts its stream at the beginning.

Proposed fix for the comparison, not for the product: use the instrumented
copy (`make_inst_root.py`), state the number of draws on each side, and require
identity only when it is zero on both; otherwise compare with a tolerance. For
the doubles: put the figure's own set-up statements back
(`make_inst_root.py --real-merge-setup` does it).

Commands: `rt_run.py window r1_window <scratch>\engine_inst specs\spec_r1.json`;
`rt_run.py frontend r1_frontend <scratch>\orig_inst specs\spec_r1_matlab.json`;
`rt_run.py frontend r1_frontend_realsetup <scratch>\orig_inst_realsetup specs\spec_r1_matlab.json`;
`<PYTHON_EXE> rng_branch_estimate.py`.

### Finding 8 -- `review --pool N` makes the background step run serially at full size

**READ ONLY.**

Where: `agent/review_ui/engine.py:55-56` opens `parpool('Processes', N)` before
the script; `CNMFe_final_save.m:317-329` uses a thread pool for the ring gather
only when no pool exists, and "a process pool is left alone -> serial"
(`:354-362`, which the script's own comment times at about 35 minutes on a
15,149-frame session). Every test driver so far passed a pool of 4, and the
mini session has no `Ybg_weights.mat`, so this path has never run in either form.

Consequence: time only. Proposed: do not pass `--pool` for the real pass; drop
the option or open the pool after the background step.

### Finding 9 -- "Stop MATLAB and close" during the save does not stop the save, while the card says a resume will be offered

**READ ONLY.**

Where: the engine looks for `abort.flag` only when it writes or waits for a
request (`AcornReviewUI.m:442-458`, `:521`). After "Save now" the next such
point is `ui.done` at the very end (`:278-283`), after `labels.mat`, the outputs
and the checkpoint removal. The quit card (`review_app.py:1102-1111`) promises
"starting the review again offers to resume there".

Consequence: display only (the review IS saved; the next start asks "Existing
review found" instead). Proposed: after "Save now" was answered, the quit card
should say that MATLAB is saving and cannot be stopped.

### Finding 10 -- Julian's lead, "some of the baseline trace computation was a little strange"

**COULD NOT TEST** which panel or cell was meant (not recorded). Three things
that a `--fake` run with edits on 091526-pnb106 does show, measured read-only on
that session (`baseline_lead.out`); my guess is the first.

1. After a merge in `--fake`, the next pass shows for the merged cell a raw
   trace, a denoised trace and an S row that come from three different places
   (`fake_engine.py:223-236`): the fitted raw trace; the survivor's OLD denoised
   trace (correlation with the new raw trace 0.82 and 0.35 for the session's two
   suggested pairs); and an S row that is a copy of the raw trace -- non-zero in
   100% of frames and negative in 29% and 44% (1.2% non-zero, never negative
   before). Drawn scaled to its maximum under the trace, that S row is a second
   noisy trace along the bottom of the panel. With MATLAB as the engine this
   never reaches the screen: an update runs after every merge before any pass.
2. The merge screen draws each picked trace minus its own median, over its own
   noise (`merge_panels.py:258-283`). Two components of one cell then do not lie
   on each other: peaks 24 against 8 noise SD for one suggested pair, resting
   levels 0.87 against 0.34 SD below zero for the other. The MATLAB figure
   divides each trace by its maximum, so both peak at 1.
3. In the default units the zero line is the trace median, not CNMF-E's
   baseline: median 0.31 SD above it over the 104 candidates, 0.70 SD at the
   90th percentile, 5.83 SD for candidate #75 (a cell whose denoised trace never
   returns to zero). The denoised trace at rest is drawn that far below zero.

None of this is a wrong computation in the engine. If the first is what was
seen, it answers "was that fake pass recomputing things properly": it was not,
and cannot.

### Finding 11 -- A review in which every neuron is deleted cannot be saved (existing behaviour, both front ends)

**REPRODUCED** in the original MATLAB front end (run `r5_delall_frontend`,
`logs/r5_delall_frontend_log_tail.txt`): with zero neurons the final update ends
in `Error using bsxfun ... Sources2D/quickMerge (line 48)`, exit code 1, no
`labels.mat`. Not caused by the window; found while chasing finding 3. An
all-junk session has to keep one neuron today. For a separate decision.

### Finding 12 -- Small things

- **REPRODUCED** (`ports_compare.out`): for a footprint in several pieces the
  window outlines only the longest piece (`contours.py:56`); MATLAB's
  `get_contours` returns all of them. Worst case on the non-square mini session:
  95% of MATLAB's outline points within 9.9 px for one neuron (0.24 px typical).
  Display only; a click inside the other piece is "inside no outline".
- **READ ONLY**: the engine never re-reads `lock.json`. A second `review` on the
  same session is refused only when `tasklist` shows the first engine's pid as
  MATLAB (`engine.py:88-99`, `:132-137`). If that look-up fails, or in the
  seconds before the first engine has written `engine.json`, a second engine
  starts; the first then waits for replies the new window never writes and is
  kept alive by the new window's heartbeat. Proposed: the engine compares the
  lock's token on every heartbeat and stops when it changed.
- **READ ONLY**: a pid in a stale `engine.json` that now belongs to another
  MATLAB (the interactive one, a watcher job) makes `review` refuse with "an
  engine is already running ... MATLAB pid N. Stop it first". `stop` cannot stop
  it; the message invites killing the wrong process. Proposed: compare the
  process start time with `engine.json`'s `started`.
- **READ ONLY**: the engine decides the window is gone from the age of
  `window_alive.txt` alone (`AcornReviewUI.m:525-529`). That is wrong whenever
  the window is alive but did not write for 600 s. On this machine sleep is off
  on mains power (measured: `powercfg`, "Sleep after" 0), so the obvious case
  does not arise here; it will on a laptop.
- The split-made neurons are announced as "could not be traced back to a review
  candidate" (`protocol.py:281-283`). True, but it reads like a fault.

## 3. Attacked and found sound

Each line says how it was tested. "Identical" means: `A`, `C`, `C_raw`, `S`,
`C_df` max difference 0, `labels` and `motion_delete` equal, the six text files
byte-identical, `Coor`, `spatial_footprints`, `Cn` equal (the tool is the earlier
session's `compare_runs.m`; `kernel`, a function handle, compares unequal as
before).

**Pixel order on a non-square frame (brief item 3).** Three independent tests.
- I built a non-square mini session, 160 rows x 224 columns, 34 neurons, 2000
  frames, cropped read-only from 091526-pnb106
  (`matlab_helpers/make_mini_session_ns.m`). The outlines went to the MATLAB
  viewers in MATLAB's own rows and columns, read off `ind2sub` in MATLAB
  (`logs/make_ns.log`), and to the window path as image rows and columns; no
  code of the window sits between the two. Three splits (two of one cell), two
  trims, a delete, a motion delete, the intermediate update, a merge; outlines
  reach column 224. Result: identical (`logs/compare_ns.log`), and one merge log
  equal.
- The same decisions through the real window, hidden, on autopilot, reading the
  non-square movie from the `.mat`: identical (`logs/compare_ns_gui.log`); its
  orientation check said "OK -- non-square frame; median r 0.82 over 8 cells".
- From the screen to the pixel column (`py_window_attacks.py`, part A; 96 x 150
  synthetic frame): the figure was rendered, the bright cell located in the
  rendered pixels of the clip panel, real matplotlib mouse events sent there
  (screen pixels only), and the column that would go to MATLAB decoded with
  plain column-major arithmetic instead of `orient.py`. The event landed 0.13 px
  from the cell's true centre; the pixels sent were centred 0.00 px from it.
  The existing tests hand the window events with the data coordinates already
  filled in; this one does not.
- Not covered: a person's hand on a real mouse, and a real session's `.tif`
  against its `.mat` (the earlier session's check on pnb106 stands).

**A pass is applied as the viewers apply it (item 1).** Read: trims are applied
after the loop in both, so the order of a split and a trim of one cell cannot
matter; a second trim replaces the first in both; a motion tag after a split
takes what the split left in both. Run: the non-square comparison above; and the
window's previews against MATLAB's footprints (`preview_vs_matlab.out`, read-only
on the earlier session's run with 4 splits and 2 trims): max difference 4.6e-07
(float32 rounding) over the edited cells, the four new neurons and the 29
untouched ones.
The order in which splits of DIFFERENT cells are made decides only the column
order of the new neurons: an exact row permutation, no number changed
(`logs/compare_ns.log`, second block, and the permutation check). The MATLAB
doubles make splits in viewer order, the scripted window in the order listed;
a replay has to use the same order or compare up to that permutation.

**A merge is applied as the figure's merge button and FINISH apply it (item 2).**
Read against the five scripts; run in the comparisons above (merge logs equal).
Where the window differs it is on purpose and safer: the figure's "cancel" does
not restore `S` (`cnmfe_manual_merge_cancel.m:1-3`), a cell can be put in two
groups, "merge" with one cell picked rescales it and overwrites its `S`, and
closing without FINISH keeps the merge but not the deletes. The window can do
none of these, so a review that used them in MATLAB has no equivalent.

**"An update only removes columns, it never re-orders them" (item 4).** Read:
every removal in `quickMerge.m:116`, `MergeNeighbors.m:110`,
`updateSpatial_endoscope.m:60`, `trimSpatial` and `compactSpatial`
(`Sources2D.m:504`, `:519-520`) goes through `Sources2D.delete`; a merge writes
into the lowest column of its group (`quickMerge.m:99`); `orderROIs` is called
once, before the first pass. Run: with an instrumented copy that logs every
`delete` and the one `orderROIs`, the true lineage of every column was replayed
from the log alone and compared with the ids the engine exported: equal at all 7
requests of two runs, across four updates that removed four columns between
them (`logs/check_ids_*.out`). Not stressed: many stacked near-duplicates merging in
one update; there the id of a merged neuron can be its partner's (the alignment
takes the more similar ancestor), which changes only the number shown.

**The number on screen is the report's number.** On 091526-pnb106, read-only:
the 104 columns of `review_neuron.mat` are the footprint file's rows for the
numbers the window gives ids 1 to 104 (smallest cosine 1.000000;
`numbering_check.out`).

**The script edit, default path (item 6, claim A).** Original script against
edited script, both with the MATLAB front end and `REVIEW_UI` unset, same
scripted dialogs (`review_engine/dev_tools/spec_a.json`: three video passes,
intermediate update, a final-loop delete):
identical; no `.review_ui` folder, no `ui:` line in `review_meta.txt`
(`logs/compare_r6.log`). R2023b only, no merge step in that set. Read: the diff
applies cleanly to the live script and gives the scratch engine script byte for
byte; the edited script has one `questdlg(` left, inside `review_ask`; the new
default-path statements need nothing newer than R2016b; the live checkout is
refused as an engine root (`script_has_hooks` False). Claim B holds with two
additions: finding 7 (random numbers) and finding 8 (`--pool`).
Picture outputs under `-batch` have the sizes of a real interactive review's
(`ROIs.jpg` 875 x 656, per-neuron images 1600 x 800).

**The window's ports (item 7).** MATLAB computed its own answers on the
non-square mini session (`matlab_helpers/ports_ref.m`); `ports_compare.out`:
`find_trace_transients` peaks and onsets equal for 34 of 34; centre of mass
within 8.5e-14 px of `estCenter`; the 80%-energy outline within 0.24 px
(typical 95th percentile) apart from finding 12; and the row the save zeroes in
`C_df.txt` predicted correctly in 2 of 2 finished runs. The label groups behind
`reference/vCA1.json` recounted from the 43 sessions' `labels.mat`: 7,174
candidates, 1,611 keep, 118 motion, as the file says
(`reference_recount.out`). Not checked: the display dF/F against `C_df.txt` (the
earlier session's 158 of 158 within 2% stands), the event detector against
`features.event_features_b` beyond the existing test, the ranges themselves.

**The seven Python test files** pass here as reported: 18 / 46 / 97 / 70 / 85 /
48 / 24. The NumPy deprecation warning is the protocol TEST's own `float()` of a
1 x 1 array (`test_review_ui_protocol.py:101`, `:108`), not the window's code.

**The file exchange (item 5), read, plus what the runs showed in passing.**
Every file either side reads is written under another name and renamed, the
state before its request. A request of an earlier engine is ignored by token; a
restarted engine continues the numbering, so no reply or journal can be taken
for a new request's. A MATLAB crash reaches the driver at once as the launcher's
exit code (3221225477 above). A resume took the stored ids ("resumed with the
neuron numbers stored at stage 1"). The window never concludes MATLAB is dead
from a missing heartbeat, only from the process ending, so a long update cannot
be mistaken for a dead engine; `review_gui.py status` does print the heartbeat
age, which during an update reads minutes.

**The stand-in engine as evidence (item 10).** It is sound for what the tests
use it for: which ids, masks and groups leave the window. Nothing a person sees
in `--fake` after an edit is evidence about traces, baselines, updates or
labels: its update only re-sorts (which real updates never do), a delete leaves
the neighbours' traces alone, a merged cell is finding 10, its labels are by id
and not by the cosine rule, and its similarity is always 1.

## 4. Not done

- Anything at full size: memory, timing, the `Ybg_weights.mat` fast path and its
  thread pool under `-batch` (the mini sessions have no weights file, so every
  run took the slow background path), a 15,000-frame update, a 150-neuron pass.
- A visible window with a person at the keyboard and mouse.
- MATLAB R2017b / R2022b for the default path (not installed here).
- Finding 7's resume case, and any case where a random draw changes an output.
- Why finding 1's NaN arises exactly where I say (read, not traced).
- The heartbeat across a sleep or a clock change; antivirus holding a file
  during a rename; a full disk.
- The journal restore (cannot be reached: no window can attach to a running
  engine), delete-all (`D`), the score reveal, before / after an update.
- BLA and DG_AL sessions; the `view` command beyond the existing tests; the
  kept-cell ranges as statistics.

## 5. How to re-run

Scratch root used: `%TEMP%\claude\s\011395758387\scratchpad\rt` (gone after a
reboot or a temp clean-up). To rebuild: copy the earlier session's
`phase2\engine_root`, `phase3\root_orig` (as `root_orig`), `phase3\doubles`
(as `doubles`) and `phase2\sessions\mini_pnb106_a` into it -- or rebuild those
from `review_engine/dev_tools/` as the brief describes -- then:

    set RT_SCRATCH=<scratch>
    <PYTHON_EXE> make_inst_root.py <scratch>\engine_root <scratch>\engine_inst
    <PYTHON_EXE> make_inst_root.py <scratch>\root_orig  <scratch>\orig_inst
    <PYTHON_EXE> make_inst_root.py <scratch>\root_orig  <scratch>\orig_inst_realsetup --real-merge-setup
    <PYTHON_EXE> rt_run.py window   <run name> <scratch>\engine_inst specs\<spec>.json        [--session <scratch>\sessions\mini_ns] [--resume-from <run>]
    <PYTHON_EXE> rt_run.py frontend <run name> <scratch>\orig_inst   specs\<spec>_matlab.json [--session ...]

`rt_run.py` copies the session into `<scratch>\runs\<run name>\`, runs one MATLAB
and waits until its worker is gone. The instrumented copies only add print
statements (`[rng]`, `[delete]`, `[order]`); the test doubles exist as `.m` only
in the scratch `doubles` folder. The non-square session:
`matlab_helpers/make_mini_session_ns.m` (source rows 143-302, columns 87-310,
frames 11001-13000). The Python-only scripts (`py_*.py`, `baseline_lead.py`,
`label_gap_real_sessions.py`, `rng_branch_estimate.py`, `ports_compare.py`,
`preview_vs_matlab.py`) take no scratch root or name their inputs in their
headers; the last two read files that are in scratch.

MATLAB runs made: 15 reviews on mini-session copies and 8 short calls (compare,
build, export), one at a time, each confirmed gone before the next. Left alone:
the interactive MATLAB (pid 5444) and `091526-pnb99-442um`.
