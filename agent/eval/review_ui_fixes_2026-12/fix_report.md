# Fixes after the red team of the Python review window -- report (2026-12-13)

Brief: `docs/HANDOFF_2026-12-13_REVIEW_UI_FIXES.md`. Done on the central
machine, MATLAB R2023b, mini sessions only, every window hidden. Nothing was
committed; the branch is still `valence-pnb99-mincorr060-2026-12-08`. Every
output quoted below is in `logs/` next to this file and was produced by the
code as it stands now (SHA-256, first 16: `review_app.py` `F6DFC71AAED33443`,
`fake_engine.py` `6E6DA8823208ECD4`, `AcornReviewUI.m` `9236B383E8FDA055`).

`<PY>` = `PYTHON_EXE` from `agent/local_config.py`
(`C:\ProgramData\anaconda3\envs\valence\python.exe` here).
`<FX>` = my scratch root,
`C:\Users\julia\AppData\Local\Temp\claude\s\470017950079\scratchpad\fx`
(gone after a reboot or a temp clean-up).

## 1. Result

All four changes are in, and all six checks pass. One caveat on check 3: the
red team's `py_lost_request.py` no longer shows the fault, but its own last
line still prints `reply written: False`, because after the fix it is looking
at the NEXT request (see check 3); the reply to the zero-neuron pass is shown
by a new test instead.

## 2. The changes

Files edited: `agent/review_ui/review_app.py`, `agent/review_ui/fake_engine.py`,
`review_engine/AcornReviewUI.m`, and the two test files. `app.py`, `model.py`,
`protocol.py`, `scripted.py` and the script diff are unchanged (hashes in
`logs/check6_nothing_else_moved.txt`).

### Change 1 -- no edit may leave a kept cell with an empty footprint

- Part a, `review_app.py:554-565` (in `finish_outline`): after the two existing
  refusals, an outline is refused when `current_fp(k, (kind, mask))` -- the cell
  after ALL its edits plus this one -- has no positive pixel. For a split with a
  trim standing the message is: "with the trim already drawn for #N, nothing of
  the cell would be left: everything that trim keeps is inside this outline.
  Cancel the trim first (Esc, then T) or split off a smaller part -- draw again,
  or Esc to cancel". ("Esc, then T" because `T` is not taken while an outline is
  open.) A refused outline leaves `draw["mask"]` empty, so Enter has nothing to
  accept: nothing reaches `model.edits` or the journal.
- Part b, `review_app.py:722-749` (`_emptied_kept`, and the top of
  `_ask_end_pass`): while a cell that is not marked delete or motion has no
  positive pixel left, `e` puts up a card "The footprint pass cannot end yet"
  that names the candidate number(s), says what to do, and has one button,
  "Back to the pass". The same line goes to the text pane.
- The guard is in the window only; `protocol.reply_pass` is untouched.

Done differently / added:
- `review_app.py:1335-1336`: the autopilot now raises when "End the pass" cannot
  be chosen. Without it a scripted run that met the new card would leave a
  hidden window waiting for ever (it ignored the return value before).

### Change 2 -- an empty footprint never reaches an update

- `review_engine/AcornReviewUI.m:224-243`, 20 added lines at the end of `pass`,
  nothing else in the file changed (`diff` against the red team's copy of the
  original shows only `223a224,243`). Columns of `neuron.A` whose squared norm
  is 0 are removed with `neuron.delete`, the same entries of `obj.ids` and
  `obj.sim` are dropped, `obj.A_ref` is refreshed, and one line is printed:
  `  [review window] pass N: K neuron(s) left with an empty footprint by its split / trim, removed before any update: id [...]`.
  When no column is empty the only statement that runs is the test itself,
  which reads `neuron.A` and changes nothing.
- Mirror: `fake_engine.py:210-221` (`do_pass`), plus a new `emptied` list on the
  engine and in its `result` (`:92`, `:323`).

Done differently:
- The test is `full(sum(neuron.A.^2, 1)) == 0`, not "no non-zero entry". It is
  the same thing for any real footprint, and it is literally the condition the
  update trips on (`aa(k)==0`, the diagonal of `A'*A`), so it also covers
  entries too small for their squares to be non-zero.
- The block sits after the "pass N applied" print, not between the id
  bookkeeping and that print. Reason: the existing lines stay exactly as they
  were, and the log reads "applied", then "removed".

### Change 3 -- a number key cannot answer a card that cannot be taken back

- `review_app.py:92-95`: `MOUSE_ONLY_ASKS = ("final_check", "existing_review")`.
  `_show_ask` (`:347-349`) passes `mouse_only` by the request's `key`.
- `show_card` (`:291-324`): new argument `mouse_only`; such a card's buttons
  carry no `[n]`. Every card clears the pending jump number (`:299-301`).
- `handle_key` (`:1192-1202`): a digit on a mouse-only card answers nothing at
  any age and prints "'<title>' is answered with the mouse: click one of its
  buttons (number keys are switched off for this question)". Every other card
  keeps its number keys and the 0.6 s guard.
- No existing test answered a card with a digit, so no test had to change.

Added: when a card drops a typed jump number it says so in one line ("jump to
candidate 1: dropped, a question came up"), so the number does not vanish
silently.

### Change 4 -- a request that failed to show is shown again

- `_open_request` (`review_app.py:211-226`) wraps the handler; `seen_seq` is set
  only after it returned. Both call sites in `_engine_poll` use it (`:187-197`).
- On a failure with a person at the window (`_request_failed`, `_show_failed`,
  `_failed_choice`, `:242-288`): the error goes to the text pane, the report
  and the window log; the window enters a new mode `failed`, in which the poll
  does not look for requests (no retry by itself; the heartbeat goes on); a
  mouse-only card shows the error text with "Try again" and "Stop MATLAB".
- On autopilot the exception is re-raised into `_engine_poll`, which ends the
  run with exit code 1 as before.
- A pass or a merge request with `n` = 0 is answered at once (`_no_neurons`
  `:395-403`, `_start_pass` `:408-417`, `_start_merge` `:815-821`) with an empty
  pass reply / `protocol.reply_merge_none`, and the text pane says so. The reply
  has the fields of any pass reply without deletes; the format is unchanged.

Done differently / added:
- "Try again" does not call the handler itself. It puts the window back to
  `waiting`, and the next poll (within 150 ms) finds the request still pending
  and not seen, and runs the handler -- once per click. Reason: one path for
  the first try and the retry, including the poll's own error handling.
- "Stop MATLAB" calls `E.stop(folder=self.d)` as the quit card does, but leaves
  the window open; the "MATLAB has stopped" card follows when the engine has
  ended. Reason: the person should be able to read the error.
- "Back" on the quit card puts the error card up again (`_begin_again`,
  `:1275-1276`); without it the window would be left in `failed` with no card.
- `review_app.py:385-387`: `orientation_checked` is now set after the check
  returned, not before. Otherwise a request that failed inside the orientation
  check would skip that check on the retry. Not covered by a test.

## 3. The checks

### Check 1 -- new checks

`agent/test_review_ui_window.py`: 85 -> 127 checks (new block from `:534`).
`agent/test_review_ui_protocol.py`: 70 -> 79 (new block from `:389`, one added
check in the existing split / trim block). The lines that cover the brief's
list, picked from `logs/test_review_ui_window.out` and
`logs/test_review_ui_protocol.out` (verbatim, not in file order):

```
  ok    trim, then a split whose outline holds everything the trim keeps: REFUSED -- nothing is added to the edits or to the journal, Enter has nothing to accept
  ok    the message says why and what to do: split #1: with the trim already drawn for #1, nothing of the cell would be left: everything that trim keeps is inside this outline. Cancel the trim first (Esc, then T) or split off a smaller part -- draw again, or Esc to cancel
  ok    the other order -- split, then a trim to what the split took -- is still refused as before
  ok    an ordinary trim is accepted, as before
  ok    a smaller split of the trimmed cell, which leaves part of what the trim keeps, is accepted
  ok    with no trim standing the same split outline is an ordinary split, accepted as before
  ok    a kept cell emptied through model.add_edit blocks 'End the pass'; the card names #1
  ok    marking it delete unblocks the end of the pass, and the pass ends
  ok    edits restored from the journal (a trim, then a split that takes all the trim keeps) come back once, and leave the cell with no pixel
  ok    e does not offer 'End the pass' while that cell is kept: the card names it (#1)
  ok    a digit on the Final Check card answers nothing at any card age (new, just past the guard, an hour old); one line says it is answered with the mouse
  ok    on such a card a digit is ignored during the guard and still answers after it
  ok    a jump number being typed is gone once a card appears, and the text output says so
  ok    the rule goes by the request's key, not by its title: 'existing_review' under another title is mouse-only, another question titled 'Final Check' is not
  ok    the request is not marked as seen, nothing was sent to the engine, the error is in the text output
  ok    the card carries the error text and two buttons, Try again and Stop MATLAB, without numbers
  ok    while the card is up nothing is retried by itself (0.8 s of polling) and the window's heartbeat goes on
  ok    Try again runs the handler once more: the pass opens and the request now counts as seen
  ok    a pass with zero neurons (request 4) is answered at once with an empty reply; the engine's next question comes up
  ok    a merge step with zero neurons (request 7) is answered at once with no group
  ok    Stop MATLAB asks the engine to stop; the window then says that it has stopped
  ok    exit code 1, the error in the report, no card and no reply: as before the fix
  ok    the engine removed the emptied cell (id 1) after pass 1 and, after pass 2, the new neuron of a split around nothing (id 7), and says so: [1, 7]
  ok    the set sent with the next pass holds no empty footprint: id 1 is gone, the part split off it (id 6) is there ([6, 4, 2, 5, 3])
  ok    an ordinary split and trim leave no empty footprint: the engine removes nothing on its own
```

The scenario of `py_window_attacks.py:158-191` is in the window test twice: as
edits restored from a journal (the path `_start_pass` really takes) and drawn
by hand.

**Do the new checks bite?** They all passed on their first run, so I checked.
`mutants.py` (in this folder) makes a scratch copy of the window package with
ONE fix taken out again and runs the test file against it; 7 mutants, 7 fail
(`logs/mutants.out`):

```
== mutant 1a_split_judged_without_trim: test_review_ui_window.py -> exit 1; no RESULT line; 99 ok, 2 FAIL
== mutant 1b_end_of_pass_does_not_look: test_review_ui_window.py -> exit 1; no RESULT line; 93 ok, 3 FAIL
== mutant 2_fake_engine_keeps_empty_column: test_review_ui_protocol.py -> exit 1; RESULT: 3 FAILURE(S); 76 ok, 3 FAIL
== mutant 3_no_mouse_only_cards: test_review_ui_window.py -> exit 1; no RESULT line; 113 ok, 4 FAIL
== mutant 3_digits_not_cleared: test_review_ui_window.py -> exit 1; no RESULT line; 111 ok, 2 FAIL
== mutant 4_seen_before_the_handler: test_review_ui_window.py -> exit 1; no RESULT line; 85 ok, 2 FAIL
== mutant 4_zero_neuron_pass_not_answered: test_review_ui_window.py -> exit 1; RESULT: 4 FAILURE(S); 123 ok, 4 FAIL
```

("no RESULT line": after the first failures the test script itself stops on an
exception, because later steps build on the earlier ones.)

### Check 2 -- all seven test files

`<PY> agent\test_review_ui_<name>.py`, one after the other
(`logs/final_python_checks_summary.txt`):

```
test_review_ui_orient.py: exit 0 | 18 ok, 0 FAIL | RESULT: ALL PASS
test_review_ui_stats.py: exit 0 | 46 ok, 0 FAIL | RESULT: ALL PASS
test_review_ui_panels.py: exit 0 | 97 ok, 0 FAIL | RESULT: ALL PASS
test_review_ui_protocol.py: exit 0 | 79 ok, 0 FAIL | RESULT: ALL PASS
test_review_ui_window.py: exit 0 | 127 ok, 0 FAIL | RESULT: ALL PASS
test_review_ui_reference.py: exit 0 | 48 ok, 0 FAIL | RESULT: ALL PASS
test_review_ui_winlog.py: exit 0 | 24 ok, 0 FAIL | RESULT: ALL PASS
```

Before any edit the same seven gave 18 / 46 / 97 / 70 / 85 / 48 / 24, ALL PASS.

### Check 3 -- the red team's two print-only scripts, run in place

`<PY> agent\eval\review_ui_redteam_2026-12\py_digit_answers_card.py`
(`logs/py_digit_answers_card_after_fix.out`):

```
  card up: 'Final Check' with buttons ['Delete neurons', 'Merge neurons', 'Save now']
  typed '3' 0.7 s after the card appeared -> the engine got: []; engine result: None
```

Before the fix: `the engine got: ['ask final_check: Save now']; engine result: done`.

`<PY> agent\eval\review_ui_redteam_2026-12\py_lost_request.py`
(`logs/py_lost_request_after_fix.out`):

```
  the engine's pending request: ask 5 with n = None
  window mode: 'ask'; banner: 'REVIEW - MATLAB asks a question'; a card is up: True
  WINDOW ERROR lines in the text output: 0; the last: None
  stand-in engine still waiting for the reply: True
  5 s later: mode 'ask', engine waiting True, reply written: False
```

Before the fix the pending request was `pass 4 with n = 0`, the mode `waiting`,
no card, one WINDOW ERROR line. Now request 4 has been answered: the engine has
gone on to request 5, a question, and its card is up. The script's last line
asks about the reply to whatever is pending when it looks, which is now request
5 -- that one waits for a person, so `False` is correct there. The brief's "a
reply must be written" is therefore NOT shown by this script's own text. It is
shown by the window test, which reads the reply file of the zero-neuron pass
(`del_ids` and `motion_ids` empty, `n_seen` 0): "a pass with zero neurons
(request 4) is answered at once with an empty reply".

`py_window_attacks.py` was not run (it rewrites its own `.out`).

### Check 4 -- change 2 with real MATLAB

Rig: copy of the red team's `engine_root` to `<FX>\engine_root`, the edited
`AcornReviewUI.m` put into its `review_engine\` (the only file that differs
from the red team's root), instrumented copy `<FX>\engine_inst` made with
`make_inst_root.py`, both session folders copied to `<FX>\sessions\`.

```
set RT_SCRATCH=<FX>
<PY> agent\eval\review_ui_redteam_2026-12\rt_run.py window fix_zero <FX>\engine_inst agent\eval\review_ui_redteam_2026-12\specs\spec_r2_zero.json
```

`logs/fix_zero.out`:

```
  [scripted] 0001 pass: footprint: K 35, delete ids [], motion ids [], split ids [3], trim ids [3]
  [scripted] 0007 ask: final_check: Save now
  [scripted] 0008 done: n_final 32
done request seen: True; launcher exit code: 0; 73 s
MATLAB processes left over from this run: []
```

`logs/fix_zero_engine.log`, lines 22-27 and what follows:

```
[delete] K=36 idx=zeros(1,0)
  [review window] pass 1 applied: 0 delete(s), 0 of them motion; 1 split(s) -> 1 new neuron(s), 1 trim(s).
[delete] K=36 idx=5
  [review window] pass 1: 1 neuron(s) left with an empty footprint by its split / trim, removed before any update: id 3.
Neurons remaining after your review: 35
  [checkpoint] saved after stage 1 (35 neurons).
```

Required and found: the engine's line naming the removed neuron (id 3); no
delete of the whole set (the deletes of the rest of the run are `idx=35`,
`idx=34`, `idx=23`, all others empty; before the fix: `idx=[1 2 ... 35]`); no
access violation; the review reached "Save now"; launcher exit code 0 (before:
3221225477); `labels.mat` is in the run folder.

- **Final neuron count: 32** (measured: `n_final 32`, `review_meta.txt`).
- **Label of the emptied candidate (review candidate 3): 0, delete** (measured:
  read from `labels.mat`; 23 keep, 12 delete of 35, 0 motion).

What became of it, for the record: the part split off it (new id 36, the last
column) was removed by the intermediate update's own quick-merge ("2 neurons
will be merged into 1 new neurons", then `[delete] K=35 idx=35`). The set sent
with the next pass has neither id 3 nor id 36. Inferred, not logged: it was
merged into candidate 14 -- after the update that column is the one most like
the split-off part (cosine 0.944) and most like the whole of candidate 3 as it
was before the pass (0.948).

### Check 5 -- change 2 leaves every other review alone

```
<PY> agent\eval\review_ui_redteam_2026-12\rt_run.py window fix_ns <FX>\engine_inst agent\eval\review_ui_redteam_2026-12\specs\spec_ns_vieworder.json --session <FX>\sessions\mini_ns
matlab -batch "addpath('<repo>/review_engine/dev_tools'); compare_runs('<red-team scratch>/runs/ns_window_vo/mini_ns', '<FX>/runs/fix_ns/mini_ns', '<FX>/engine_root', '...'); exit(0);"
```

`logs/fix_ns.out`: `done request seen: True; launcher exit code: 0; 67 s`,
`[scripted] 0009 done: n_final 31`, `Labels: 20 kept, 14 deleted (from 34 review candidates)`,
`Motion deletes: 1 tagged, 1 matched`. `logs/compare_fix_ns.log`:

```
final neurons: 31 vs 31
neuron.mat: 16 of 17 properties isequaln; different: kernel
  A      max |diff| 0 (max |value| 14.1)
  C      max |diff| 0 (max |value| 23.4)
  C_raw  max |diff| 0 (max |value| 23.3)
  S      max |diff| 0 (max |value| 20.3)
  C_df   max |diff| 0 (max |value| 0.541)
labels.mat: labels equal 1 (kept 20 vs 20 of 34); motion_delete equal 1 (1 vs 1)
spatial_footprints.mat: isequaln 1
Coor.mat: isequaln 1
Cn.mat: isequaln 1
A.txt: byte-identical 1 (2311261 bytes)
C.txt: byte-identical 1 (568417 bytes)
C_raw.txt: byte-identical 1 (493238 bytes)
S.txt: byte-identical 1 (128575 bytes)
C_df.txt: byte-identical 1 (577572 bytes)
Cnn.txt: byte-identical 1 (282716 bytes)
```

Identical, with `kernel` the one property that compares unequal. In addition,
every `[review window]`, `[delete]`, `[order]` and `[rng]` line of the two
engine logs is the same (38 lines each, pid masked; 20 `[delete]` lines each),
and the new run has no "empty footprint" line: the guard made no delete call.

That MATLAB ran the edited class in this run rests on two things, not on a
line in its log: the class file in `<FX>\engine_inst` has the edited hash, and
the same root and launcher printed the new line in check 4.

### Check 6 -- nothing else moved

`logs/check6_nothing_else_moved.txt`. The tracked-file lines of
`git status --short`, the same four as at the start:

```
 M agent/config/animal_params.json
 M agent/config/param_overrides.json
 M agent/eval/cohort5_2026-09/LOG.md
 M docs/HANDOFF_2026-11-20_3ODOR_STAGING.md
```

The untracked list is the one from the start plus
`agent/eval/review_ui_fixes_2026-12/`.
`git diff --stat -- CNMFe_final_save.m ca_source_extraction cnmfe_scripts deconvolveCa utilities`
prints nothing. The script diff:

```
D920CB934236C898 *review_engine/CNMFe_final_save_review_ui.diff
```

No non-ASCII byte in any of the five edited files or in `mutants.py` (whole
files scanned). The red-team folder: 79 files before and after, none newer than
the fix brief, same hash over its `*.out` and `logs/*`. The red team's scratch
rig: no file newer than the fix brief. No test double exists as `.m` in the
repo.

MATLAB: three calls (two mini reviews, one compare), one at a time, each
confirmed gone before the next. The four MATLAB processes that were there at
the start (PID 5444, and 21640 / 36144 / 55380 from 2026-12-09 13:35) are still
there and were not touched.

## 4. Not done, or not run

- **No visible window and no person at the keyboard or mouse.** Every window
  was hidden; keys and clicks were simulated events.
- **The edited window was not run against real MATLAB.** Changes 1, 3 and 4
  were exercised against the stand-in engine only; the two MATLAB reviews used
  the scripted reviewer, with no window. The brief did not ask for it.
- **The `existing_review` card was not produced by an engine.** Its rule was
  tested by handing `_show_ask` a made-up request with that key. That the real
  script uses the keys `existing_review` and `final_check` was read from the
  script diff, not run.
- Change 4, not tested: a failure in the middle of `load_set` (the figure half
  built -- only failures before the set is loaded, and in a question, were
  made); a `done` request that fails to show; the `orientation_checked` line.
- Each MATLAB check was run once. R2023b only. No full-size session.
- `py_window_attacks.py` parts A and C were not re-run (part B is in the test
  file).
- I did not trace whether `CNMFe_final_save.m` reads anything under
  `D:\Julian_CNMFe` when given a scratch session folder; the driver and the
  session copies are the red team's. The Python tests use temp folders and, by
  the code read, do not touch it.

## 5. Noticed on the way, outside the scope, not acted on

- In check 4 the part split off the emptied cell was merged away by the next
  update, so the candidate ends labelled delete although its core was "kept" as
  a new neuron. One more case for the label question of red-team finding 6.
- Number keys still answer three cards whose answer cannot be taken back in the
  window: "[1] End the pass", "[1] Merge and continue", and the quit card's
  "[1] Stop MATLAB and close". The decided scope was the two MATLAB questions.
- `review_app.py:184-186`: each MATLAB log line is stripped before
  `ln.startswith("  ")` is tested, so the `kind="matlab"` grouping never applies.
- `app.py:458-472`: an exception inside `_tick` is not followed by re-arming
  the timer, so clip playback stops until the window is restarted (read only).
- A malformed request file would make `_engine_poll` print a WINDOW ERROR line
  on every poll, because `protocol.pending_request` raises each time (read only).
- A zero-neuron pass answered by the window does not use up an entry of an
  autopilot spec's `passes`; `scripted.py` does use one. A spec for that case
  is not interchangeable between the two drivers.
- The end-of-pass check looks at cells, not at parts split off them. A part
  with no pixel cannot be drawn in the window; from any other source the engine
  guard removes it (pinned in the protocol test).
- After a zero-neuron pass the window goes on showing the previous set, every
  neuron of it marked delete, while it waits.
- `py_lost_request.py` would need to remember the number of the zero-neuron
  request to serve as a regression script (see check 3). It is the red team's
  record; I did not touch it.
- `rt_run.py` opens a process pool of 4 by default; finding 8 says not to pass
  `--pool` for the real pass.
