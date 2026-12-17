# Five changes to the review window after the second real pass (2026-12-16)

Julian's four requests of the second real pass
(`agent/eval/review_ui_realpass2_2026-12/notes_during_pass.md`) and the notice
rule that pass showed to be missing. Built at his word ("build all five").
Window side only: `review_engine/AcornReviewUI.m`, the script edit and the live
`CNMFe_final_save.m` are as committed in `774aaa5` (`AF24613C58FD31F0`,
`BD0D9CECB715A611`, `DB2039FD8BC2816E`), so an engine copy built from that
commit stays valid and no MATLAB run was needed.

## What changed

| | Change | Where |
|---|---|---|
| 1 | `i` steps the field image through Cn, mean, max and the standard deviation of the frames sampled at start-up | `movie.py` (`MovieStats.std_img`), `panels.py` (`field_modes`, `field_image`), `merge_panels.py` |
| 2 | The whole-field change score is drawn along the whole-session trace as well: a band of its own above the trace and its marks, the largest value of each stretch of frames | `panels.py` (`ax_trace_f`, `_trace_ylim`, `set_field_z`), `app.py` (a click there still sets the clip) |
| 3 | Merge screen: a dark edge under every outline, picked outlines wider, the outline under the mouse lit up with its number | `merge_panels.py` (`set_hover`), `review_app.py` (`_merge_hover`) |
| 4 | Merge screen: picked traces see-through when overlaid; `t` stacks them, each on its own zero line with its number, far enough apart that no peak reaches the trace above | `merge_panels.py` (`show_picks`), `review_app.py` (`_merge_traces`) |
| 5 | The notice names a cell TAKEN OVER by a deleted one: its footprint matches a cell deleted in this review at 0.60 or more, and by 0.10 more than it matches itself as shown in the last pass the reviewer went through | `review_app.py` (`find_reshaped`, `TAKEN_MARGIN`), `protocol.py` (`last_pass_state`) |

## The notice rule, replayed on both recorded real passes

`notice_rule_eval.py` (output `logs/notice_rule_eval.txt`) lists what candidate
margins would name at the 18 requests of the two reviews that came with a
neuron set. With 0.10:

- second pass (pnb102): #135 (the missed case) from the first "Final Check"
  after #205 was deleted, match 0.95 to #205 against 0.81 to itself; #122 as
  before; and #134 at the video pass (0.81 to the deleted #90 against 0.53 to
  itself). Nothing after a pass over the set.
- first pass (pnb106): #137, the case of that pass (0.84 to the deleted #122
  against 0.01), and #145 at the video pass (0.63 against 0.17).
- 0.15 would miss #135 at its first request (difference 0.14); 0.05 would add
  four near-duplicate cells that drifted (0.93 against 0.87 and the like).

N = 2 reviews, one reviewer. The margin is fitted to them.

## Checks

- Tests on 2026-12-16 with the final code, under `valence` and `ACORN`:
  18 / 53 / 105 / 100 / 168 / 48 / 24 checks, all pass (before these changes:
  97, 89 and 157 in the third to fifth).
- Renders (`render_check.py`): the changed panels drawn off-screen from the
  recorded second pass (its real movie, footprints and traces; requests 5 and
  4) and looked at. What the first renders showed and what was changed for it:
  outlines that are not picked were still faint on bright ground (a dark edge
  for every outline); in the stacked view the peaks of a lower trace vanished
  behind the trace above (zero lines now one largest peak plus 4 noise SD
  apart); the numbers of the stacked traces were hidden behind the lines; a
  title was cut off; the whole-field band was thin (more room, a light fill,
  no tick numbers at the figure's edge).
- The standard-deviation image equals numpy's standard deviation of the same
  600 sampled frames to 1e-6; on that session its median is 11.9 and its 99.9th
  percentile 26.7 grey levels.
- Cost: a full draw of the merge screen with 96 outlines takes 58 ms
  off-screen, 52 ms at the committed code; the light under the mouse is drawn
  on top of the finished picture and needs no full draw.
- Mutants (`mutants_requests.py`, `logs/mutants_run1.out`, `mutants_run2.out`):
  twelve copies of the window package, each with one property of the five
  changes taken out. The first attempt hung: without the standard-deviation
  step my new panel test looped for ever (its loops are bounded now). Then ten
  were caught, one of them by a crash of the test; "the line averaged, not its
  largest value" passed, because the test session has as many frames as the
  line has points. Both tests were tightened and all twelve are caught by a
  FAIL line.

## Not checked

- A person at the window. How the band, the lit outline and the stacked traces
  feel on screen, and whether the light under the mouse keeps up with the
  mouse, were not seen; the renders are still pictures.
- A live review with the taken-over notice (it was replayed on records only).
- BLA and DG_AL.

# A sixth change the same day: marking in the final look

Julian: "build marking in the final look". In the second real pass he had
pressed a mark key in the look; the look was read-only, and the way to that
one delete was "Delete neurons", a pass over all 53 neurons, one more update.

## What changed (window side only; engine as committed)

- In the look `k` / `d` / `m` and `u` work, and so do the side panel's buttons.
  The marks are journalled under the question's number
  (`journal_<seq>.jsonl`).
- While a delete or motion mark is pending, the "Final Check" card offers
  "Delete neurons" only: "Merge neurons" and "Save now" are switched off and the
  note says why. So a mark can neither be forgotten nor saved over.
- "Delete neurons" then makes MATLAB open the script's own footprint pass on
  the very same set, and the window answers that pass at once with the marks
  (`ReviewApp._carried_marks`, read from the question's reply, journal and set,
  not from memory). Guards: only a footprint pass that directly follows that
  question, of the same engine, over the same ids; otherwise the pass opens as
  usual and a line says that the marks were not applied.
- With nothing marked (or every mark taken back) "Delete neurons" opens its
  pass as before. A split or a trim is still made in a pass.
- The review's step sequence, MATLAB's updates and what is saved are the
  script's: the marks go through the same reply a pass has always sent.

One consequence: the pass the window answers counts, for the engine, as the
reviewer having gone through the set, so the changed-footprint notice of that
look is used up by it. The look had shown that notice, on the card and in the
text.

## Checks

- Tests on 2026-12-16 with the final code, under `valence` and `ACORN`:
  18 / 53 / 105 / 100 / 185 / 48 / 24 (the window test gained 17).
- Real MATLAB R2023b on the non-square mini session, engine copy of the
  committed code, two reviews (`spec_mark_ref.json`, `spec_mark_look.json`;
  logs `logs/marking_*`): the reference deletes two cells (one as motion) in a
  pass at "Final Check", answered by the scripted reviewer; the other marks the
  same two cells in the final look, through the real window on autopilot, and
  the window answers the pass itself. Outputs identical: A, C, C_raw, S, C_df
  differ by 0; labels and motion tags equal; the six text outputs
  byte-identical; 27 final neurons in both. The last look is the saved set.
- Mutants (`mutants_marking.py`, `logs/mutants_marking.out`): eight copies of
  the window package, each with one property of this change taken out. All
  eight are caught on the first run (three of them end in a crash of the test
  after their FAIL lines).

## Not checked

- A person at the window: the card with its buttons switched off, and what it
  feels like when the pass is answered by itself, were driven in a hidden
  window only.
- Full size, and a window that is closed and started again between the answer
  and the pass (the marks are read from the files for that case; not run).
