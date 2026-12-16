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
