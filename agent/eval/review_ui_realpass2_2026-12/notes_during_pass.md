# Notes from Julian during the second real pass

2026-12-16, while he was reviewing `091526-pnb102-486um` in the window. Two
requests for the window. NOT built: he asked that nothing be changed while the
pass ran. They go onto the list in `docs/REVIEW_WINDOW.md` once the pass is over.

## 1. Field of view: a standard-deviation image under `i`

- Today `i` cycles Cn -> mean -> max (`agent/review_ui/panels.py`,
  `cycle_background`; the same list in `merge_panels.py`; the images come from
  `field_image` in `panels.py`).
- Mean and max are taken from the frames sampled at start-up
  (`movie.py`, `compute_movie_stats`, 300 pairs of frames). There is no
  standard-deviation image yet.
- What it needs: a `std_img` in `MovieStats`, a "std" mode in `field_image`
  with limits of its own (like Cn, not the raw brightness steps), the mode in
  both cycle lists, and the key-list line "i  a  field: Cn/mean/max" in
  `app.py` and `review_app.py`.
- To settle when it is built: the standard deviation of the sampled frames
  (costs nothing) or of the whole movie (the whole-field scan already reads
  every frame once and could carry it).

## 2. The whole-field motion trace on the whole-session trace

- Today the per-frame whole-field change score is a line only in the ZOOMED
  trace (right-hand axis `ax_zoom_f` in `panels.py`, colour `COL_DELETE`
  #D55E00; Julian calls it "the orange whole-field motion trace"). On the
  whole-session panel it exists only as the 'field' row of the strip under the
  trace (`set_field_z`).
- He wants the line on the whole-session trace as well, "if possible in a way
  that doesn't conflict with the other traces".
- What is already on that panel (`panels.py`, the block that sets `ln_raw`,
  `ln_c`, `ln_s`): grey C_raw, blue C, S in orange #E69F00 in a band under the
  trace, event and transient marks above it. So the motion line needs a band
  and a scale of its own (a right-hand axis, as in the zoomed trace) and a
  colour that cannot be taken for S.
- 15,486 frames are drawn on roughly 1,000 pixels: the line has to be the
  maximum per pixel column (as the strip row is binned), or single-frame jumps
  disappear.

# After the pass (2026-12-16)

Two more requests from Julian, for the merge screen. NOT built. How the screen
draws today is from `agent/review_ui/merge_panels.py`; the options are mine,
none is chosen.

## 3. Clearer outlines on the merge screen

- Today: every outline that is not picked is 0.7 px wide in the grey of an
  undecided cell, on a grey image; a picked cell is 1.8 px in one of three
  colours (orange-red, green, violet; then dashed, then dotted); a cell in a
  group already made is 1.2 px, light. `o` hides the outlines that are not
  picked. In this session 130 of the 177 candidates had an outline lying on
  another one.
- Options: (a) picked outlines wider, with a dark edge under the colour, so
  they stand out on bright and on dark ground; (b) `o` in three steps: all
  outlines, only those that touch a picked cell, none; (c) the outline under
  the mouse lights up with its number, before any click; (d) the outlines that
  are not picked in a colour that is not grey.
- To ask him: what was unclear -- the picked outlines too thin, or telling
  stacked outlines apart before the click, or both.

## 4. Whether the picked traces overlap ("alpha?")

- Today: all picked traces lie in one panel on one zero line, 0.7 px, alpha
  0.9, the survivor on top, each in noise SD of its own trace; 15,486 frames on
  the width of the panel. The mouse wheel on that panel zooms in time. The
  trace correlation with the survivor is in the side list, not on the panel.
- Options: (a) a lower alpha (about 0.5) so that the trace on top no longer
  hides the others; (b) a key that switches between overlaid and stacked (each
  trace on its own zero line, same scale), where events that happen together
  line up one above the other; (c) the correlation r written on the panel.

# Seen in the pass, not asked for

- In the final look he pressed a mark key (the read-only message, 11:59:42).
  From the look to one delete it took "Delete neurons", a pass over all 53
  neurons, one more update and one more "Final Check" (11:59:51 to 12:00:42).
- The notice missed #135, which had taken over the motion-deleted #205
  (`report.md`). A rule by resemblance would catch it: a kept cell that matches
  a cell deleted in this review better than it matches its own footprint as
  last gone through.

# Built on 2026-12-16 ("build all five")

Record: `agent/eval/review_ui_requests_2026-12/README.md`. Window side only.

1. `i` now steps Cn -> mean -> max -> standard deviation. The image is the
   standard deviation of the frames sampled at start-up (the free option).
2. The whole-field line is on the whole-session trace too, in a band of its own
   above the trace and its marks, in the colour it has on the zoomed trace. Each
   point is the largest value of its stretch of frames.
3. Merge screen: every outline has a dark edge, picked ones are wider, and the
   outline under the mouse lights up with its number (options a and c; the
   three-step `o` and another colour for unpicked outlines were not built).
4. Merge screen: picked traces are see-through when overlaid, and `t` stacks
   them, each on its own zero line with its number, far enough apart that no
   peak reaches the trace above (options a and b; r is still in the side list
   only).
5. The notice names a cell taken over by a deleted one (the #135 case).

6. Marking in the final look ("build marking in the final look", later the same
   day): `k` / `d` / `m` and `u` work in the look; "Delete neurons" then applies
   exactly those marks, and the window answers the pass MATLAB opens for it by
   itself. No engine change.

Nothing is open from this file.
