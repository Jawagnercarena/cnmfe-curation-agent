# Go-live check of the script edit (2026-12-16)

## The question

Open step 4 of `docs/REVIEW_WINDOW.md`: apply the edit
`review_engine/CNMFe_final_save_review_ui.diff` to the live
`CNMFe_final_save.m`, so that the checkout itself is the review window's engine
and no engine copy has to be built. The live script is also what every MATLAB
review runs, on the central machine and on the reviewers' machines. So: **with
the MATLAB front end (no window, `REVIEW_UI` unset), does the edited script do
what the live script does today?**

The red team had answered this once on 2026-12-13 for a review with deletes,
motion deletes, three video passes, the intermediate update and a final-loop
delete (`agent/eval/review_ui_redteam_2026-12/redteam_report.md`, "The script
edit, default path"): identical. Not in that review: a merge step, a split, a
trim, a resume, "Start over", and the "Existing review found" question. The
edit touches all of them (it wraps the three merge calls, both viewers and all
eleven dialogs, and the checkpoint delete of "Start over"). Julian, 2026-12-16:
"run the go-live check".

## What was run

Real MATLAB R2023b, the non-square mini session (160 x 224, 2,000 frames, 34
candidates), `REVIEW_UI` unset, the dialogs, the viewers' keyboard, the
outlines and the merge figure answered by the test doubles of
`review_engine/dev_tools` (`tools/golive_setup.py`, `tools/golive_run.py`,
`tools/golive_all.py`; `logs/`).

Two engine roots in scratch, each a copy of the four library folders (1,622
files, all equal to the repo's) with the merge figure replaced by its double.
They differ in exactly two files: `root_orig` holds the live script
(`DB2039FD8BC2816E`), `root_edit` the edited script (`B1D4A1C7CAB91C34`, its
diff equal to the committed one) and `review_engine/AcornReviewUI.m`: the
checkout as it would be after go-live.

The scripted review (`full`): first pass with 2 deletes, 2 motion deletes, 4
splits and 2 trims; intermediate update; pre-video merge with a group; two
video passes (a delete, a motion delete); manual merge with a group; in the
final loop a delete with a video check of two passes, then a merge with a video
check, then "Save now". 13 dialogs, 7 viewer passes, 3 merge steps; 34
candidates -> 25 saved, 17 keep labels, 1 motion tag (2 more motion deletes hit
a split remainder and a merged cell and match no candidate, in every run).

| Run | Root | What |
|---|---|---|
| g1, g2 | live, edited | the full review on fresh copies |
| g3a | live | the same, ended at the first "Final Check" as a crash would: checkpoint of stage 6 left |
| g3b, g3c | edited, live | "Resume Review" -> Resume from g3a's folder, then the rest |
| g4e, g4o | edited, live | "Resume Review" -> Start over from g3a's folder, then the full review |
| g5e, g5o | edited, live | "Existing review found" -> Cancel, on g2's / g1's finished folder |
| g6e, g6o | edited, live | "Existing review found" -> Overwrite, then the full review again |

Between them the runs ask all eleven dialogs the edit wraps and take each of
its five viewer calls and three merge calls, the checkpoint delete of "Start
over" and the re-centring before the save. Every split and trim was accepted
(no "was not split" or "was not trimmed" line in any log).

## Result (`logs/compare_all.log`)

| Comparison | Outputs |
|---|---|
| 1. Full review, live against edited (g1, g2) | identical |
| 2. Resumed, live against edited (g3c, g3b) | identical |
| 3. Uninterrupted live review against stopped by the live script and resumed by the EDITED one (g1, g3b) | identical |
| 4. Start over, live against edited (g4o, g4e) | identical |
| 5. Uninterrupted live review against Start over with the edited script (g1, g4e) | identical |
| 6. Overwrite of an existing review, live against edited (g6o, g6e) | identical |

"Identical" in each row: A, C, C_raw, S and C_df differ by 0; `labels.mat`
equal, motion tags included (17 keep, 1 motion tag); `spatial_footprints.mat`,
`Coor.mat`, `Cn.mat` equal; `A.txt`, `C.txt`, `C_raw.txt`, `S.txt`, `C_df.txt`,
`Cnn.txt` byte-identical; 25 per-neuron images in both; `review_meta.txt` equal
apart from the times (`resumed_from_stage: 6` in both resumed runs). The merge
logs are equal one by one in rows 1, 2, 3, 4 and 6 (the set before each merge
and what was merged away).

In row 5 the merge logs are listed as "3 vs 5" with the third unequal. That is
the pairing, not a difference: the started-over folder still holds the two
merge logs of the stopped run, so its third log in time order is the first
merge of the new review. Row 4 compares the two started-over folders, 5 logs
against 5, all equal.

Also, in all eleven runs: no `.review_ui` folder and no `ui:` line in
`review_meta.txt`; no MATLAB left over. Both Cancel runs ended with the
script's own "Cancelled" error and left the finished folder unchanged (43
files, same digest before and after). Row 3 is the case a reviewer is in who
has a MATLAB review half done when the new script arrives.

A first version of the scripted review left no motion tag in `labels.mat`
(both motion deletes were on a split or merged cell). Its live-against-edited
comparison was identical as well (`logs/first_spec_no_motion_label/`); a plain
motion delete was then added so that a tag has to survive the stop and the
resume, and everything was run again.

## Not checked

- Full size. The edit leaves the MATLAB path's statements as they are (each is
  the `isempty(ui)` branch), so nothing suggests a size effect, but no
  full-size run of the edited script with the MATLAB front end exists.
- A person at the real dialogs, viewers and merge figure, and MATLAB's
  desktop in place of `-batch`: all answers came from doubles.
- Another MATLAB release than R2023b; a reviewer machine.
- More than one "Resume" point: the stop was after stage 6 only.
