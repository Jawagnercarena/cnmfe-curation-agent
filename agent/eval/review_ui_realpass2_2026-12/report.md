# Second real pass: the result and the comparison (2026-12-16)

Open step 3 of `docs/REVIEW_WINDOW.md`. Set-up: `README.md` in this folder.
Every number here was computed on 2026-12-16 from the scratch copy
`C:\acorn_scratch\realpass2_pnb102\`; the outputs are in `result/`.

## The pass

Julian reviewed `AVG5x-TSeries-091526-pnb102-486um-3z-000` in the window, on the
scratch copy, with the engine copy of commit `d727149`: 2026-12-16 10:39:58 to
12:00:49, 80.8 min by `review_meta.txt`. 177 candidates, 52 saved neurons.

| Request | Time | What | Result |
|---|---|---|---|
| 1 | 10:42 - 11:29 | footprint pass, 177 neurons | 83 deleted (55 as motion), #26 split twice and what was left of it deleted |
| 2 | 11:29 | Intermediate Update | Yes (3 min 12 s of MATLAB) |
| 3, 4 | 11:32 | Pre-Video Merge | Yes: 5 groups, 8 merged away |
| 5, 6 | 11:34 | video pass, 88 neurons | no delete, ended after 10 s |
| 7, 8 | 11:34 | Manual Merge | Yes: 2 groups, 3 merged away |
| 9 | 11:36 | Final Check (look: 85, none changed) | Delete neurons |
| 10 | 11:36 - 11:55 | footprint pass, 85 neurons | 26 deleted (15 as motion), both parts split off #26 among them |
| 12 | 11:55 | Final Check (look: 59, #122 changed) | Merge neurons |
| 13 | 11:55 | merge step | 3 groups, 4 merged away |
| 15 | 11:57 | Final Check (look: 55, #122 changed) | Merge neurons |
| 16 | 11:57 | merge step | 2 groups, 2 merged away |
| 18 | 11:58 | Final Check (look: 53, #122 changed) | look opened, then Delete neurons |
| 19 | 11:59 | footprint pass, 53 neurons | #122 deleted as motion |
| 21 | 12:00 | Final Check (look: 52, none changed) | Save now |

"Video Check" was answered "Skip" all four times.

- Deleted: 110 neurons, 71 of them as motion (108 candidates and the two parts
  split off #26). Merged away: 17, into 12 merged cells. 177 + 2 - 110 - 17 = 52.
  No update removed a neuron: the counts add up at every step.
- The first pass was ready 2 min 10 s after the start.
- No error line in the window log or the engine log; MATLAB ended by itself and
  left no process. The real session folder is unchanged (253 entries, sizes and
  times as before the copy; its checkpoint is byte-identical to the frozen copy).
- `look_vs_saved.m`: five questions came with a final look; the set of the last
  one is the saved set (A, C, C_raw, S and `spatial_footprints.mat` equal).

## The final look and the notice in real use

- Each of the five looks was on the panels 1 to 2 s after MATLAB's question (time
  stamps of the window log), at full size.
- The notice named #122 at three questions in a row: similarity 0.35, "it now
  looks like #7, which you motion-deleted in the footprint pass" (footprint
  match 0.73, then 0.99 and 1.00 after the two merge steps). At the third one
  Julian clicked "Look at them first" (11:59:04), pressed a mark key in the look
  (the read-only message, 11:59:42), went back, chose "Delete neurons" and
  motion-deleted #122 (12:00:07). The next look had no changed cell; he saved.
- What that cost: the way from the look to a delete is a pass over all 53
  neurons and one more update (11:59:51 to 12:00:42).
- ONE CASE THE NOTICE MISSED (`tools/saved_vs_deleted.py`, all 52 saved neurons
  against all 110 deleted ones): saved #135 matches #205, which Julian
  motion-deleted in request 10, better than it matches the #135 he kept:
  footprint 0.98 against 0.76, trace r 0.95 against 0.78. The two candidates
  overlapped from the start (footprints 0.72). The update after that pass moved
  #135 onto #205's signal, but #135's similarity to itself stayed at 0.81,
  above the notice's 0.60, so nothing was said. No other saved neuron shows
  this pattern.

## Not exercised

A trim; a split around everything a trim keeps; a number key on "Final Check";
stopping and resuming. (Asked for in the set-up; none appears in the log.)

## The comparison with the MATLAB review in progress

Julian's MATLAB review of the same session stopped after the video inspection
(checkpoint of 2026-12-13, stage 4). Both runs are compared at that point:
`tools/compare_stage4.py`, output `result/compare_stage4.txt`, one row per
candidate in `result/per_candidate.tsv`.

How each side is known. Window: exactly, from the ids in its record. MATLAB:
reconstructed, because the script keeps no ids. Its set is re-ordered once
(before the first pass, the same computation in both runs) and after that
columns are only removed, so the later sets were matched to the earlier ones by
an order-preserving alignment of the footprints. Quality of that alignment:
141 pairs with similarity 0.73 to 1.00 (median 0.99), 117 pairs with 0.85 to
1.00 (median 0.99); taking the most similar candidate instead gives the same
answer for 140 of 141.

| At stage 4 | MATLAB run | Window run |
|---|---|---|
| alive | 117 | 86 (+ 2 split-off parts) |
| merged away in the pre-video merge | 7 | 8 |
| gone | 53 (36 before the merge, 17 after it) | 83 (all in the first pass) |
| of these marked as motion | 3 | 55 |

Candidate by candidate (kept = alive or merged into another cell):

| | Count |
|---|---|
| kept in both | 87 |
| deleted in both | 46 |
| kept in MATLAB, deleted in the window | 37 (28 of them as motion) |
| deleted in MATLAB, kept in the window | 7 |

Same decision for 133 of 177 (75%); Cohen's kappa 0.49.

- Kept in MATLAB, deleted in the window: #21, #22, #32, #44, #47, #50, #51, #58,
  #60, #61, #64, #66, #71, #77, #78, #88, #92, #95, #104, #107, #109, #112, #113,
  #115, #123, #126, #128, #139, #140, #145, #168, #173, #178, #180, #187, #192,
  #202.
- Deleted in MATLAB, kept in the window: #34, #70, #105, #141, #143, #201, #210.
  (#34 carries one of the three MATLAB motion tags; the others are #87 and #96,
  deleted in both.)
- Merges: 6 of the 7 cells merged away in MATLAB were merged with the same
  partner in the window, some of them at a later merge step. The seventh, #102,
  went into #155 in MATLAB; in the window #102 was saved and #155 motion-deleted.
- After stage 4 the window run went on: of the 87 candidates both runs had kept,
  50 were saved, 15 merged into a saved cell, 20 deleted at "Final Check" and 2
  merged into a cell that was deleted later. The MATLAB run has not had its
  "Final Check" yet.

What the comparison can and cannot say:

- It is one reviewer twice, three to five days apart, on a session he had seen.
  The differences mix the front end with his own variability; N = 1 session.
- The window shows the movie clip in the first pass; the MATLAB footprint viewer
  does not. In the window all 83 deletes came in the first pass and the video
  pass was ended after 10 s; in MATLAB 36 went before the merge and 17 after it.
- For the MATLAB run a candidate that is gone may have been removed by an update
  and not by Julian. In the window run no update removed any neuron.
- The MATLAB run is not finished, so "kept in MATLAB" means "not deleted yet".

## The label rule at the end of the window run

`labels.mat` (the script's footprint matching) against the exact ids: 52 keep
labels for 52 saved neurons, 46 of them on the candidate whose id was saved.
The other 6:

- 5 sit on a candidate that was merged into the saved cell, while the cell's own
  candidate is labelled delete (#3 for #65, #8 for #102, #13 for #110, #14 for
  #11, #15 for #120).
- 1 sits on #205, which Julian motion-deleted; saved #135 is labelled delete
  (the case above).

Motion: `labels.mat` marks 67 candidates, the review motion-deleted 70 by id,
64 are in both.

For comparison, the first real pass: 8 of 17 keep labels on another candidate,
one deleted candidate labelled keep.

## Requests for the window

Julian's four requests from this pass are in `notes_during_pass.md`. Not built.
