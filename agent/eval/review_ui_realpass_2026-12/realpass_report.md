# Real review pass in the Python review window -- report (2026-12-14)

STATUS: COMPLETE (2026-12-14, 17:20). The review was done and saved, every
check of step 5 is done including the last probe (5.7), and Julian's closing
answers are in section 4. One question to him stays unanswered (section 4,
question 5).

Brief: `docs/HANDOFF_2026-12-14_REVIEW_UI_REAL_PASS.md`. Session
`AVG5x-TSeries-091526-pnb106-235um-4z-000`, scratch copy only. Every number is
measured unless marked otherwise. "#" is the number the window showed; "id" is
the engine's id (position in the review set; above 104 a neuron made by a split).

## 1. Result

The review reached "Review saved": MATLAB wrote 18 final neurons at 16:25:38,
87 min 16 s after the launch, and ended with exit code 0. The result on disk is
complete, and the real session folder on `D:` is unchanged.

Read before using the result: two of the 18 saved neurons (#34 and #137) are
not the cells Julian kept under those numbers. The last update moved their
footprints elsewhere and the window did not say so (section 3, fault 1;
section 5).

| Check of step 5 | Result |
|---|---|
| 5.1 engine | MATLAB pid 100512 exit code 0 and its launcher pid 34932 exit code 0, both at 16:25:52; window pid 63848 gone. No MATLAB-named process started after 14:58 exists; the three MATLAB processes left (21640, 36144, 55380) all date from 12-09. The 24 pool workers were checked by start time, not by pid (section 6). |
| 5.2 outputs | 11 of 11 required files; per-neuron folder with 18 images; `labels` and `motion_delete` of length 104; `review_meta.txt` has `ui: python`, `n_review: 104`; `C.txt` 18 rows x 15,506 columns = `n_final`; no `review_checkpoint.mat` (`logs/result_check.txt`) |
| 5.4 record | 12 of 12 pass / merge / question requests have a reply; the closing request is number 13; the window log ends with "what was answered"; manifest of 93 files, 7,474,596,581 bytes (`logs/scratch_session_manifest_after_review.tsv`) |
| 5.6 real folder | identical to the listing before the copy: 181 files, 7,587,130,476 bytes, every size and modification time equal; no `.review_ui`, `labels.mat`, `review_meta.txt`, `review_checkpoint.mat` or `review_assigned.txt` (`logs/real_session_listing_after.tsv`) |
| 5.7 last probe | Run by Julian at 17:06. The "Existing review found" card came 12 s after the launch (lock 17:06:15, request 14 at 17:06:27). 9 number-key presses were refused (17:06:31 to 17:06:36); "Cancel" at 17:06:40; MATLAB ended with "Cancelled: the existing review in ... was left untouched", exit code 1 for engine pid 43000 and launcher pid 35568 at 17:06:42; no engine process left. Of the 93 files in the manifest, 89 are unchanged by SHA-256, among them every output and the whole record of the review; the 4 rewritten are `lock.json`, `engine.json` and the two heartbeat files; 4 are new (`req_0014.json`, `rep_0014.mat`, one engine log, one window log). The real folder was listed a third time: identical (`logs/scratch_after_review_vs_after_probe.txt`). |
| Repo | branch and HEAD unchanged (`5519583`), the same four modified tracked files, live `CNMFe_final_save.m` still `DB2039FD8BC2816E...`; watchers 27364 and 6648 alive |

## 2. Numbers

Times of day are from the window log (1 s resolution); durations in seconds
with a decimal are the script's own timers; memory is from the sampler, one
sample every 10 s (587 rows, longest gap 10.2 s), so a spike between two
samples is not in it.

| What | Value |
|---|---|
| Launch to the first pass request | 2 min 26 s (lock 14:58:22, request 15:00:48); pass drawn and ready 15:00:50 |
| Movie load | 15 s (14:58:28 to 14:58:43), from the scratch copy |
| Ring-gather path | thread pool: `ring gather: 65536 pixels on 24 threads`, 90.9 s. First run of this path under `-batch`. |
| Background step in all | 119.3 s (residual 2.2, demean + downsample 15.3, transpose 1.6, ring gather 90.9, upsample + Ysignal 6.2) |
| Intermediate update | 46.3 s, of which about 20 s is the start of a 24-worker process pool (16:09:48 to 16:10:08) |
| Update after merge step 4 | 15.4 s |
| Final update | 12.2 s |
| Update after the final-check delete | 11.8 s |
| Save | 18 s from "Save now" (16:25:19) to the closing request (16:25:37); MATLAB gone 33 s after "Save now" |
| Whole session | 87 min 16 s (14:58:22 to 16:25:38); `review_meta.txt` says 86.9 min |
| Peak working set, engine tree | 109.1 GB at 14:58:48 |
| Peak private bytes, engine tree | 115.6 GB at 14:58:48 (the handoff expected about 100 GB) |
| Engine tree while waiting in pass 1 | 64.9 GB working set, 65.9 GB private bytes |
| Engine tree once the process pool was up (16:10 on) | 26 processes, at most 91.7 GB private bytes |
| Peak of the window process | 4.38 GB working set, 0.58 GB private bytes, at 16:07:31 |
| Lowest free physical memory | 94.1 GB of 255.2 GB at 14:58:48; never below 118 GB from the first pass on |
| Highest commit charge | 185.4 GB at 14:58:48 (limit 431.2 GB) |
| `WINDOW ERROR` lines in the window log | 0 (514 lines) |
| MATLAB warnings or errors in the engine log | 0 (128 lines, none holds "warning" or "error") |

What the reviewer waited for, and how long he worked:

| Step | From, to | Time |
|---|---|---|
| Pass 1, footprint, 104 neurons (reviewer) | 15:00:50 to 16:09:34 | 68 min 44 s |
| End of pass 1 to the "Intermediate Update" card | 16:09:34 to 16:09:36 | 2 s |
| "Yes" to the next card (the update) | 16:09:37 to 16:10:25 | 48 s |
| "Yes" to the merge screen | 16:10:29 to 16:10:31 | 2 s |
| Merge step 4, 45 neurons, 6 groups (reviewer) | 16:10:31 to 16:11:50 | 1 min 19 s |
| Merge finished to the video pass ready | 16:11:50 to 16:12:08 | 18 s |
| Video pass 5, 29 neurons (reviewer) | 16:12:08 to 16:22:44 | 10 min 36 s |
| Merge step 8, 21 neurons, 2 groups (reviewer) | 16:22:51 to 16:23:40 | 49 s |
| Merge finished to the "Final Check" card | 16:23:40 to 16:23:54 | 14 s |
| Delete pass 10, 19 neurons (reviewer) | 16:24:30 to 16:24:59 | 29 s |
| Pass ended to the "Video Check" card | 16:24:59 to 16:25:12 | 13 s |
| "Save now" to "Review saved" | 16:25:19 to 16:25:38 | 19 s |

Pass 1 holds two stretches with no logged action: 15:03:30 to 15:11:26
(7 min 56 s, on #6) and 15:16:19 to 15:44:59 (28 min 40 s, on #37). The window
used 0.015 cores in both (0.11 to 0.25 while being worked), so it was idle, not
busy or hung. Why is not known; asked in section 4.

Per-phase memory table: `logs/sampler_summary_through_review.txt`.

## 3. Faults

No error card, no `WINDOW ERROR`, no MATLAB warning or error, no stall, no
restart. The engine was never stopped or resumed.

### Fault 1 -- six footprints were reshaped by an update and the window never said so (open red-team finding 5, now seen on real data)

The window has a notice, "MATLAB's last update reshaped N footprint(s)
strongly", for a footprint whose similarity to itself before the update is below
0.60 (`agent/review_ui/review_app.py:451-457`). It did not appear once (0 lines
with "reshaped" in the window log). The cause is the one the red team read:
`AcornReviewUI.checkpoint` (`:116`) calls `sync` right after each update and
stores the real similarities; the next `pass` / `merge` (`:183`, `:255`) calls
`sync` again on the unchanged set and overwrites them with 1.0.

Evidence from this run (`logs/footprint_trajectory.txt`, `logs/result_check.txt`):

- Similarities stored with the checkpoints (`ids_stage_N.mat`): stage 2 min
  0.271, stage 3 min 0.017, stage 6 min 0.013.
- Similarities sent to the window (`state_NNNN.mat`, all five): min 1.000000,
  max 1.000000.

| Update | Neuron | Similarity to itself before | Before (pixels, centre x / y) | After | What happened to it next |
|---|---|---|---|---|---|
| Intermediate | #122 (id 83) | 0.301 | 1,201 px at 298.8 / 262.5 | 700 px at 300.9 / 252.0 | kept at merge step 4; 254 px at 312.8 / 246.2 in the video pass; deleted there |
| Intermediate | #163 (id 108), a part split off #133 | 0.271 | 19 px drawn | 286 px at 298.4 / 241.0 | motion-deleted in the video pass |
| After merge step 4 | #85 (id 65) | 0.017 | 1,038 px at 418.5 / 258.7 | 149 px at 398.7 / 267.0 | deleted in the video pass |
| After merge step 4 | #145 (id 96) | 0.519 | 843 px at 205.7 / 292.2 | 938 px at 213.7 / 279.9 | kept; survivor of a merge with #68 at step 8; saved |
| Final | #34 (id 31) | 0.063 | 1,116 px at 179.4 / 364.1 | 266 px at 196.5 / 355.3 | **saved** as 451 px at 198.0 / 354.1 |
| Final | #137 (id 92) | 0.013 | 1,279 px at 294.6 / 262.2 | 151 px at 310.8 / 246.5 | **saved** as 178 px at 313.8 / 246.1 |

What Julian did: nothing, he was not told. In the final-check pass (19 neurons,
29 s, window log 16:24:30 to 16:24:59) the log shows two clicks on the field
(#159, #90) and one mark (#90, motion delete). It does not show whether #34 or
#137 were on screen. #137 ended where #122 had been before he deleted it
(313 / 246).

Consequence here: a saved result with two neurons the reviewer did not see in
that form, and three labels that go against his marks (#34 and #137 delete,
#101 keep; section 5). Whether the MATLAB viewers' flow reshapes the same two
cells was not tested; by reading, the update statements are the same.

### Open findings the pass ran into, nothing went wrong

- Finding 12, last bullet: "NOTE: N neuron(s) could not be traced back to a
  review candidate and carry new numbers above 159" appeared twice (16:12:08 for
  #162 and #163, 16:24:30 for #164). All three are parts Julian split off.
- Finding 6 (labels of split and merged cells): section 5.
- Finding 8: no `--pool` was passed and the thread-pool path ran (section 2).

### Fault 2 -- on the merge screen a second click at the same spot zoomed the field (Julian, after the pass)

His words: "The zooms were not intended. when you click twice in the exact same
spot it zoomed automatically. Probably not necessary and we can just use the
mouse wheel."

The window log has 4 lines "field: zoomed in to 48 x 48 px" (16:11:00,
16:22:55, 16:22:56, 16:23:08), each right after clicks at nearly the same spot.
All four are 48 x 48 px, the smallest box the screen makes. By reading (not
reproduced): a left press that moves 6 screen pixels or more before the release
is taken as a zoom box, not a click (`agent/review_ui/review_app.py:90`,
`:684`, `:703`), so a small slip of the mouse during a fast second click is
enough.

What it led to: after the first zoom, two clicks on "no cell there"; after the
third, a click "inside no outline" picked the nearest centre, #68, into the
group being made (footprints overlap 0%), and Julian unpicked it 2 s later. He
zoomed out with the mouse wheel each time. No wrong group was sent to MATLAB.

### The closing card of the last probe reads like a failure

After "Cancel" on "Existing review found" the window's record says "engine
ended: MATLAB stopped before the review was saved (exit code 1)" (probe window
log, 17:06:59), for a review that is saved and was left untouched. Julian's
words: "It gave an error and then let me slick "Stop matlab and close"." MATLAB
ending with an error here is by design (handoff step 5.7); the text is what
misleads. The log does not record which button closed the window.

### Seen in the window log, not known to be faults

- Merge steps: 23 clicks were answered "nothing new to pick here" (the cell
  under the click was picked already), over the 8 groups.
- Merge step 8: a second click "inside no outline" picked the nearest centre,
  #145, which became the survivor of group 2 (#145 + #68). Not asked.

## 4. What Julian said

During the pass: nothing. No message reached this session between the launch
(14:58) and the save (16:25).

After the pass (asked about 16:50, answered about 17:07), his words:

| # | Asked | Julian |
|---|---|---|
| 1 | What looked wrong or strange, in particular a trace baseline? | "I think I didn't notice big differences or strange events. Though we should make sure that what I saw in the python viewer matched the outputs (or the matlab traces?)" |
| 2 | Which waits were too long? | "No the wait times were very quick, just want to make sure no steps were being skipped." |
| 3 | Did the splits (#3, #133, #28) and the merges give what you drew? | "I think so" |
| 4 | What did you miss from the MATLAB viewer? | "Nothing really. When we click "n" to go to the next spike, we should make it so we can go to all the supposed spikes not just 5 or 6." |
| 5 | Did you see #34 or #137 at the final check, and did they look changed? | "What do you mean by final check" (explained in the reply; no answer yet) |
| 6 | Two stretches of pass 1 with no action: away, or something not responding? | "I was away" |
| 7 | Were the zooms on the merge screen intended? | "The zooms were not intended. when you click twice in the exact same spot it zoomed automatically. Probably not necessary and we can just use the mouse wheel." |
| 8 | A digit while waiting for MATLAB, or a number key on "Final Check"? | "No I didn't." |
| | The last probe | "I ran the optional last probe. It gave an error and then let me slick "Stop matlab and close"." |

No candidate number and no panel were named. The open lead on a trace baseline
(red-team finding 10) got no new observation in this pass.

To answer 4, read in the code and not changed: `n` steps through the 8 highest
peaks of the denoised trace, at least 10 frames apart, and then starts again
(`N_CLIP_TRANSIENTS = 8`, `agent/review_ui/model.py:16`, `:64`;
`agent/review_ui/app.py:420`).

### Two checks Julian asked for in his answers

**Did what he saw match the outputs?** (`logs/shown_vs_saved.txt`) The
footprints and traces the window draws come from the arrays MATLAB exports with
each request (read in `AcornReviewUI.export_state`). The saved footprints are the
set of the last checkpoint (their sum equals the stored checksum to 2.4e-16).
But one update ran after the last pass he looked at (he motion-deleted #90,
then answered "Skip" to "Run video inspection on updated set?"), so the saved
set was never on screen in its final form. Last state shown (request 10)
against the saved files, per neuron:

| Saved neurons | Footprint cosine | Raw trace r |
|---|---|---|
| 13 of 18 | 0.986 or more | 0.997 or more |
| #159 | 0.972 | 0.916 |
| #164 | 0.899 | 0.974 |
| #59 | 0.854 | 0.764 |
| #34 | 0.843 | 0.850 |
| #137 | 0.829 | 0.681 |

So for 13 neurons what he last saw is what was saved; for 5 the last update
changed them after his last look. The script has the same order of steps with
the MATLAB viewers. Against the MATLAB viewers' own drawing nothing was
compared here (out of scope; the full-size comparison).

Julian on this, later the same day: "Why is the saved set never on screen in
its final form. I feel like that shouldn't be the case."

Why, from the script (line numbers of the edited copy in the scratch engine
root; the original has the same statements):

- The final update runs before the first "Final Check" card (`:592-611`), and
  that card's default is "Save now" (`:618-620`). Saving there writes a set no
  pass has shown since that update.
- "Delete neurons" shows a pass and then always runs an update, whether or not
  anything was deleted (`:622-638`).
- The only look at the set after that update is the card "Run video inspection
  on updated set?", default "Skip" (`:641-642`). No update follows that video
  pass, so with "Yes" the reviewer sees exactly what "Save now" then writes.

In this pass: final update, "Final Check" 16:23:54, "Delete neurons", pass 10
(the set after the final update, #34 and #137 already moved and not flagged,
fault 1), #90 deleted, update 11.8 s, "Video Check: Skip" 16:25:15, "Save now"
16:25:19. Not changed in this job; a decision for the build.

Julian, same exchange: "Does teh quality of the traces sometimes get worse
during more iterations?"

Measured on this session only (`logs/trace_across_updates.txt`), for the 18
saved neurons across the states sent to the window. "pnr" is the peak of the
denoised trace over the noise of the raw trace; "r" is the correlation of the
raw trace with itself before the update.

| Update | Median pnr ratio | Neurons whose pnr fell by more than 20% | Lowest r |
|---|---|---|---|
| Intermediate | 1.03 | 1 of 17: #139 (32.4 to 24.9) | 0.803 (#145) |
| After merge step 4 | 1.00 | 0 of 17 | 0.556 (#104, a merge survivor) |
| Final | 1.00 | 2 of 18: #34 (10.4 to 3.2), #1 (15.8 to 8.1) | 0.210 (#137) |
| After the last delete | 1.00 | 0 of 18 | 0.681 (#137) |

So an update leaves most traces as they were and changes a few, some for the
worse. #1 lost half its pnr in the final update with its footprint unchanged
(cosine 0.997); it lay 97% on #75, which Julian had deleted in the video pass
just before. #34 and #137 became different signals (r 0.532 and 0.210). Every
update here followed deletes or merges, so this does not separate "more
iterations" from "more edits before the update"; an update repeated with no
edit in between was not run. One session, one proxy for quality: not a rate.

**Were steps skipped?** No. The engine log has the line of every step of the
script in order: the review set (104), the movie at full size (512 x 512 x
15,506), the background rebuild (119.3 s), pass 1, the intermediate update
(46.3 s), the merge and its update (15.4 s), the video pass, the second merge,
the final update (12.2 s), the final-check delete and its update (11.8 s), the
labels, the outputs, and the checkpoint after each of stages 1 to 7. The
background step is short because the script took its fast path
("Loading pre-computed background weights") with a 24-thread pool; that part of
the script is the same for both front ends. By the diff, the one computation
the window path leaves out is the re-centring of the background movie just
before the save, whose result no later line of the script reads (`Ybg` is not
read after it). The updates are short on 45 to 18 neurons; they were not timed
against a MATLAB-viewer run.

## 5. Label accounting (step 5.3) -- reported, not judged

`logs/result_check.txt` holds all of it. The keep matching and the motion
matching of `CNMFe_final_save.m` were done again in Python from the footprints
(review set from `state_0001.mat`, saved set from `spatial_footprints.mat`);
both reproduce `labels.mat` exactly, so the "why" columns below are computed,
not inferred.

| Count | Value |
|---|---|
| Review candidates | 104 |
| Labelled keep | 17 |
| Labelled delete | 87, of them 27 motion delete |
| Saved neurons (`n_final`) | 18 |
| `n_final - n_keep` | 1 of 18 (red team: 2 of 1,449 on 41 sessions) |
| Motion tags sent by the window | 29 (25 in pass 1, 3 in the video pass, 1 at the final check) |
| Motion tags that became a label | 27: the tag on #163 matched #15, already a motion delete; the tag on #90 matched #5 (cosine 0.960), which is labelled keep, so it was dropped |

### The 18 saved neurons and where each keep label went

"Own" is the cosine between the saved footprint and the candidate of the same
number. A saved neuron claims the free candidate it resembles most, if above
0.60, in column order.

| Column | Saved neuron | Own | Keep label went to | Cosine | Why another candidate |
|---|---|---|---|---|---|
| 1 | #1 | 0.998 | #1 | 0.998 | |
| 2 | #37 | 0.929 | #37 | 0.929 | |
| 3 | #19 | 0.936 | #9 | 0.938 | merge group #19 + #9 + #14 |
| 4 | #11 | 0.984 | #11 | 0.984 | |
| 5 | #17 | 0.950 | #17 | 0.950 | |
| 6 | #67 | 0.399 | #23 | 0.987 | #67 took in #25, which held #23, #158, #91 and the split part #160 |
| 7 | #59 | 0.736 | #5 | 0.973 | no edit on #59; the update after #90 was deleted changed it (0.854 to itself before), and it now resembles #5 more than #59 |
| 8 | #34 | 0.029 | #101 | 0.628 | reshaped by the final update (fault 1); Julian deleted #101 in pass 1 |
| 9 | #104 | 0.977 | #6 | 0.998 | merge group #104 + #154 + #6 |
| 10 | #20 | 0.983 | #20 | 0.983 | |
| 11 | #89 | 0.993 | #89 | 0.993 | |
| 12 | #159 | 0.850 | #59 | 0.951 | no edit on #159; #59 was still free because column 7 had claimed #5 |
| 13 | #145 | 0.051 | #153 | 0.993 | #145 took in #68, which held #153, #115, #47, #130 and the split part #161 |
| 14 | #106 | 0.886 | #106 | 0.886 | |
| 15 | #32 | 0.990 | #32 | 0.990 | |
| 16 | #137 | 0.000 | none | best of all 104: 0.119 | reshaped by the final update (fault 1). This is the `n_final - n_keep` = 1. |
| 17 | #139 | 0.955 | #139 | 0.955 | |
| 18 | #164 | no candidate | #28 | 0.852 | the part split off #28 |

Of the 18 saved neurons, 9 gave their keep label to the candidate whose number
they carry, 8 to another candidate, and 1 to none.

### Labels that differ from Julian's last mark on that number

| Candidate | His last action | Label | Through |
|---|---|---|---|
| #101 | deleted, pass 1 | keep | saved #34 after it was reshaped, cosine 0.628 |
| #28 | split, then the rest deleted, video pass | keep | its split part #164 |
| #5, #6, #9, #23, #153 | merged into another cell | keep | the merged neuron resembles this member most (for #5: saved #59, its own group's survivor #90 was motion-deleted) |
| #19, #67, #104, #145 | survivor of a merge group, saved | delete | the label went to another member (#9, #23, #6, #153) |
| #159 | kept, saved | delete | its saved neuron claimed #59 |
| #34, #137 | kept, saved | delete | reshaped by the final update |
| #90 | motion-deleted, final check | delete, no motion flag | its tag matched #5 |
| #127 | kept, pass 1 | delete | removed by the intermediate update's automatic merge ("2 neurons will be merged into 1"), no reviewer action; which neuron took it in was not determined |

The first row is the case the red team's count could not see: a deleted
candidate labelled keep.

### Splits (5) and trims (0)

Pixels and weight share as the window announced them.

| Pass | Cell | Part drawn | Part became | What became of the part | Rest of the cell | Label of the candidate |
|---|---|---|---|---|---|---|
| 1 | #3 | 375 px, 32% | #160 | merged into #25 (step 4), then into #67 (step 8); saved, column 6 | deleted, pass 1 | delete |
| 1 | #3 | 383 px, 59% (second outline on the cell) | #161 | merged into #68 (step 4), then into #145 (step 8); saved, column 13 | same cell | delete |
| 1 | #133 | 63 px, 14% | #162 | deleted, video pass | deleted, pass 1 | delete |
| 1 | #133 | 19 px, 4% (second outline on the cell) | #163 | reshaped by the intermediate update, motion-deleted, video pass | same cell | delete |
| 5 (video) | #28 | 207 px, 34% | #164 | saved, column 18 (1,171 px after two updates) | deleted, video pass | keep, through the part |

No trim was made.

### Merge groups (8); the first cell is the survivor

| Step | Group | Survivor afterwards | Labels |
|---|---|---|---|
| 4 | #104 + #154 + #6 | saved, column 9 | #104 delete, #154 delete, #6 keep |
| 4 | #25 + #23 + #158 + #91 + #160 | merged into #67 at step 8 | #25 delete, #23 keep, #158 delete, #91 delete |
| 4 | #68 + #153 + #115 + #47 + #130 + #161 | merged into #145 at step 8 | #68 delete, #153 keep, #115 delete, #47 delete, #130 delete |
| 4 | #90 + #157 + #5 | motion-deleted at the final check | #90 delete, #157 delete, #5 keep |
| 4 | #19 + #9 + #14 | saved, column 3 | #19 delete, #9 keep, #14 delete |
| 4 | #63 + #41 | deleted, video pass | both delete |
| 8 | #67 + #25 | saved, column 6 | both delete (the keep is on #23) |
| 8 | #145 + #68 | saved, column 13 | both delete (the keep is on #153) |

#160 and #161 are split parts and have no label.

## 6. Not done, or could not be run

- **A trim.** None was made, so the trim, its look in the next pass and probe 3
  (a split around everything a trim keeps must be refused) were not exercised
  on real data.
- **Probe 4** (a digit while the window waits for MATLAB; a number key on
  "Final Check"): not tried ("No I didn't."). The nearest thing that did run:
  on the "Existing review found" card of the last probe, 9 number-key presses
  were refused with a real engine behind the card.
- **Question 5** to Julian (did #34 or #137 look changed at the final check)
  has no answer.
- **Engine tree by pid.** The sampler recorded the size of the tree, not the
  pids of the 24 pool workers. The engine and its launcher were checked by pid
  and exit code; the workers by start time (no MATLAB-named process started
  after 14:58 is left).
- **The split results were not compared with what was drawn**, beyond the
  pixel counts in section 5. That is the reviewer's judgement (section 4).
- Nothing was compared with the MATLAB viewers, no second run, nothing copied
  into `D:\Julian_CNMFe`, nothing ingested, no code changed, no commit.

## 7. Noticed outside the scope, not acted on

- `C_df.txt` row 6 (saved #67) is all zero: the known zero row of
  `extract_DF_F`, here on the window path.
- The saved `neuron.mat` still names the movie on `D:`
  (`D:/Julian_CNMFe/vCA1/Block_Valence/...`), as the copied `review_neuron.mat`
  does (`logs/mat_paths_*.txt`). The engine loaded the scratch copy
  (`nam_mat` comes from the session folder); a MATLAB video viewer opened on
  this result would read the movie from `D:`.
- `review_meta.txt` has `repo_hash: unknown`: the scratch engine root is not a
  git checkout.
- PID 5444 (the open MATLAB review of `091526-pnb99-442um`) was gone before
  this job started. Not looked into.
- The save replaced the headless outputs in the scratch copy as designed
  (`A.txt`, traces, `neuron.mat`, `Coor.mat`, `spatial_footprints.mat`; the
  per-neuron folder went from 159 images to 18). `Cn.mat` was rewritten with
  different bytes of the same size.
- The legacy checkout is second on the MATLAB path for nine of the checked
  names (pre-flight 3).
- The handoff's sizes differ slightly from the measured ones (folder 7.59 GB,
  not about 7.3).

## Preparation and pre-flight (2026-12-14, 14:46 to 14:57)

### Scratch copy

| What | Result |
|---|---|
| Real session folder, listed before the copy | 181 files, 1 subfolder, 7,587,130,476 bytes (`logs/real_session_listing_before.tsv`) |
| Copy to `C:\acorn_scratch\realpass_pnb106\session\AVG5x-TSeries-091526-pnb106-235um-4z-000` | 181 of 181 files equal in name, size and SHA-256; 0 differ (copy 14.8 s, 26.0 s with hashing) |
| Engine root `C:\acorn_scratch\realpass_pnb106\engine_root` | `ca_source_extraction` 106 files, `cnmfe_scripts` 15, `cvx` 1,406, `deconvolveCa` 95, `review_engine\AcornReviewUI.m`: every file equal by SHA-256 |
| Edited `CNMFe_final_save.m` (made by `make_edited_script.py`, 898 -> 966 lines, +93 / -25) | SHA-256 `2A028EF6DBEE59E7...` = required |
| `AcornReviewUI.m` in the engine root | SHA-256 `9236B383E8FDA055...` = required |
| Diff written by the build vs the repo's diff | byte-identical (`D920CB934236C898...`) |
| Live `CNMFe_final_save.m` | unchanged by the build (`DB2039FD8BC2816E...` before and after) |

The copy tool (`tools/copy_verified.py`) is copy-only, refuses an existing
destination and any destination outside the scratch root, and was first run on
a temp folder (copy, four refusal cases). Manifests: `logs/copy_manifest_*.tsv`.

### Pre-flight

| # | Check | Result |
|---|---|---|
| 1 | `git status --short`: exactly the four modified tracked files; `git diff --stat` on the MATLAB sources empty | PASS (`logs/preflight_1_git.txt`); branch `valence-pnb99-mincorr060-2026-12-08`, HEAD `5519583` |
| 2 | Seven test files | PASS: 18 / 46 / 97 / 79 / 127 / 48 / 24 checks, each `RESULT: ALL PASS`, 0 FAIL lines (`logs/preflight_2_test_*.txt`) |
| 3 | `which -all` under `matlab -batch` with the script's own path statements | PASS: all six required names (and seven more) resolve first inside the scratch engine root. MATLAB pid 11476 gone afterwards (`logs/preflight_3_matlab_which.txt`) |
| 4 | Free physical memory, gate 130 GB | PASS: 207.8 GB free of 255.2 GB at 14:56 |
| 5 | Other heavy jobs | No headless run: both watcher logs show only "No new .tif files" in their last 400 lines. MATLAB processes 36144, 21640, 55380 (0.0 / 0.2 / 0.9 GB working set). |
| 6 | Real session folder: no `labels.mat`, `review_checkpoint.mat`, `.review_ui`, `review_assigned.txt` | PASS |

Sleep and hibernate on mains are both off (`logs/preflight_4_5_6.txt`).

## What is in this folder

- `realpass_report.md`: this file.
- `logs/review_ui_small/`: the 43 small files of `.review_ui` (requests,
  replies, journals, checkpoint ids, lock, engine and window log), 105,353
  bytes, each equal to its source by SHA-256. The 5 state files stay in scratch:
  27,361,474 bytes.
- `logs/review_ui_small_probe/`: the 8 files the last probe wrote or rewrote.
- `logs/sampler_20261214_145617.csv` (14:56:17 to 17:09:32, the whole
  afternoon) with its events file and the engine log stamped with sample times;
  `logs/sampler_summary_through_review.txt`, `logs/sampler_summary_probe.txt`.
  The files named `..._through_review` are the same rows up to 16:34, copied
  before the probe.
- `logs/result_check.txt`, `logs/footprint_trajectory.txt`: section 5 and
  fault 1 in full. `logs/shown_vs_saved.txt`: section 4.
- `logs/scratch_session_manifest_after_review.tsv` and
  `..._after_probe.tsv`, the two comparisons of the scratch folder
  (`scratch_before_vs_after_review.txt`, `scratch_after_review_vs_after_probe.txt`),
  the three listings of the real folder, the copy manifests and the pre-flight
  outputs.
- `tools/`: the read-only scripts that made the above. None deletes, moves or
  renames anything.

The scratch folder `C:\acorn_scratch\realpass_pnb106\` is left as it is. The
sampler ended at 17:09:36 on its `STOP` file (0 bytes, left in
`C:\acorn_scratch\realpass_pnb106\sampler\`); its pid 106140 is gone. No
process started for this job is left.
