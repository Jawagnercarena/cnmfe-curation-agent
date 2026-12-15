# Full-size comparison of the review window with the MATLAB viewers -- report (2026-12-14)

STATUS: COMPLETE (2026-12-14, 19:06). Three full-size runs were made (W1, M1,
M2), each once, on its own fresh copy. None failed and none was repeated.

Brief: `docs/HANDOFF_2026-12-14_REVIEW_UI_FULLSIZE_COMPARISON.md`. Session
`AVG5x-TSeries-091526-pnb106-235um-4z-000`, scratch copies only. W0 is Julian's
review of 2026-12-14 in the window; W1 is the window path answered with W0's
reply files; M1 and M2 are the original `CNMFe_final_save.m` with its own
viewers and merge code, answered by test doubles fed from the same record.
Every number is measured unless marked otherwise. "#" is the number the window
showed, "id" the engine's id, as in the report on W0.

## 1. Grades, and the answer to question 2

| Pair | Grade |
|---|---|
| W0 - W1, the window path against itself | **IDENTICAL** |
| M1 - M2, the MATLAB path against itself | **IDENTICAL** |
| M1 - W0, the MATLAB path against the window path | **IDENTICAL** |

**Question 2: yes.** The MATLAB path saved the deleted #122 in column 16, under
the number of #137 (footprint 0.993, trace 0.998 against #122 as Julian deleted
it), and the other three cases and all six similarities are the same as in W0.

What each grade rests on (`logs/compare_runs_full_size.log`, `logs/pair_*.txt`):

| | W0 - W1 | M1 - M2 | M1 - W0 |
|---|---|---|---|
| Final neurons | 18 / 18 | 18 / 18 | 18 / 18 |
| `A`, `C`, `C_raw`, `S`, `C_df`, largest absolute difference | 0 for all five | 0 for all five | 0 for all five |
| `labels` (17 keep of 104) and `motion_delete` (27) | equal | equal | equal |
| `A.txt`, `C.txt`, `C_raw.txt`, `S.txt`, `C_df.txt`, `Cnn.txt` | 6 of 6 byte-identical | 6 of 6 | 6 of 6 |
| Per saved neuron (N = 18): lowest footprint cosine / lowest `C_raw` correlation | 1.000000 / 1.000000 | 1.000000 / 1.000000 | 1.000000 / 1.000000 |
| Saved neurons below 0.999 on either | 0 of 18 | 0 of 18 | 0 of 18 |
| Merge logs (2 each): set before the merge, columns merged away | equal, 16 of 45 and 2 of 21 | equal | equal |
| `neuron.mat` properties equal | 16 of 17 (`kernel`) | 16 of 17 (`kernel`) | 16 of 17 (`kernel`) |
| `spatial_footprints.mat`, `Coor.mat`, `Cn.mat` | equal | equal | equal |
| Set size at every stage | 104, 45, 29, 21, 19 in both | same | same |

Differences that are not findings, as the brief lists them: `review_meta.txt`
(times; `ui: python` on the window path only), the time in the merge logs'
file names, the `kernel` property.

For the comparison of the two front ends this means: fed Julian's decisions,
the original script with its own viewers saves the result the window path
saved, bit for bit, labels included. So everything the report on W0 says about
the saved neurons and the labels (its section 5) is true of the MATLAB path as
well.

Random numbers (red-team finding 7): both MATLAB runs made the draws of the
real merge figure, 45 at the first merge step and 21 at the second (logged by
the merge double: "overlapA drew 45 random colours", "... 21 ..."); the window
path makes none there. The results are identical all the same. Whether
`estimate_time_constant.m` drew a random number in any of these runs is not
known (no instrumented run was made; section 5).

## 2. Stage table, M1 against W0

The set the MATLAB viewer or merge step was handed (saved by the doubles)
against the set W0's engine exported for the same request
(`logs/stages_M1_vs_W0.txt`). Column against column; N = the set size.

| Request | Stage | Set size M1 / W0 | Footprints `A` | Lowest footprint cosine | Lowest `C_raw` correlation | `C`, `C_raw`, `S`: largest difference |
|---|---|---|---|---|---|---|
| 1 | pass, footprint viewer | 104 / 104 | exactly equal | 1.000000 | 1.000000 | 0 |
| 4 | merge step | 45 / 45 | exactly equal | 1.000000 | 1.000000 | 0 |
| 5 | pass, video viewer | 29 / 29 | exactly equal | 1.000000 | 1.000000 | 0 |
| 8 | merge step | 21 / 21 | exactly equal | 1.000000 | 1.000000 | 0 |
| 10 | pass, footprint viewer | 19 / 19 | exactly equal | 1.000000 | 1.000000 | 0 |

There is no stage at which the two paths part.

Precision: W0's state files hold `A` in double and the traces in single, so at
these five stages the footprints were compared in double and the traces in
single. The saved results (section 1) were compared in double throughout.

The same table for the other two pairs: W1 against W0, the five state files:
identical, ids equal (`logs/stages_W1_vs_W0.txt`). M1 against M2, all seven
snapshots, in double: identical (`logs/stages_M1_vs_M2.txt`).

A control, because a table of zeros invites the question: the same tool on
M1's set just before the final update against its set just after it reports
18 of 19 footprints below 0.999, two below 0.60
(`logs/control_compare_sets_detects_a_difference.txt`).

## 3. The four cases and the six similarities in the MATLAB path

Measured on M1's saved result against the same W0 states as in the brief
(`logs/question2_M1.txt`; M2 gives the same file, `logs/question2_M2.txt`).
"Footprint" is the cosine of two footprint columns, "trace" the Pearson
correlation of two `C_raw` rows.

| Saved column (M1) | With itself in W0's `state_0008.mat` | With a neuron Julian deleted |
|---|---|---|
| 16, #137 (id 92), 178 px | footprint 0.002, trace 0.073 | #122 (id 83) in `state_0005.mat`: 0.993, 0.998 |
| 8, #34 (id 31), 451 px | 0.064, 0.565 | #101 (id 76) in `state_0001.mat`: 0.628, 0.851 |
| 7, #59 (id 46), 1,494 px | 0.808, 0.724 | #90 (id 70) in `state_0010.mat`: 0.957, 0.900 |
| 18, #164 (id 109), 1,171 px | 0.714, 0.931 | the whole #28 (id 26) in `state_0005.mat`: 0.737, 0.931 |

Every value equals the brief's value for W0. Plainly: **the MATLAB path saved
the deleted #122 in column 16.** That column has next to nothing in common
with the #137 Julian kept (0.002).

A footprint's similarity to itself across each update, from M1's own
snapshots (the set just before the update against the set just after it):

| Update | Neurons compared | Below 0.60 in M1 | W0 stored |
|---|---|---|---|
| Intermediate | 45 | id 83 (#122) 0.301; id 108 (#163) 0.271 | 0.301; 0.271 |
| After merge step 4 | 29 | id 96 (#145) 0.519; id 65 (#85) 0.017 | 0.519; 0.017 |
| Final | 19 | id 31 (#34) 0.063; id 92 (#137) 0.013 | 0.063; 0.013 |
| After the final-check delete | 18 | none (lowest 0.829) | none |

The same six, and no seventh. Over all 111 comparisons the largest difference
from the value W0's engine stored is 7.6e-14. (The MATLAB path has no ids; the
columns are named by W0's ids of the same stage, which is sound here because
the sets are identical stage by stage, section 2.)

What follows from it: the deleted cells come back in the update statements,
which both front ends run unchanged. The window is not the cause. The MATLAB
flow gives no sign of it: the logs of M1 and M2 hold no line about a reshaped
footprint (0 lines), and by reading neither viewer has such a notice.

## 4. Memory and time, the four runs side by side

Process tree of the run, sampled every 2 s for W1, M1, M2 (median 2.1 to
2.3 s, longest gap 4.4 / 5.2 / 6.1 s) and every 10 s for W0 (from the report
on W0). GB = 2^30 bytes. Durations with a decimal are the script's own timers
unless marked.

| | W0 (window, Julian) | W1 (window, replay) | M1 (MATLAB) | M2 (MATLAB) |
|---|---|---|---|---|
| Highest private bytes | 115.6 GB | 115.6 GB | **152.1 GB** | **151.8 GB** |
| ... reached in | 5 s after the movie load | background step, during "demean + downsample" | the save | the save |
| Highest working set | 109.1 GB | 112.2 GB | 147.0 GB | 144.4 GB |
| Highest before the process pool (background step) | 115.6 GB | 115.6 GB | 115.6 GB | 108.0 GB sampled |
| Level in pass 1 | 65.9 GB | 66.0 GB | 96.5 GB | 96.6 GB |
| With the 24-worker pool up, outside the video pass and the save | at most 91.7 GB | 91.3 to 91.7 GB | 121.4 to 121.9 GB, one sample of 125.6 GB | 121.0 to 121.5 GB |
| Highest in the video pass | (window: no movie in MATLAB) | 91.3 GB | 129.3 GB | 129.0 GB |
| Lowest free physical memory (of 255.2 GB) | 94.1 GB | 98.9 GB | 67.8 GB | 75.7 GB |
| Highest commit charge (limit 431.2 GB) | 185.4 GB | 185.3 GB | 221.9 GB | 221.5 GB |
| Processes in the tree, most | 26 | 27 | 27 | 27 |
| Launch to the first pass | 2 min 26 s | 2 min 33 s | 2 min 11 s | 2 min 10 s |
| Background step | 119.3 s | 128.2 s | 107.7 s | 106.8 s |
| ... ring gather, 24 threads | 90.9 s | 89.6 s | 89.2 s | 89.4 s |
| ... demean + downsample | 15.3 s | 26.9 s | 6.8 s | 5.1 s |
| Intermediate update | 46.3 s | 46.0 s | 49.9 s | 50.7 s |
| Update after merge step 4 | 15.4 s | 15.7 s | 18.8 s | 19.0 s |
| Final update | 12.2 s | 12.4 s | 17.1 s | 15.2 s |
| Update after the final-check delete | 11.8 s | 11.6 s | 14.1 s | 13.9 s |
| Labels and save (W0: "Save now" to the closing request; others: between the two log lines, sampler clock) | 18 s | 12.1 s | 25.3 s | 15.3 s |
| Pass 1 in the MATLAB viewer, 104 neurons, nobody answering | | | 3.2 s | 3.9 s |
| Video pass in the MATLAB viewer, 29 neurons, with the movie load | | | 33.3 s | 32.0 s |
| Final-check pass in the MATLAB viewer, 19 neurons | | | 2.2 s | 2.2 s |
| Whole run, launch to exit | 87 min 16 s | 4.6 min (275 s) | 5.3 min (319 s) | 5.0 min (303 s) |
| Exit code; processes left | 0; none | 0; none of 27 | 0; none of 27 | 0; none of 27 |

Per-phase tables: `logs/memory_time_{W1,M1,M2}.txt`.

Question 3 in short: the MATLAB path holds about 30 GB more than the window
path through the whole review (96.5 against 66.0 GB in pass 1; about 121.5
against 91.5 GB once the pool is up), 129 GB in the video viewer, and 152 GB
for a few seconds at the save. In computing time it costs 5.0 to 5.3 min
against 4.6 min.

Where the extra memory sits (the sizes are measured; the attribution is by
reading the script, not by a memory profile):

- 30.5 GB from the background step on: one double copy of the movie is
  30.29 GB (the script's own line "Loading all data requires 30.29 GB RAM").
  The original script keeps the background movie `Ybg`; the edited script
  clears it on the window path.
- 7.6 GB more in the video pass: the viewer loads the movie and flips it, two
  8-bit copies of 3.79 GB each (512 x 512 x 15,506 bytes).
- 30.4 GB more at the save: right after `labels.mat` and `review_meta.txt` are
  written, the original script re-centres `Ybg`, which holds the old and the
  new copy at once. The window path leaves that statement out. The brief's
  estimate of about 130 GB matches the review itself (129.3 GB measured); it
  did not count this step.

The updates of the MATLAB path took 2 to 5 s longer each than the window
path's, in both runs (N = 2 per path). The cause was not looked for.

What these numbers are and are not:

- A run under doubles has no waiting. The memory LEVELS are what a person's
  session holds; a person holds them for the length of the review (pass 1 of
  W0 took 68 min 44 s at 65.9 GB; the MATLAB path would sit at 96.5 GB).
- The viewer times are the time MATLAB needs to build each neuron's figure
  content with nobody answering. With the doubles nothing waits for a key
  between neurons, so whether MATLAB painted the figures was not checked and
  the cost of painting is not in these numbers.
- A spike shorter than the sampling interval is not in the table. M2's
  background step shows it: 108.0 GB sampled where M1 and W1 show 115.6 GB.
- My sampler counts the launcher process above MATLAB as well (about 0.01 GB);
  W0's did not. W1 reproduces W0's three levels to 0.1 GB (115.6, 66.0, 91.7),
  so the two samplers agree.
- Nothing else heavy ran: both watcher logs show only "No new .tif files"
  from 18:00 until I looked at 19:02 (63 lines each, 0 other); free memory
  was 209 to 211 GB before each run and 211 GB after.

## 5. What failed, what was not run, what could not be checked

Failed: nothing. Every run ended with exit code 0, its standard outputs present
(12 of 12), `labels` and `motion_delete` of length 104, no checkpoint left, no
"interrupted", "not split" or MATLAB error line in its log. The one warning in
the MATLAB-path logs is MATLAB noting that `input` shadows a built-in, which is
the double.

Not run:

- The two optional extra runs (a MATLAB run without the merge figure's set-up
  statements; a pair on instrumented copies). The brief allows them only when
  M1 and W0 differ by more than each path differs from itself; nothing differs.
  So how many random numbers `estimate_time_constant.m` drew is not known, on
  either path.
- A trim, a resume, a second session, another MATLAB release than R2023b.

Could not check, or checked only this far:

- One session and one set of decisions. "Identical" is shown for this review,
  not for every review.
- The doubles stand in for the keyboard, the freehand outline and the clicks
  on the merge figure. The merge figure's own picking (nearest centre to a
  click), its "cancel", "remove" and "NEW" buttons, and closing it without
  FINISH were not exercised; the record holds finished groups only.
- Whether the MATLAB figures were painted (section 4).
- Intermediate traces of M1 against W0 in single precision only (section 2).
- The real folder on `D:` was checked by name, size and modification time
  (181 files, 7,587,130,476 bytes, unchanged) and the movie by SHA-256
  (unchanged, before and after); the other 180 files were not hashed again at
  the end. M1 and M2 each read that movie once, read only.

How I know the tools did not make the result: section "How the runs were made"
below (mini-session check against a reference run, two negative tests, the
control in section 2).

## 6. Noticed outside the scope, not acted on

- **The highest memory point of the original script is its save.** 152 GB on
  this session, 30 GB above the level of the review, after the reviewer's last
  answer. By reading (not tested): the statement that causes it sits after
  `labels.mat` is written and before any output file, and its result is not
  used by any later line (the report on W0 says the same of the window path's
  omission). This is the path the remote reviewers run.
- **Both viewers swallow errors.** `viewNeurons` and `viewNeuronsVideo` catch
  every error inside their loop and go on with a partial pass. The earlier
  test doubles signalled a mismatch with `error()`; by reading, a viewer
  would have swallowed it. Mine end MATLAB instead (below).
- `C_df.txt` row 6 is all zero in all four results (the known zero row of
  `extract_DF_F`).
- All four saved `neuron.mat` files name the movie on `D:`.
- `review_meta.txt` has `repo_hash: unknown` in all runs (scratch roots are
  not git checkouts).
- "demean + downsample" took 5.1, 6.8, 15.3 and 26.9 s in the four runs, on
  the same statements. Not looked into.
- W0's record holds 14 requests, not 13: number 14 is the "Existing review
  found" probe made after the review, from another engine. The converter and
  the replayer take only the requests that carry the token of request 1.
- The brief's pre-flight names a folder `utilities`; it is
  `ca_source_extraction/utilities` and is covered by that path.
- Three MATLAB processes from 2026-12-09 (21640, 36144, 55380) are still
  open. Left alone.

## How the runs were made

Times of 2026-12-14: pre-flight 18:35; W1 18:44:07 to 18:48:42; M1 18:49:05
to 18:54:24; M2 18:54:48 to 18:59:50; comparisons and end checks to 19:03.

### Scratch folder `C:\acorn_scratch\compare_pnb106\`

2,014 files, 23.0 GB at the end (`logs/scratch_listing_end.tsv`). Left as it
is.

| What | Result |
|---|---|
| `engine_orig\` | script and four source folders copied from the checkout, 1,623 files, each equal by SHA-256; script `DB2039FD8BC2816E`; then one file replaced, `cnmfe_scripts\cnmfe_manual_merge.m`, by the merge double. Checked again afterwards: 1 of 1,622 source files differs, that one (`logs/copy_manifest_engine_*.tsv`) |
| `doubles\` | `input.m`, `imfreehand.m`, `questdlg.m` (the existing one, unchanged), `acorn_double_stop.m`; each equal to its `.m.txt` in the repo |
| `runs\W1`, `runs\M1`, `runs\M2` | three copies of the real session, 181 files each, every file equal by SHA-256 to its source and to W0's starting manifest (181 unchanged, 0 changed; `logs/copy_*_vs_w0_start.txt`) |
| `spec\spec_w0.json` | the decisions for the doubles, from W0's record (copy in `logs/`) |
| `snapshots\M1`, `snapshots\M2` | 7 files each: the set of every pass and merge step, and the set after each merge step |
| `exports\` | the four saved results as plain arrays, for the Python comparisons |
| `mini\` | the mini-session check |

W1 ran on W0's engine root as it is (`2A028EF6DBEE59E7`, class
`9236B383E8FDA055`, both checked before and after).

### The replay tools (`tools/`)

- `record_to_spec.py`: record to spec. Ids become viewer positions; each
  outline becomes its pixel list; the splits are checked to be in viewer order
  (they are: positions 3, 3, 86, 86 and 16). Its summary reproduces the
  brief's table of W0 (`logs/record_to_spec_w0.txt`).
- `double_input.m.txt`, `double_imfreehand.m.txt`: the viewer doubles.
  `imfreehand` hands back exactly the recorded mask. Every answer is checked
  against the neuron the viewer is at.
- `double_cnmfe_manual_merge.m.txt`: the merge double, with the real figure's
  two set-up statements put back.
- `replay_w1.py`: starts the engine as the window does (no pool), keeps the
  heartbeat, compares each request and the ids of each state file with the
  record, and answers with the recorded reply bytes (12 of 12 byte-identical).
- `run_frontend_m.py`: starts the original script without blocking (no pool
  statement) and samples the tree of the launcher it started, by pid
  (`tree_sampler.py`).

Where I went beyond the brief, or chose:

1. A mismatch ends MATLAB with exit code 2 (`acorn_double_stop.m`) instead of
   raising an error, because the viewers swallow errors (section 6).
2. The merge double also saves the set AFTER the merge. Section 3's
   similarities across the two updates that follow a merge need it.
3. The converter refuses a record with a trim or with splits drawn out of
   viewer order. W0 has neither; supporting them would have been untested code.
4. Both drivers would have ended their own process tree if free memory had
   fallen below 10 GB, as the brief allows. It never came near (lowest
   67.8 GB).

### Mini-session check (192 x 192 px, 2000 frames, pool of 4 as the reference had)

The red team's rig still existed. Reference: its window-path run `r1_window`
(deletes, a motion delete, a split, a merge group).

| Check | Result |
|---|---|
| Original script + my doubles, on a fresh copy, against `r1_window` | `A`, `C`, `C_raw`, `S`, `C_df` max difference 0; labels equal (19 keep of 35, 1 motion); six text files byte-identical; only `kernel` unequal; merge log equal (`logs/compare_mini.log`) |
| My replayer with W0's engine root, on another fresh copy, against `r1_window` | the same in every line |
| Sets at each stage, both runs against `r1_window` | identical (`logs/stages_mini.txt`) |
| Negative test: spec with a wrong set size at the merge step | MATLAB ended there, exit code 2, "merge step 1 (request 4) was handed 32 neurons, the record has 33" |
| Negative test: spec with a wrong set size at the video pass | MATLAB ended there, exit code 2, from inside the viewer's own try / catch |

After the mini check the two drivers got one change, to the sampler only (the
process listing is warmed up before the launch; a row carries the time its
sample began). The doubles, the converter and the replay logic were not
changed between the mini check and the full-size runs.

### Pre-flight (18:35 to 18:43) and end checks (19:01)

| # | Check | Before | After |
|---|---|---|---|
| 1 | Branch `valence-pnb99-mincorr060-2026-12-08`, HEAD `5519583`, the same four modified tracked files, `git diff --stat` on the MATLAB sources empty, the eight code hashes and the live script | PASS | PASS, all hashes unchanged |
| 2 | W0's session folder against its manifest (97 files, SHA-256) | PASS | PASS, 0 changed |
| 2 | Real folder on `D:` against its listing; no `labels.mat`, `review_checkpoint.mat`, `.review_ui`, `review_assigned.txt` | PASS | PASS |
| 3 | `which -all`: `input`, `questdlg`, `imfreehand` first in `doubles\`; `cnmfe_manual_merge` the double in `engine_orig\`; 16 more names first inside `engine_orig\` | PASS (`logs/preflight_3_matlab_which.txt`) | |
| 4 | Movie on `D:` equals the manifest's SHA-256 (`3C0D6058929877C9`) | PASS | PASS |
| 5 | Free physical memory before each run (gate 170 GB) | 209.1 / 211.0 / 211.3 GB | 211.3 GB |

MATLAB was started 10 times in this job (3 full-size runs, 4 mini runs, 3
short calls for the path check and the comparisons), one at a time; each was
confirmed gone, the runs by every pid of their tree. No MATLAB process started
after 18:00 is left. Nothing was written under `D:\Julian_CNMFe` or
`C:\acorn_scratch\realpass_pnb106`, no repo code was changed, nothing was
committed.

## What is in this folder

- `compare_report.md`: this file.
- `tools/`: everything above; the MATLAB doubles and the export helper as
  `.m.txt`. `build_scratch.py` writes them into scratch as `.m`.
- `logs/compare_runs_full_size.log`: `compare_runs.m` and
  `compare_merge_logs.m` on the three pairs.
- `logs/pair_*.txt`: the three pairs neuron by neuron.
- `logs/stages_*.txt`: the stage tables; `logs/question2_*.txt`: section 3 for
  M1, M2, W1 and W0.
- `logs/memory_time_*.txt`, and per run in `logs/run_{W1,M1,M2}/` the sampler
  CSV, the MATLAB log with the time each line was seen, the events and the
  run summary.
- `logs/preflight_*.txt`, `logs/end_checks_repo_w0_real.txt`, the copy
  manifests, `logs/scratch_listing_end.tsv`, `logs/mini/`. The three MATLAB
  logs in `logs/mini/` are copies with one non-ASCII character per file (a
  dash the script itself prints on the slow background path) replaced by "?";
  the untouched logs are in scratch under `mini\out\`.

To run a pair again: a fresh copy with `copy_verified.py`, then
`replay_w1.py <label> <copy> <engine root> <record> <out>` or
`run_frontend_m.py <label> <copy> <engine_orig> <doubles> <spec> <snapshots> <out>`;
each tool's header gives the rest.
