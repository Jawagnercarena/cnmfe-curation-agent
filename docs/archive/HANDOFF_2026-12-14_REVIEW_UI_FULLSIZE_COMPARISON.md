# Handoff: full-size comparison of the review window with the MATLAB viewers (2026-12-14)

> **DONE 2026-12-14. The three runs were made and all three pairs are identical; the report is [compare_report.md](../../agent/eval/review_ui_compare_2026-12/compare_report.md). Record only: this file lay in `docs/` until 2026-12-15, and its paths, hashes and numbers are those of 2026-12-14 (the code hashes it lists changed on 2026-12-15). Current state: [REVIEW_WINDOW.md](../REVIEW_WINDOW.md).**

For a fresh session in this repo. CLAUDE.md and the memory index load on their
own; this file is everything else you need. Written 2026-12-14 (evening) on the
central machine. Every path, hash and number below was checked that day;
re-check before you rely on one.

## The job

Julian reviews CNMF-E candidates with `CNMFe_final_save.m`. A Python window now
does the screen and the keyboard; MATLAB still computes everything. The window
starts an edited copy of the script under `matlab -batch`; at each prompt,
viewer or merge figure the script writes its neuron set and a request into
`<session>/.review_ui/`, waits for the window's reply file, applies it and
carries on.

On 2026-12-14 Julian reviewed one full-size session in the window, on a scratch
copy, and saved it. Every decision he made is on disk. Call that run **W0**.

This job answers three questions, at full size, with no person at the screen:

1. Fed the same decisions, does the ORIGINAL script with its own MATLAB viewers
   save the same result as the window path did?
2. In W0 the updates brought deleted cells back under the numbers of kept cells
   (cases below). Does the MATLAB path do the same?
3. What does the MATLAB path cost in memory and time?

You make three new runs and compare them:

| Run | What runs | Answered by |
|---|---|---|
| W1 | the window path again: the edited script as the window's engine | the reply files recorded in W0, file for file |
| M1, M2 | the original script, its viewers and its merge code | test doubles for the interactive calls, fed from the same record |

Compare W0 with W1 (does the window path repeat itself), M1 with M2 (does the
MATLAB path repeat itself), and M1 with W0 (the two front ends).

You change no code in the repo. Every run is on a fresh scratch copy; nothing
is written into `D:\Julian_CNMFe` or into the folder that holds W0.

## Decided already -- do not re-open

- The session is `AVG5x-TSeries-091526-pnb106-235um-4z-000` (vCA1,
  Block_Valence) and the decisions are the ones recorded in W0. Do not add,
  drop or "correct" a decision.
- The MATLAB runs use the original, unedited script and the real viewers. Only
  the calls that wait for a person are replaced.
- Bit-for-bit identity is not the pass criterion (red-team finding 7: the real
  merge figure draws random numbers that the window path does not). Report in
  the three grades of step 6.
- No process pool is opened by your launch statements, and no `--pool`
  (red-team finding 8: an open pool makes the background step run serially).
- Not yours: fixing anything you find, any change to the window, the label
  rule, and any use of these results for the real session.

## Where things are

Nothing is committed. All review-window files are untracked on branch
`valence-pnb99-mincorr060-2026-12-08` (HEAD `5519583`); do not commit and do
not switch branch. Python is `PYTHON_EXE` in `agent/local_config.py`, written
`<PYTHON_EXE>` below.

| What | Where |
|---|---|
| W0: session copy with its saved result and the record | `C:\acorn_scratch\realpass_pnb106\session\AVG5x-TSeries-091526-pnb106-235um-4z-000\` (record in `.review_ui\`) |
| W0's engine (edited script + MATLAB sources + class) | `C:\acorn_scratch\realpass_pnb106\engine_root\`; script SHA-256 starts `2A028EF6DBEE59E7`, `review_engine\AcornReviewUI.m` starts `9236B383E8FDA055` |
| Report on W0 | `agent/eval/review_ui_realpass_2026-12/realpass_report.md` (read sections 1 to 5 and 7) |
| W0's manifests | `agent/eval/review_ui_realpass_2026-12/logs/`: `scratch_session_manifest_after_probe.tsv` (the W0 folder as it must still be), `copy_manifest_session.tsv` (SHA-256 of the 181 files of the real session), `real_session_listing_after_probe.tsv` |
| Tools of that job, to copy and adapt | `agent/eval/review_ui_realpass_2026-12/tools/` (`copy_verified.py`, `sampler.py`, `check_result.py`, `footprint_trajectory.py`, `shown_vs_saved.py`, `compare_manifests.py`) |
| Original script, live | `CNMFe_final_save.m`, SHA-256 starts `DB2039FD8BC2816E`; must never be edited |
| Test doubles, as inert text | `review_engine/dev_tools/double_{input,imfreehand,questdlg,cnmfe_manual_merge}.m.txt` |
| How the doubles were launched | `review_engine/dev_tools/run_frontend.py`, `agent/eval/review_ui_redteam_2026-12/rt_run.py` |
| Compare tools (MATLAB) | `review_engine/dev_tools/compare_runs.m`, `compare_merge_logs.m` |
| Protocol and engine start (Python) | `agent/review_ui/protocol.py`, `engine.py`, `scripted.py` |
| Red-team report | `agent/eval/review_ui_redteam_2026-12/redteam_report.md` (read findings 7 and 8, and section 5) |
| Mini-session rig, scratch, may be gone | `C:\Users\julia\AppData\Local\Temp\claude\s\011395758387\scratchpad\rt\` (existed 2026-12-14; red-team report section 5 says how to rebuild it) |
| Running status log and decisions | memory file `project_review_ui_2026-12-09.md` |

Code hashes on 2026-12-14 (SHA-256, first 16); they must be the same when you
finish: `agent/review_ui/review_app.py` `F6DFC71AAED33443`, `protocol.py`
`9067478BCFB230FC`, `scripted.py` `A8C1E0252D3F8017`, `model.py`
`7A6B0D91FCDF321E`, `app.py` `8006FE1E65F93DC5`, `fake_engine.py`
`6E6DA8823208ECD4`, `review_engine/AcornReviewUI.m` `9236B383E8FDA055`,
`review_engine/CNMFe_final_save_review_ui.diff` `D920CB934236C898`.

## W0: what is known going in

The record holds 13 requests (`req_NNNN.json`), 12 replies (`rep_NNNN.mat`), the
neuron set sent with each pass and merge step (`state_NNNN.mat`: `A`, `C`,
`C_raw`, `S`, `ids`, `d1`, `d2`; columns in the order of the neuron object) and
the ids stored with each checkpoint (`ids_stage_N.mat`). A reply names neurons
by engine id; the position of an id in that request's `ids` is the column the
MATLAB viewer would show it at. Replies carry no token.

| Request | Kind | Set size | Recorded answer |
|---|---|---|---|
| 1 | pass, footprint viewer | 104 | 62 deletes, 25 of them motion; 4 splits (two on id 3, position 3; two on id 90, position 86) |
| 2 | question "Intermediate Update" | | Yes |
| 3 | question "Pre-Video Merge" | | Yes |
| 4 | merge step | 45 | 6 groups of 3, 5, 6, 3, 3, 2 (survivor first) |
| 5 | pass, video viewer | 29 | 9 deletes, 3 of them motion; 1 split (id 26, position 16) |
| 6 | question "Video Review" | | No, continue |
| 7 | question "Manual Merge" | | Yes |
| 8 | merge step | 21 | 2 groups of 2 |
| 9 | question "Final Check" | | Delete neurons |
| 10 | pass, footprint viewer | 19 | 1 delete, motion |
| 11 | question "Video Check" | | Skip |
| 12 | question "Final Check" | | Save now |
| 13 | done | 18 | none |

Set sizes in between: 46 after pass 1, 45 after the intermediate update (its
quick merge took one: "2 neurons will be merged into 1"), 29 after merge step
4, 21 after pass 5, 19 after merge step 8, 19 after the final update, 18 saved.
Saved: 17 keep labels, 27 motion deletes. No trim was made.

A split outline is a free shape. The reply holds it as a pixel mask
(`split_px`: one column of 262,144 pixels per outline, MATLAB pixel order): 376,
387, 68 and 25 pixels in reply 1, 224 pixels in reply 5.

Measured in W0 (sampler, one sample per 10 s): engine process tree at most
115.6 GB private bytes and 109.1 GB working set (during the load), 65.9 GB
private while waiting in pass 1, at most 91.7 GB once the 24-worker process
pool was up; lowest free physical memory 94.1 GB of 255.2. Launch to first pass
2 min 26 s; background 119.3 s (ring gather 90.9 s on 24 threads); updates
46.3 / 15.4 / 12.2 / 11.8 s; save 18 s.

The cases of question 2. "Footprint" is the cosine between two footprint
columns, "trace" the Pearson correlation of two `C_raw` rows; measured
2026-12-14 from the W0 files.

| Saved column | Compared with itself in `state_0008.mat` (last set before the final update) | Compared with a neuron Julian deleted |
|---|---|---|
| 16, #137 (id 92) | footprint 0.002, trace 0.073 | #122 (id 83) in `state_0005.mat`, deleted in the video pass: 0.993, 0.998 |
| 8, #34 (id 31) | 0.064, 0.565 | #101 (id 76) in `state_0001.mat`, deleted in pass 1: 0.628, 0.851 |
| 7, #59 (id 46) | 0.808, 0.724 | #90 (id 70) in `state_0010.mat`, motion-deleted at the final check: 0.957, 0.900 |
| 18, #164 (id 109), the part split off #28 | 0.714, 0.931 (207 footprint pixels then; 1,171 saved) | the whole #28 (id 26) in `state_0005.mat`: 0.737, 0.931 |

Footprints whose similarity to themselves across an update fell below 0.60
(`ids_stage_N.mat`): stage 2, id 83 0.301 and id 108 0.271; stage 3, id 96
0.519 and id 65 0.017; stage 6, id 31 0.063 and id 92 0.013.

## Step 1 -- scratch folder

Use `C:\acorn_scratch\compare_pnb106\` (did not exist 2026-12-14; create it; C:
had 1,355 GB free). Not the session scratchpad: it has to outlive a reboot.

```
C:\acorn_scratch\compare_pnb106\
    engine_orig\         the original script and its MATLAB sources
    doubles\             input.m, imfreehand.m, questdlg.m
    spec\                what you build from the record
    runs\W1\<session>\   one fresh copy of the session per run
    runs\M1\<session>\
    runs\M2\<session>\
    snapshots\M1\ , M2\  what the doubles save (below)
    sampler\<run>\
```

- **Session copies.** Each run gets its own fresh copy of the real session
  folder
  `D:\Julian_CNMFe\vCA1\Block_Valence\AVG5x-TSeries-091526-pnb106-235um-4z-000`
  (181 files, 7,587,130,476 bytes, still pending on 2026-12-14). Copy only, the
  destination must not exist, and every file must match
  `copy_manifest_session.tsv` by SHA-256, so each run starts from what W0
  started from. `copy_verified.py` allows only the other job's scratch root:
  work with a copy of it in your tools folder and change the root there. Never
  run anything on a copy twice; a failed attempt keeps its folder and the next
  attempt gets a new copy.
- **`engine_orig\`.** `CNMFe_final_save.m` (must hash `DB2039FD8BC2816E`),
  `ca_source_extraction`, `cnmfe_scripts`, `cvx`, `deconvolveCa`, copied from
  the repo and compared file by file. Then exactly one file of the COPY is
  replaced: `cnmfe_scripts\cnmfe_manual_merge.m`, by the merge double (step 2).
- W1 uses `C:\acorn_scratch\realpass_pnb106\engine_root\` as it is, read-only,
  so that W1 and W0 ran the same files.

Do not run the copy's own `run_final_review.m`.

## Step 2 -- the replay tools (the part that does not exist yet)

Write them into `agent/eval/review_ui_compare_2026-12/tools/`. MATLAB doubles
live as `.m` only in scratch; in the repo they are kept as `.m.txt`.

**a. From the record to a MATLAB spec.** A converter that reads W0's requests,
replies and state files and writes what the doubles need:

- the questions: title and answer, in order (the `questdlg` double as it is);
- per viewer pass: the positions to delete and to motion-delete, and the splits
  as (position, mask), in the order drawn; the set size the viewer must be
  handed;
- per merge step: the groups as positions, survivor first; the set size.

`protocol.read_reply_edits` and `protocol.read_reply_groups` read the replies.

**b. Doubles that take a mask.** The existing `input` and `imfreehand` doubles
take a rectangle. Julian's outlines are free shapes, so `imfreehand` has to
hand back exactly the recorded mask: `createMask()` returns the column reshaped
to `d1` x `d2`. Both viewers apply it as it comes
(`viewNeurons.m:132-137`, `viewNeuronsVideo.m:246-251`). In addition the
doubles must:

- stop the run with a clear error when a viewer or the merge step is handed a
  set whose size is not the recorded one (from then on positions mean other
  neurons);
- save, at the first call of each pass and at the start of each merge step, the
  set they were handed (`A`, `C`, `C_raw`, `S`) into `snapshots\<run>\`, outside
  the session copy. Saving must not touch the neuron object or draw a random
  number;
- print one `[double]` line per pass, merge step and question.

**c. The merge double.** Start from `double_cnmfe_manual_merge.m.txt` (it runs
the real `cnmfe_manual_merge_merge_neurons.m` per group and the FINISH button's
statement) and put back the two set-up statements of the real figure,
`Coor = neuron.get_contours();` and `[img, col0, AA] = neuron.overlapA([], 0.1);`
(`cnmfe_scripts/cnmfe_manual_merge.m:6-7`), as
`agent/eval/review_ui_redteam_2026-12/make_inst_root.py --real-merge-setup`
does. `overlapA` draws random numbers; with the statements in, the MATLAB runs
consume what a person's session consumes.

**d. A replayer for W1.** Start the engine as the window does
(`engine.launch(<copy>, engine_root=<W0's engine root>)`, no `pool`), keep the
window heartbeat fresh (`protocol.touch_window_alive`, every 2 s; the engine
gives up after 600 s without it), and answer each request with W0's reply file
of the same number, byte for byte, written as the protocol writes (temporary
name, then rename). Before each answer check that the request equals the
recorded one (kind, key or view, set size) and, for a pass or a merge step,
that the `ids` of the new state file equal the recorded ones. If not, stop the
engine (`engine.stop`) and report where it parted. `scripted.py` and
`rt_run.py window` show the loop.

**e. Launching M1 and M2.** As `run_frontend.py` does, with two changes: no
`parpool(...)` in the statement, and the process is started without blocking so
it can be sampled:

```
addpath('<doubles>'); session_dir = '<copy>'; try; run('<engine_orig>/CNMFe_final_save.m'); catch acorn_err; disp(getReport(acorn_err, 'extended', 'hyperlinks', 'off')); exit(1); end; exit(0);
```

with `-logfile <a file outside the session copy>` and the spec's path in the
environment. No `%` in the statement. `sampler.py` finds the engine through
`.review_ui\engine.json`, which an M run does not have: give your copy a way to
follow the process tree of the launcher you started (by pid, never by name).

## Step 3 -- try the tools on a mini session first

Before any full-size run, prove both tools on a small crop (192 x 192 px, 2000
frames; a run takes minutes and little memory). The rig named above holds what
is needed if it still exists: `sessions\mini_pnb106_a`, `root_orig\` (original
script and sources), and `runs\r1_window\` (a window-path run with deletes, a
motion delete, a split and a merge group, with its full record).

- Convert the record of `r1_window` with your converter, run the original
  script with your doubles on a fresh copy of the mini session, and compare
  with `r1_window` using `compare_runs.m`. Required: `A`, `C`, `C_raw`, `S`,
  `C_df` max difference 0, labels equal, the text files byte-identical (only
  the `kernel` property compares unequal, as it does between two loads of one
  file). That is what the earlier doubles gave
  (`agent/eval/review_ui_redteam_2026-12/logs/compare_r1.log`).
- Replay the record of `r1_window` with your replayer on another fresh copy,
  with W0's engine root. Same requirement.

For these two mini runs only, keep the launch as `r1_window` had it: a process
pool of 4 opened first (`rt_run.py`'s default). The mini check is about your
tools, not about the pool; the no-pool rule is for full size.

If the rig is gone, rebuild what you need from `review_engine/dev_tools/` and
the red-team report's section 5, in your own scratch folder. If either check
fails, find the cause before going on: the earlier doubles and the scripted
reviewer passed this same comparison, so the first suspect is your tool.

## Step 4 -- pre-flight (any failure: stop and tell Julian)

1. `git status --short` shows the same four modified tracked files
   (`agent/config/animal_params.json`, `agent/config/param_overrides.json`,
   `agent/eval/cohort5_2026-09/LOG.md`,
   `docs/HANDOFF_2026-11-20_3ODOR_STAGING.md`); `git diff --stat` on
   `CNMFe_final_save.m`, `ca_source_extraction`, `cnmfe_scripts`,
   `deconvolveCa`, `utilities` is empty; the hashes above hold.
2. W0 is untouched: every file of its session folder equals
   `scratch_session_manifest_after_probe.tsv`. The real folder on `D:` equals
   `real_session_listing_after_probe.tsv` and still has no `labels.mat`,
   `review_checkpoint.mat`, `.review_ui` or `review_assigned.txt`.
3. One short `matlab -batch` with the script's own path statements and
   `doubles\` added as in step 2e: `which -all` shows `input`, `questdlg` and
   `imfreehand` first in `doubles\`, `cnmfe_manual_merge` as the double in
   `engine_orig\`, and `viewNeurons`, `viewNeuronsVideo`,
   `updateTemporal_endoscope`, `updateSpatial_endoscope`,
   `cnmfe_manual_merge_merge_neurons`, `rebuild_movie_mat`, `extract_DF_F`
   first inside `engine_orig\`. (The legacy checkout `C:\code\CNMF_E_legacy_Biane`
   is second on the MATLAB path for several names.)
4. The MATLAB video viewer loads the movie named inside `review_neuron.mat`,
   which is the file on `D:` (`viewNeuronsVideo.m:81`; the script re-points the
   name only when that file is missing, `CNMFe_final_save.m:248`). So M1 and M2
   read `D:\...\AVG5x-TSeries-091526-pnb106-235um-4z-000.mat` once each, read
   only. Check that its SHA-256 equals the one in `copy_manifest_session.tsv`.
5. Memory, before EACH full-size run: at least 170 GB free physical memory, and
   no more than one other heavy MATLAB job on the machine. My estimate of the
   MATLAB path's highest point is about 130 GB (W0's 91.7 GB with the pool, one
   more double copy of the movie at 30.3 GB because the original script keeps
   the background movie, and two 8-bit copies of the movie in the video viewer
   at 3.8 GB each). It is NOT measured; measuring it is question 3. On
   2026-12-14 evening 212 GB were free. Two elevated `python.exe` processes
   started 2026-11-20 (PIDs 27364 and 6648 that day) are taken to be the BLA
   and vCA1 watchers; their logs (`agent/logs/watcher.log`,
   `agent/logs/watcher_vCA1.log`) show whether a headless run is going. Three
   small MATLAB processes from 2026-12-09 (36144, 21640, 55380) are not yours.

## Step 5 -- the three runs

Order: W1, M1, M2. One at a time; the engine of the last run and all its
workers must be gone (by pid) before the next starts. Tell Julian in one line
when the first full-size run starts; you do not need to wait for him.

For each run:

- sampler on, one sample every 2 s (the runs are short and nobody waits inside
  a pass, so 10 s would miss the plateaus);
- note which path the ring gather took (W0: thread pool, 24 threads) and the
  script's own timers;
- a run that looks stuck is not killed on a hunch: check CPU use and log
  growth first. The real viewers draw every neuron of a pass even with nobody
  watching; how long that takes at full size is not known;
- you may stop a run you started if free physical memory falls below 10 GB.
  Say so in the report;
- afterwards: exit code, the log's last lines, no process of the run left, the
  standard outputs present, `labels` and `motion_delete` of length 104.

If a watcher starts a headless run while one of yours is going, note the times;
it changes your timings, not your numbers. Pausing a watcher is Julian's call.

Extra full-size runs, at most two without asking Julian, and only if M1 and W0
differ by more than each path differs from itself: one MATLAB run whose merge
double lacks the two set-up statements (does the random stream explain it?),
and one pair on instrumented copies (`make_inst_root.py` prints every random
draw of `estimate_time_constant.m`).

## Step 6 -- compare and grade

For each of the three pairs (W0 - W1, M1 - M2, M1 - W0):

- `compare_runs.m` on the two result folders, and the merge logs;
- per saved neuron, column against column: footprint cosine and `C_raw`
  correlation; the lowest of each, and every neuron below 0.999;
- `labels` and `motion_delete` equal or not; if not, which candidates.

For M1 against W0 also, stage by stage: the snapshot of each pass and merge
step against W0's `state_NNNN.mat` of requests 1, 4, 5, 8 and 10 (set size;
lowest footprint cosine and trace correlation, column against column), so that
the first stage at which the two paths part can be named.

Known differences that are not findings: `review_meta.txt` (times, `ui:`),
the time in the merge logs' file names, the `kernel` property.

Grade each pair, in these words:

- **IDENTICAL**: `A`, `C`, `C_raw`, `S`, `C_df` max difference 0, labels and
  motion deletes equal, the six text files byte-identical.
- **EQUIVALENT**: not identical, but the same set size at every stage, labels
  and motion deletes equal, and the pair differs by no more than the larger of
  W0 - W1 and M1 - M2.
- **DIFFERENT**: anything else. Name the first stage that differs and by how
  much.

Question 2, from M1 (and M2 if it differs): the four cases of the table above,
measured the same way against the same W0 states, and the six similarities
below 0.60, read from M1's snapshots. Say plainly whether the MATLAB path saved
the deleted #122 in column 16.

Question 3: for W1, M1 and M2 beside W0, the highest private bytes and working
set of the engine tree, the level held during pass 1 and after the pool
started, the lowest free physical memory, the run time and the script's timers.
A run under doubles is not a person's session (no waiting, no visible figure):
say what the numbers are and are not.

## Out of scope

Any fix or code change; the window's open findings; the label rule; trims
(none was made); a second session; copying a result into `D:\Julian_CNMFe`;
ingest; a commit.

## Constraints particular to this job

- Read-only: `D:\Julian_CNMFe`, the server, the backup disk, and all of
  `C:\acorn_scratch\realpass_pnb106\` (W0 and its engine root; nothing is
  written there and nothing is run on its session folder).
- You write only inside `C:\acorn_scratch\compare_pnb106\`, your session
  scratchpad and `agent/eval/review_ui_compare_2026-12/`. Nothing is deleted,
  moved or renamed anywhere else; in your own scratch folder keep failed runs.
- No file of the repo's window code, engine class, MATLAB sources or tests is
  edited. The live `CNMFe_final_save.m` is not edited.
  `C:\code\CNMF_E_legacy_Biane` is not touched.
- One full-size MATLAB of yours at a time. Do not end a process you did not
  start, and none by name.
- Never `091526-pnb99-442um`.
- ASCII only in every file you write; no `%` in a `-batch` statement.

## What to hand back

`agent/eval/review_ui_compare_2026-12/compare_report.md` (the folder does not
exist yet), with `logs/` and `tools/` (doubles as `.m.txt`). In this order:

1. The three grades, one line each, and the answer to question 2 in one line.
2. The stage table for M1 against W0.
3. The four cases and the six similarities in the MATLAB path.
4. Memory and time, the four runs side by side.
5. What failed, what was not run, and what you could not check.
6. Anything noticed outside the scope, not acted on.

Every number measured unless marked; N for every count. Then add a status entry
to the memory file `project_review_ui_2026-12-09.md` and bring its line in
`MEMORY.md` up to date.
