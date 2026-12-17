# Handoff: the first real review pass in the Python review window (2026-12-14)

> **DONE 2026-12-14. Julian reviewed and saved the session on a scratch copy; the report is [realpass_report.md](../../agent/eval/review_ui_realpass_2026-12/realpass_report.md). Record only: this file lay in `docs/` until 2026-12-15, and its paths, hashes and numbers are those of 2026-12-14 (the engine class has changed since, so a new pass needs a new engine copy). Current state: [REVIEW_WINDOW.md](../REVIEW_WINDOW.md).**

For a fresh session in this repo. CLAUDE.md and the memory index load on their
own; this file is everything else you need. Written 2026-12-14 on the central
machine. Every path, hash and number below was checked that day; re-check
before you rely on one.

## The job

Julian reviews CNMF-E candidates with `CNMFe_final_save.m`. A Python window
(Tk + matplotlib) now does the screen and the keyboard; MATLAB still computes
everything. The window starts the script under `matlab -batch`; at each prompt,
viewer or merge figure the script writes its neuron set and a request into
`<session>/.review_ui/`, waits for the window's reply file, applies it and
carries on.

So far the window has only ever run with real MATLAB on small crops (192 x 192
px, 2000 frames), hidden, driven by scripts. A red team found three blocking
faults (2026-12-13); they are fixed and checked. This job is the first time
that a person reviews a full-size session in it:

- **Julian reviews** one real pending session, at the screen, start to "Save
  now".
- **You** prepare a scratch copy of the session and of the engine, run the
  pre-flight checks, hand Julian the command, watch and measure while he
  reviews (read-only), check the result, and report.

You change no code. The pass runs on a scratch COPY; nothing is written into
`D:\Julian_CNMFe`, and nothing is copied back there.

## Decided already -- do not re-open

- The session is `AVG5x-TSeries-091526-pnb106-235um-4z-000` (vCA1,
  Block_Valence). It runs as a scratch copy outside the data root.
- The live `CNMFe_final_save.m` is not edited. The engine is a scratch copy of
  the MATLAB side with the script edit applied (`--engine-root`).
- No `--pool` (red-team finding 8: an open process pool makes the background
  step run serially at full size).
- What comes after is not yours: the full-size comparison against the MATLAB
  viewers is the next handoff, and whether these labels are ever used for the
  real session is Julian's decision.

## Where things are

Nothing is committed. All review-window files are untracked on branch
`valence-pnb99-mincorr060-2026-12-08`; do not commit and do not switch branch.

| What | Where |
|---|---|
| Launcher | `agent/review_gui.py` (its docstring lists the commands) |
| Window code | `agent/review_ui/` |
| MATLAB side | `review_engine/AcornReviewUI.m`, SHA-256 starts `9236B383E8FDA055` |
| The script edit, as a diff only | `review_engine/CNMFe_final_save_review_ui.diff`, SHA-256 starts `D920CB934236C898` |
| Builds the edited script | `review_engine/dev_tools/make_edited_script.py <repo> <out_root> <diff_path>` (reads the live file, writes a copy elsewhere) |
| Tests | `agent/test_review_ui_{orient,stats,panels,protocol,window,reference,winlog}.py`; on 2026-12-14: 18 / 46 / 97 / 79 / 127 / 48 / 24 checks, all `RESULT: ALL PASS` |
| Red-team report | `agent/eval/review_ui_redteam_2026-12/redteam_report.md` (read section 1, findings 6 to 9, and section 4) |
| Fix report | `agent/eval/review_ui_fixes_2026-12/fix_report.md` (read sections 1, 4 and 5) |
| Running status log and decisions | memory file `project_review_ui_2026-12-09.md` |

Python is `PYTHON_EXE` in `agent/local_config.py`; written `<PYTHON_EXE>` below.

The session, as read on 2026-12-14 from
`D:\Julian_CNMFe\vCA1\Block_Valence\AVG5x-TSeries-091526-pnb106-235um-4z-000`:

- pending: no `labels.mat`, no `review_checkpoint.mat`, no `.review_ui`, no
  `review_assigned.txt`;
- 159 candidates in the files, 55 auto-rejected, **104 shown** to the reviewer;
- movie 512 x 512, 15,506 frames, 8-bit; the `.tif` (3.9 GB) and the movie
  `.mat` (3.0 GB) are both in the folder; the whole folder is about 7.3 GB;
- one double-precision copy of the movie is 30.3 GB (computed, d1 x d2 x T x 8).

## Step 1 -- scratch folder

Use `C:\acorn_scratch\realpass_pnb106\` (C: is the NVMe disk; 1,363 GB free on
2026-12-14). It did not exist that day; create it. It has to outlive a reboot,
because the next handoff replays this review from it, so do NOT use your
session scratchpad for these two folders:

- `...\session\AVG5x-TSeries-091526-pnb106-235um-4z-000\` -- a copy of the
  whole session folder, under its own name (the script finds the movie by the
  folder name). Copy only: the source is opened for reading, the destination
  must not exist beforehand, nothing is moved or deleted. Then compare name,
  size and SHA-256 of every file with the source.
- `...\engine_root\` -- copies of `ca_source_extraction`, `cnmfe_scripts`,
  `cvx`, `deconvolveCa` and `review_engine\AcornReviewUI.m` from the repo, plus
  the edited script made by `make_edited_script.py` (give it a diff path inside
  your scratch folder, not the repo's diff file).
  Required: the edited `CNMFe_final_save.m` has SHA-256 starting
  `2A028EF6DBEE59E7` (the hash of the copy every MATLAB check so far ran) and
  the class `9236B383E8FDA055`. The diff it writes should be byte-identical to
  the repo's; if only header lines differ, say so and go on; if anything else
  differs, stop.

Before the copy, save a listing of the real session folder (name, size,
modification time of every file). You compare against it at the end.

The copy holds a `run_final_review.m`. Do not run it: it is the launcher of the
MATLAB front end.

## Step 2 -- pre-flight (any failure: stop and tell Julian)

1. `git status --short` shows exactly four modified tracked files
   (`agent/config/animal_params.json`, `agent/config/param_overrides.json`,
   `agent/eval/cohort5_2026-09/LOG.md`,
   `docs/HANDOFF_2026-11-20_3ODOR_STAGING.md`), and
   `git diff --stat -- CNMFe_final_save.m ca_source_extraction cnmfe_scripts deconvolveCa utilities`
   prints nothing.
2. The seven test files pass with the counts in the table above.
3. One short MATLAB call that adds the engine root's folders to the path the
   way the script does and prints `which` for `AcornReviewUI`,
   `updateTemporal_endoscope`, `updateSpatial_endoscope`, `viewNeurons`,
   `rebuild_movie_mat` and `extract_DF_F`. Every one must resolve inside
   `C:\acorn_scratch\realpass_pnb106\engine_root`. (The legacy checkout
   `C:\code\CNMF_E_legacy_Biane` is on the saved MATLAB path and can shadow
   functions.) No `%` in a `-batch` statement. Confirm that MATLAB is gone
   afterwards.
4. Memory. My estimate of the engine's peak, NOT measured: about 100 GB during
   the background step (three double copies of the movie plus temporaries),
   about 60 GB after that (the window path clears one copy). Start only with at
   least **130 GB of free physical memory**. On 2026-12-14: 255 GB installed,
   168 GB free.
5. Other heavy jobs. Not yours, never to be stopped by you:
   - MATLAB PID 5444, started 2026-12-08 16:07: Julian's own review of another
     session; 11 GB working set but 99 GB private bytes on 2026-12-14.
   - MATLAB PIDs 21640, 36144, 55380, started 2026-12-09 13:35 (identified
     earlier as the VS Code MATLAB language server; not re-checked).
   - Two elevated `python.exe`, PIDs 27364 and 6648, started 2026-11-20: taken
     to be the BLA and vCA1 watchers (not verified which is which). Their logs
     `agent/logs/watcher.log` and `agent/logs/watcher_vCA1.log` were both
     written on 2026-12-14 at 13:17. A watcher starts a headless MATLAB run
     (about 75 GB) when a new session arrives.
   Look at the tails of the two watcher logs and at the MATLAB process list. If
   a headless run is in progress, or memory is short, tell Julian the numbers;
   whether to wait or to pause a watcher is his decision.
6. The real session folder still has no `labels.mat`, `review_checkpoint.mat`,
   `.review_ui` or `review_assigned.txt`.

## Step 3 -- the command, and what to tell Julian before he starts

Julian starts the window himself, in his own terminal, so that it does not hang
on one of your tool calls. Give him this one line with `<PYTHON_EXE>` filled in:

    & "<PYTHON_EXE>" C:\code\CNMF_E_LEGACY_BIANE_CLAUDE\agent\review_gui.py review "C:\acorn_scratch\realpass_pnb106\session\AVG5x-TSeries-091526-pnb106-235um-4z-000" --engine-root "C:\acorn_scratch\realpass_pnb106\engine_root" --area vCA1

- Always the FULL path of the scratch copy. A bare session name is looked up
  under `D:\Julian_CNMFe` and would open the real session.
- `--area vCA1` because a folder outside the data root has no area, and the
  kept-cell ranges would be missing.
- No `--pool`, `--fake`, `--autopilot` or `--take-over`.

Tell him, briefly:

- MATLAB first loads the movie and rebuilds the background. The script's own
  comment puts that at about 20 minutes in the MATLAB front end; under `-batch`
  at full size it has never been timed. He need not sit there: you tell him
  when the first pass is up.
- Closing the window asks what to do with MATLAB. "Close the window only"
  leaves MATLAB waiting for 10 minutes, then it stops with its checkpoint on
  disk. Starting the same command again offers to resume from the last finished
  step (after the load again). A pass that is open when the window closes has
  to be redone.
- He reviews as he would for real, with the edits the cells call for. Four
  things this pass exists to show; each once, where it comes up:
  1. at least one split and one trim, and a look at their result in the next
     pass; one merge group if a pair calls for it;
  2. "Yes" to the intermediate update, and at least one video pass;
  3. a probe that changes nothing: on a trimmed cell, draw a split around
     everything the trim keeps. The window must refuse and name the trim. Esc;
     if the trim was only made for the probe, `T` cancels it;
  4. a second probe: type a digit while the window waits for MATLAB, and press
     a number key when "Final Check" is up. Neither may answer it; it is
     answered with the mouse.
- If anything looks wrong or strange -- in particular a trace baseline, his
  open lead from 2026-12-13 (red-team finding 10) -- he tells you the candidate
  number and the panel right then. Write it down with the time, in his words.

## Step 4 -- while he reviews: watch and measure, touch nothing

- A sampler as a background task (psutil is in the env), one line every 10 s
  to a CSV in the scratch folder: time; working set and private bytes summed
  over the engine's process tree (the pid in
  `<scratch session>\.review_ui\engine.json` plus its descendants -- never by
  process name, PID 5444 is MATLAB too); the same for the window's own Python
  process; free physical memory of the machine; size of the engine log. It
  reads only and signals no process.
- The engine log is `<scratch session>\.review_ui\engine_<time>.log`; it has no
  time stamps, the sampler's log-size column gives you the timeline. The
  window's log, `window_<time>.log` next to it, is time-stamped.
- Note which background path ran: the log says either
  `ring gather: N pixels on M threads` or `ring gather: N pixels, SERIAL`, then
  the seconds. The thread-pool path has never run under `-batch`.
- A long silence is expected during the movie load, the ring gather, every
  update and the save. Before calling anything stuck, look at the engine tree's
  CPU and at the log size. Do not stop or restart on a hunch.
- If MATLAB dies or the window shows an error card: collect the log tails,
  tell Julian what they say, and let him choose between resuming (the same
  command again) and stopping for the day. Do not fix code in this job.
  `review_gui.py stop <full scratch path>` asks the engine to stop at its next
  request; use it only when Julian says so.

## Step 5 -- after "Review saved"

1. The engine: launcher exit code 0, and no process of its tree left (by pid).
2. Outputs in the scratch session: `labels.mat` with `labels` and
   `motion_delete` of length 104; `review_meta.txt` with `ui: python` and
   `n_review: 104`; `neuron.mat`, `A.txt`, `C.txt`, `C_raw.txt`, `S.txt`,
   `C_df.txt`, `ROIs.jpg`, `Coor.mat`, `spatial_footprints.mat`, the per-neuron
   image folder; rows of `C.txt` = `n_final`; no `review_checkpoint.mat` left.
3. Label accounting, as input for a decision that is Julian's (red-team finding
   6): keep / delete / motion counts; `n_final - n_keep` (saved neurons whose
   candidate is not labelled keep; on 41 finished vCA1 sessions the red team
   measured 2 of 1,449); and, for every split, trim and merge group made (they
   are in the reply files), which label each candidate concerned ended with.
   Report; do not judge.
4. The record for the next handoff: every pass, merge and question request has
   its reply file; the window log ends with the block "what was answered".
   Write a manifest (name, size, SHA-256) of every file in the scratch session
   folder, `.review_ui` included.
5. Numbers, each marked measured: minutes from launch to the first pass; the
   ring-gather path and its seconds; duration of each update and of the save;
   peak working set and peak private bytes of the engine tree, and when; peak
   of the window process; lowest free physical memory; `WINDOW ERROR` lines in
   the window log (count and text); MATLAB warnings or errors in the engine log.
6. The real session folder: the listing from step 1 again; it must be
   identical, with no new file.
7. Last, if Julian has two more minutes: he runs the same command once more.
   MATLAB asks "Existing review found" within about a minute. Number keys must
   not answer it; he clicks "Cancel". MATLAB then ends with an error by design
   and the window says it has stopped. Re-hash the outputs against the
   manifest: unchanged (new log files in `.review_ui` are expected). (If
   "Overwrite" is clicked by mistake, nothing is overwritten before a save:
   close the window with "Stop MATLAB and close".)
   This card has never been produced by a real engine.

## Out of scope

Listed so that you leave them alone: any edit to the window, the engine class,
the script, the diff or the tests; applying the diff to the live script; the
comparison against the MATLAB viewers or any second full-size run; copying any
result into `D:\Julian_CNMFe`; ingest, training, a commit. Open red-team
findings 4 to 12 stay open; if the pass runs into one, record it.

## Constraints particular to this job

- **One engine, started by Julian, on the scratch copy.** You start no review
  yourself, visible or hidden, and no second heavy MATLAB. Your only MATLAB
  call is the short path check of step 2.
- **Read-only on `D:\Julian_CNMFe` and on the server.** You write only inside
  `C:\acorn_scratch\realpass_pnb106\`, your session scratchpad, and the report
  folder below. Nothing is deleted anywhere; the scratch folder stays as it is
  when you finish.
- **Never touch `091526-pnb99-442um`** (Julian's MATLAB review of it is open in
  PID 5444).
- **Do not end a process you did not start**, and none by name.
- Sleep is off on mains power on this machine (checked 2026-12-14), so the
  engine's 10-minute rule cannot be tripped by the machine dozing.
- No visible window from you. The tests run hidden.

## What to hand back

A folder `agent/eval/review_ui_realpass_2026-12/` holding `realpass_report.md`
and `logs/` (pre-flight outputs, the engine log, the window log, the sampler
CSV, the manifest, both listings of the real session folder, and the small
files of `.review_ui`: requests, replies, journals). The state files stay in
scratch; give their total size. The report, in this order:

1. One or two sentences: did the review reach "Review saved", and is the result
   on disk complete.
2. The numbers of step 5.5, as a table.
3. Every fault, with the lines from the logs that show it, and what Julian did.
4. What Julian said during and after the pass, in his words, with the candidate
   number and the panel where he gave them. Ask him at the end: what looked
   wrong; which waits were too long; did split, trim and merge give what he
   drew; what he missed from the MATLAB viewer.
5. The label accounting of step 5.3.
6. What was not done or could not be run.
7. Anything you noticed outside the scope, one line each, not acted on.

Then add an entry to the status log in the memory file
`project_review_ui_2026-12-09.md` and bring its line in `MEMORY.md` up to date.
The brief for the full-size comparison is not yours to write.
