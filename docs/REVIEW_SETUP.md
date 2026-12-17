# Remote Review Setup

This guide is for **reviewers** doing the final manual curation of CNMFe sessions
on their own machine. The heavy compute (headless CNMFe + agent auto-scoring)
runs on the central machine; you only do the interactive MATLAB review and send
the curated folder back. The classifier retrains **centrally** — you never train.

There are two ways to run the review, and you can choose per session:

- **In MATLAB** (sections 2 and 3). Pure MATLAB: you do not need Python, conda,
  or the model.
- **In the Python review window** (section 3c, new in December 2026). The same
  review on a different screen; MATLAB still does all the computing. It needs a
  one-time Python setup on top of section 2.

---

## 1. Prerequisites

- **MATLAB R2023b** with toolboxes: Image Processing, Signal Processing,
  Statistics, Optimization, Curve Fitting.
- **Git** (to clone/update this repo).
- Access to the lab server exchange folder. Use the **drive-independent UNC
  path** `\\kheirbek-nas.cin.ucsf.edu\kheirbek1\Julian\cnmfe_review` (the
  `kheirbek1` share). It may be mapped to a different drive letter (e.g. `X:`) on
  your machine — the UNC path works regardless of the letter.
- ~64 GB RAM recommended; a fast **local** disk with room for ~3 GB per session.

> CVX is vendored in this repo with the free SeDuMi / SDPT3 solvers. The
> commercial Gurobi / MOSEK solvers are intentionally **not** included and are
> not needed.

---

## 2. One-time setup

1. **Clone the repo** (then `git pull` later to get updates):
   ```
   git clone <REPO_URL> CNMF_E_LEGACY_BIANE_CLAUDE
   ```
2. **Put it on your MATLAB path.** In MATLAB:
   ```matlab
   cd <path-to>\CNMF_E_LEGACY_BIANE_CLAUDE
   addpath(genpath(pwd));   % repo root + all libraries
   savepath;                % persist across MATLAB restarts (optional)
   cvx_setup                % one-time CVX registration (SeDuMi/SDPT3)
   ```
   `addpath(genpath(...))` is what lets the per-session launcher find
   `CNMFe_final_save` automatically. (`cnmfe_setup.m` alone does **not** add the
   repo root, so the launcher would not resolve.)

---

## 3. Per-session workflow

1. **Pull the bundle** from *your own* folder in the server outbox to a **local**
   working folder (do not run the review directly off the network share — the
   ~2.4 GB video needs local disk):
   ```
   \\kheirbek-nas.cin.ucsf.edu\kheirbek1\Julian\cnmfe_review\outbox\<your name>\{area}\{task}\{session}\
        ->  D:\review_work\{area}\{task}\{session}\
   ```
   Only the sessions under **your name** are assigned to you. Each session is
   placed in exactly one reviewer's folder, so two machines never pick up the
   same one - don't pull from another reviewer's folder. (If your folder is
   empty, nothing is assigned to you yet; ask the central operator to stage some.)
   The bundle contains: `{session}.mat` (raw video), `review_neuron.mat`,
   `Cn.mat`, `pnr.mat`, `Ybg_weights.mat`, `run_final_review.m`, and
   `review_report.pdf` / `review_summary.txt` (the agent's guidance), and for
   retro-labelled animals `red_guide.png`.

   > **The session's `.tif`** (to measure from separately) is not in the bundle.
   > There is one copy for everyone on the server, under
   > `\\kheirbek-nas.cin.ucsf.edu\kheirbek1\Jeremy\for CNMFe\`, in its task folder
   > (e.g. `6odorDualDiffRew\` or `bla pnb 3odor\cohort5\`), named `{session}.tif`.
   > Copy it to your local folder; never edit, move or rename it on the server,
   > and do not push it back with your return.

   > **Red guide (retro-labelled animals only).** Some bundles contain
   > `red_guide.png`: the tdTomato (red) image of the same field, with your review
   > candidates outlined (white in the middle panel, yellow on the GCaMP image on
   > the right). Open it next to MATLAB to check edge cases and to make sure you do
   > not delete a red cell by accident. It is a guide, not a label: keep or delete
   > on the usual criteria. The outlines are unnumbered because the on-screen
   > neuron numbers are re-sorted. The cyan outlines are an automatic detection
   > and can be wrong. Gray areas had no red image, so a candidate there tells you
   > nothing about red. If you pulled the session before the guide arrived, copy
   > `red_guide.png` from your outbox folder into your local copy.

2. **Run the review.** In MATLAB, open the session's `run_final_review.m` and
   run it (it self-locates to its own folder and launches `CNMFe_final_save`).
   Work through the steps: `viewNeurons` (delete bad cells) → optional update →
   `viewNeuronsVideo` (catch motion artifacts) → merges → save.
   (To do this step in the Python review window instead, see section 3c.)

   > **Motion deletes:** at the per-neuron prompt you can now press **`m`**
   > instead of `d`. It deletes the neuron exactly like `d`, but also logs it as
   > a *motion artifact* (most useful in the `viewNeuronsVideo` pass, where you
   > see spikes that track brain motion). This trains the agent to pre-catch
   > motion — use `m` whenever the reason you're deleting is motion, and plain
   > `d` for everything else. No extra steps; it's saved automatically.

   > **Watching a transient (video pass):** each neuron opens on the frame of
   > its biggest transient. Press **`n`** to step to the next-biggest transient;
   > the movie lands about 2 s *before* it starts so you can scrub forward
   > through the rise with the slider. Press **`p`** to play from there through
   > the peak and its decay (twice). A real cell brightens in place; a motion
   > artefact is the whole neighbourhood shifting at that moment. `n` cycles
   > back round to the biggest transient. (`t` is still trim.)

3. **Push the finished folder back** to **your own** inbox folder (whole folder
   is fine) - same name as your outbox folder:
   ```
   D:\review_work\{area}\{task}\{session}\
        ->  \\kheirbek-nas.cin.ucsf.edu\kheirbek1\Julian\cnmfe_review\inbox\<your name>\{area}\{task}\{session}\
   ```
   The key new file is `labels.mat` (your keep/delete decisions); the curated
   `neuron.mat`, traces, and `ROIs.jpg` come along for the archive.

   > **Keep the full `{area}\{task}\{session}` path** under your inbox name — the
   > same folder layout you pulled from your outbox. Don't drop the `{area}` level
   > (e.g. push to `inbox\<you>\{area}\{task}\...`, not `inbox\<you>\{task}\...`).
   > The simplest safe habit: copy the whole `{area}` folder as-is. (Ingest now
   > also matches returns by session name, so a slip is caught rather than
   > misfiled, but keeping the layout avoids the warning.)

**Knowing what's done (no extra bookkeeping).** Your two server folders are a
matched pair, both named after you:

- `outbox\<your name>\`  =  your **to-do** list (sessions assigned to you)
- `inbox\<your name>\`   =  your **done** list (sessions you've returned)

Returning a session in step 3 is the only "mark done" there is: anything still
only in your **outbox** is outstanding; once it's in your **inbox** it's
finished. There's no checklist to keep. (If you ever want to confirm a single
folder, a reviewed session contains `labels.mat` and `ROIs.jpg`; an un-reviewed
one only has `review_neuron.mat` and `ROIs_candidates.jpg`.)

That's it. The central operator runs `python agent/ingest_returns.py`, which
copies your curated folder into the canonical data tree and triggers an
automatic retrain.

---

## 3b. If a bundle contains `REREVIEW_SESSION.txt`

That folder is a **second, independent review** of a session. Treat it exactly
like any other bundle, with two rules:

- Pull it into a **new** local folder. Never run it on top of an earlier copy of
  the same session: `run_final_review.m` overwrites a finished review's outputs
  with no backup, and it now asks before doing so.
- Do not look up or reuse earlier decisions for that session (yours or anyone's).
  The point is a fresh pair of eyes.

Return it as usual to `inbox\<your name>\{area}\{task}\{session}\` with the
marker file still inside. The central side keeps both reviews.

Every review now also writes a small `review_meta.txt` (who ran it, on which
machine, how long, how many video passes); it travels back with the folder.

---

## 3c. Optional: the Python review window

The review window is a second screen for the same review. A Python window shows
the cells, the traces and the movie and takes your keys. MATLAB runs in the
background, without a window of its own, and computes everything with the same
review script, so the session folder ends up with the same files as after a
MATLAB review. You choose per session: section 3, step 2 (MATLAB) or this
section (the window).

> **Status, December 2026.** The window is new. It has been used for two full
> reviews, on the central machine; no reviewer machine has run it yet. **Ask
> the central operator before you review an assigned session in it.**

### One-time setup

Do section 2 first (repo on the MATLAB path, `cvx_setup`); the window needs it
as well.

1. **Install conda** if the machine has none (Miniconda is enough), and update
   the repo (`git pull`).
2. **Create the Python environment.** Open *Anaconda Prompt* and run:
   ```
   cd /d <path-to>\CNMF_E_LEGACY_BIANE_CLAUDE
   conda env create -f environment.yml
   conda activate ACORN
   ```
3. **Build the engine copy.** The window needs a copy of the review script that
   can talk to it. The copy lives outside the repo; the repo's own
   `CNMFe_final_save.m` is not changed, and the MATLAB review keeps using it.
   In the same prompt, still in the repo folder, with a new and empty folder
   for `ENGINE` (put today's date in its name):
   ```
   set ENGINE=D:\acorn_engine_2026-12-15
   robocopy ca_source_extraction "%ENGINE%\ca_source_extraction" /E
   robocopy cnmfe_scripts "%ENGINE%\cnmfe_scripts" /E
   robocopy cvx "%ENGINE%\cvx" /E
   robocopy deconvolveCa "%ENGINE%\deconvolveCa" /E
   mkdir "%ENGINE%\review_engine"
   copy review_engine\AcornReviewUI.m "%ENGINE%\review_engine\"
   python review_engine\dev_tools\make_edited_script.py . "%ENGINE%" "%ENGINE%\script_edit.diff"
   ```
   Each `robocopy` ends with a summary whose `FAILED` column must be 0. The
   last command must print one line that starts with `edited script:`. If it
   stops with an `AssertionError` instead, the review script has changed in a
   way the tool does not know: do not use the window, and tell the central
   operator. The copy takes about 175 MB.
4. **After every `git pull`, build a new engine copy** in a new folder and use
   that one. An old copy keeps running the old code.

If your MATLAB is not at `C:\Program Files\MATLAB\R2023b\bin\matlab.exe`, copy
`agent\.env.example` to `agent\.env` and set `CNMFE_MATLAB_EXE` in it.

### Per session

1. **Pull the bundle** to a local folder exactly as in section 3, step 1. Keep
   the `{area}\{task}\{session}` layout: the window reads the area from it.
2. **Start the window.** In *Anaconda Prompt*:
   ```
   conda activate ACORN
   python <path-to>\CNMF_E_LEGACY_BIANE_CLAUDE\agent\review_gui.py review "D:\review_work\{area}\{task}\{session}" --engine-root "D:\acorn_engine_2026-12-15"
   ```
   Always give the full path of the session folder. The window opens and says
   it is waiting for MATLAB while MATLAB loads the session; on the central
   machine the first pass was ready after about 2.5 minutes.
3. **Review.** The steps and the questions are the script's own, in the same
   order as in MATLAB; each question appears in the window as a card with
   buttons. The keys are listed in the window. `k`, `d` and `m` keep, delete
   and motion-delete as in MATLAB; `n` steps through the transients, `p` plays,
   `s` and `t` split and trim, `e` ends a pass. `i` steps the field image
   through Cn, mean, max and standard deviation. On the merge screen the
   outline under the mouse lights up with its number, and `t` switches the
   picked traces between overlaid and stacked.
4. **Read the notice when a pass or the merge step opens.** After an update, a
   kept cell can end up on the signal of a neighbour you deleted. The MATLAB
   review does the same and shows nothing. The window lists every cell whose
   footprint an update changed strongly, and every cell that now looks more
   like a cell you deleted than like itself, and names that deleted cell. Look
   at those cells again before you go on.
5. **Look before you save.** "Save now" writes the neuron set as it is when the
   "Final Check" question comes up, and that set comes out of an update. The
   window loads it behind the question, and the note on the card names the
   cells the last update changed. "Look at them first" puts the question aside
   so that you can go through that set; `e` brings the question back. You can
   mark cells there with `k`, `d` and `m`: the question then offers "Delete
   neurons" only, and that deletes exactly the marked cells, with one more
   update and no second pass over the set. For a split, a trim or a merge,
   choose "Delete neurons" or "Merge neurons" with nothing marked, as before.
6. **Return the finished folder** as in section 3, step 3. It also holds a
   `.review_ui\` folder (the window's logs and the record of your answers;
   27 to 139 MB in the reviews so far); leave it in.

### Rules

- **One front end per session.** Finish a session where you started it. The
  window refuses a session that holds a checkpoint made by a MATLAB review; do
  not override that. Never run MATLAB and the window on the same session folder
  at the same time.
- **Stopping and going on.** If you close the window before the save, MATLAB
  stops by itself after 10 minutes. To stop it at once, run the same command
  with `stop` in place of `review` (and without `--engine-root`). To go on,
  run the `review` command again: if the script had reached a checkpoint, the
  window asks whether to resume from it.
- **Only `review` works on a bundle.** The launcher's `view` and `--fake` modes
  read trace files that only the central machine has.
- **Kept-cell ranges** next to the numbers in the statistics panel exist for
  vCA1 only. For other areas the numbers are shown without ranges.
- **Memory** on a reviewer machine has not been measured. On the central
  machine the window needed less memory than the MATLAB review of the same
  session.

## 4. Troubleshooting

- **Error about a missing `review_neuron.mat`, or `session_dir` pointing at `D:\...`** - your `run_final_review.m` is an old hardcoded launcher. Quick fix: in MATLAB, `cd` to the local session folder and run `session_dir = pwd; CNMFe_final_save`. Freshly staged bundles already self-locate, so re-pulling the session also fixes it.
- **"CNMFe_final_save.m not found ... Add the CNMFe repo to your MATLAB path"** —
  you skipped step 2. Run `addpath(genpath(<repo>))`.
- **CVX / solver errors during an update pass** — run `cvx_setup` once (step 2).
- **Slow startup / "recomputing background"** — make sure `Ybg_weights.mat` was
  included in the bundle and is in the session folder.

Review window (section 3c) only:

- **"Not started: ... has no review-window hooks yet"** - `--engine-root` is
  missing or points at the repo. Give it the engine copy folder.
- **"Not started: an engine is already running for this session"** - the MATLAB
  of an earlier window is still up. Wait 10 minutes, or run the `stop` command.
- **"This session has a review_checkpoint.mat that the review window did not
  make"** - a MATLAB review of this folder was started. Finish it in MATLAB.
- **"neither {session}.tif nor {session}.mat is in the folder"** - the movie is
  missing from your local copy. Pull the bundle again.
- **`conda` or `python` is not recognized** - you are in a plain command prompt.
  Use *Anaconda Prompt* and run `conda activate ACORN` first.

---

## Central operator notes (not for reviewers)

- Stage a bundle to a reviewer:  `python agent/push_review_bundle.py {area}\{task}\{session} --assignee <name>`
- Stage a whole batch, split across reviewers:  `python agent/push_review_bundle.py --all --assignee Alisia,Julian`
- `--assignee` is required: it routes the bundle into `outbox\<name>\` so each session lands in exactly one reviewer's folder.
- Red guide (pnb* animals): the push builds or refreshes it (`retro_align guide-for-push`, run from the retro project; about 2.5 s when the guide is current; the one first build timed took 48 s). X: must be mapped in the window running the push, because the single images come from there. The push prints the hook's result (`red guide ok`, `NOT MADE: <reason>`, or with `--dry-run` `would be built at push`) and then `red guide: included` or `STALE, NOT included`. A failed guide never blocks the push: the session goes without one. `CNMFE_RETRO_GUIDE_BUILD=0` skips building and only adds a guide that already exists and matches. Re-review bundles only add an existing guide. Ingest never copies a returned guide back.
- Bring results home + retrain:  `python agent/ingest_returns.py` (auto-discovers every `inbox\<name>\` folder; the reviewer-name prefix is dropped into the canonical tree)
- Set the server path once via `CNMFE_EXCHANGE_ROOT` (see `agent/.env.example`).
- Review on the central machine, either way: in MATLAB, run the session's `run_final_review.m` as a reviewer does; in the review window, `<PYTHON_EXE> agent/review_gui.py review <full path of the session folder> --engine-root <engine copy> --area <area>`. State, commands, checks and open steps of the window: [REVIEW_WINDOW.md](REVIEW_WINDOW.md). A bare session name opens the REAL session under the data root. Julian's reviews on the central machine run on a scratch copy, given as a full path, and are then ingested by that path (decided 2026-12-16; the three commands are in REVIEW_WINDOW.md).
- A return that was reviewed in the window has the line `ui: python` in `review_meta.txt` and holds a `.review_ui\` folder (ingest skips dot folders). Since 2026-12-16 such a return is ingested like any other: its `labels.mat` is made by the same rule as a MATLAB review's (REVIEW_WINDOW.md, open step 5).
- Reviewer machines get their Python from `environment.yml` (environment `ACORN`); section 3c is the reviewer's side of the window.
- **Server safety:** these scripts never delete anything from the server. `push`
  only copies to the outbox; `ingest` only reads the inbox and writes to the
  local `D:` tree. Any cleanup of the server is manual — it is never automated.
