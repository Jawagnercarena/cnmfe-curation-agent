# Second real pass of the review window: set-up (2026-12-15)

Open step 3 of `docs/REVIEW_WINDOW.md`. Julian reviews a full-size session in the
window, on a scratch copy, with the engine as it is after the final look
(commit `774aaa5`). The session is one he had half reviewed in MATLAB, so the two
can be compared where the MATLAB review stopped.

## The session

`vCA1/Block_Valence/AVG5x-TSeries-091526-pnb102-486um-3z-000`: 228 candidates, 51
auto-rejected, 177 shown; 512 x 512, 15,486 frames.

Julian's MATLAB review of it (real folder, read on 2026-12-15, not touched):
`review_checkpoint.mat` of 2026-12-13 12:00 at stage 4 (after the video
inspection): 117 neurons, 3 motion tags. `merge_log_130829.mat` of 2026-12-11
13:08: a pre-video merge, 7 of 141 merged away. No `labels.mat`, `.review_ui` or
`review_assigned.txt`. Still to do there: the "Manual Merge" question, the final
update, "Final Check", the save.

## Scratch: `C:\acorn_scratch\realpass2_pnb102\`

| Folder | What |
|---|---|
| `session\AVG5x-TSeries-091526-pnb102-486um-3z-000\` | copy of the real folder WITHOUT the checkpoint and the merge log: the window review starts from the beginning |
| `matlab_halfway\` | `review_checkpoint.mat` and `merge_log_130829.mat` as they were on 2026-12-15: the frozen record of the MATLAB review in progress |
| `compare\matlab_halfway_export.mat` | that record as plain arrays (`tools/export_halfway.m`) |
| `engine_root\` | engine copy built from `774aaa5` (`tools/build_engine_root.py`) |
| `setup\` | listings of the real folder before and after the copy, copy manifest with SHA-256, the build and pre-flight outputs, the viewer self-check |

Why start over and not resume: resuming in the window a review that MATLAB
started gives wrong neuron numbers (red-team finding 4, not fixed).

## Pre-flight, 2026-12-15 17:18

- Copy (`tools/copy_session.py`, first run on a throwaway folder): 252 files, each
  read back with size and SHA-256 equal to the source; the real folder's listing
  (253 entries, sizes and modification times) is the same before the copy, after
  it, and again at the end of the pre-flight.
- Engine copy: 1,622 library files byte-identical to the repo; edited script
  `B1D4A1C7CAB91C34`, class `AF24613C58FD31F0`, diff `BD0D9CECB715A611` = the
  committed one; live script `DB2039FD8BC2816E`.
- MATLAB R2023b Update 10 (`tools/check_engine_paths.m`): AcornReviewUI,
  updateTemporal_endoscope, updateSpatial_endoscope, viewNeurons,
  viewNeuronsVideo, rebuild_movie_mat, extract_DF_F, cnmfe_quick_merge,
  cnmfe_merge_neighbors, cnmfe_update_BG and Sources2D: 11 of 11 resolve first
  inside the engine copy (the second copies are the legacy checkout).
- Checkpoint export: stage 4, 117 neurons, 3 motion tags, review set 177; its
  fingerprint checksum equals that of `review_neuron.mat`.
- Viewer self-check on the copy, no MATLAB: 177 shown, orientation check OK
  (median r 0.93 on the footprint, -0.46 on its transpose), 32 of 32 key checks.
- Seven test files: see `setup/` (all pass, counts in the hand-over message).
- Machine: 214 GB of 255 GB free; no MATLAB but the three VS Code processes;
  both watchers alive and idle ("No new .tif files").

## The command (PowerShell)

    & "C:\ProgramData\anaconda3\envs\valence\python.exe" C:\code\CNMF_E_LEGACY_BIANE_CLAUDE\agent\review_gui.py review "C:\acorn_scratch\realpass2_pnb102\session\AVG5x-TSeries-091526-pnb102-486um-3z-000" --engine-root "C:\acorn_scratch\realpass2_pnb102\engine_root" --area vCA1

Always the full path: a bare session name opens the REAL session. Do not run the
`run_final_review.m` in the copy (that is the MATLAB front end).

## The comparison (after the pass)

At stage 4, for each of the 177 candidates: deleted in the first pass, motion
tag, merged in the pre-video merge, still there. MATLAB side: the export above,
matched to the candidates by footprint (the script's own rule, which mislabelled
cells in the first real pass; how much the matching alone moves is reported).
Window side: its per-id record in `.review_ui\` (exact). The same reviewer twice,
who had seen the session: differences mix the front end and the reviewer.

Nothing of this pass is ingested (open step 5, the label rule).
