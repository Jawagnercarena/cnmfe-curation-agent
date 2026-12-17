# The second real pass, replayed with one more motion delete (2026-12-16)

## Why

The second real pass saved 52 neurons. One of them, #135, was by footprint and
trace the #205 Julian had motion-deleted earlier in the same review
(`../report.md`: footprint 0.98 to #205 against 0.76 to itself). He wanted to
ingest the review and asked: "Can we just call #135 a motion delete by editing
the decisions?" The decisions were applied by MATLAB as they were made, and the
finished review leaves no checkpoint, so the only way to edit one is to let
MATLAB apply them again. Julian: "yes, do the replay".

## What was run

| | |
|---|---|
| Tool | `../tools/replay_plus_one.py` (from `replay_w1.py` of the first pass's comparison): the recorded replies byte for byte up to the record's last question; there "Delete neurons" in place of "Save now"; the pass MATLAB opens is answered with the one id, deleted as motion (the reply a mark in the final look sends); "Video Check" Skip; at the new "Final Check" the window's notice rule decides: no cell named -> "Save now", a cell named -> the engine is stopped with its checkpoint, nothing saved |
| Fresh copy | `../tools/copy_inputs_again.py`: `C:\acorn_scratch\replay_pnb102_135\session\AVG5x-TSeries-091526-pnb102-486um-3z-000\`, 250 files from the real folder, each read back and each with the SHA-256 the FIRST copy's manifest gives for it (`setup/`). The real folder's listing is the same before and after |
| Engine copy | the one of the pass, `C:\acorn_scratch\realpass2_pnb102\engine_root` (edited script `B1D4A1C7CAB91C34`, class `AF24613C58FD31F0`) |
| Record replayed | `C:\acorn_scratch\realpass2_pnb102\session\...\.review_ui`, requests 1..22 |
| Run | 2026-12-16 18:20:59 to 18:29:30, 8.5 min, MATLAB R2023b, no pool option. Highest private bytes of the process tree 108.1 GB; free physical memory never below 131.5 GB. No MATLAB left over |

## Result (`result/`)

- **The replay is the review.** Requests 1 to 21 equal the record; all 13
  neuron sets MATLAB handed over equal the recorded ones value for value (ids,
  A, C, C_raw, S, sim), the 52 of request 21 included; 20 of 20 recorded
  replies went back byte-identical (`run_summary_pnb102_135.txt`).
- **The added decision.** Request 21 "Delete neurons"; request 22, the
  footprint pass over the same 52: #135 (engine id 127) deleted as motion, 51
  kept; request 23 "Video Check" Skip; request 24 "Final Check": 51 neurons,
  lowest similarity to the footprint before the update 0.990, the notice names
  no cell, "Save now"; request 25 done: 51 final, 51 keep labels, 68 motion
  tags (the recorded review: 52, 52, 67). Engine log: no warning or error line.
- **What the one update did to the other 51** (`compare_plus_one.txt`, the
  replay's saved set against the set the recorded review saved): only id 127
  is gone, no new id, order unchanged. Footprint cosine: lowest 0.9899 (#57),
  5th percentile 0.9949, median 1.0000. Raw-trace r: lowest 0.9989. Denoised
  trace r: lowest 0.9933. One of 51 below 0.99 on the footprint, none on the
  raw trace.
- **Nothing took the deleted signal over.** The saved neuron closest to the
  deleted footprint is #46 at 0.06 (0.06 before as well); none reaches 0.60.
  `saved_vs_deleted.txt` (every saved neuron against all 111 cells deleted in
  the review): 0 cases. The first run of that check, on the recorded review,
  had found the one case this replay removes.
- **`labels.mat`**: 51 keep / 126 delete / 68 motion tags. One candidate
  differs from the recorded review's file: #205, keep 1 -> 0 and motion
  0 -> 1. Candidate #135 itself was labelled delete before and still is, with
  no motion tag: the script's rule matches the deleted footprint to the
  candidate it resembles most, and that is #205.
- **The last final look is the saved set** (`look_vs_saved.log`, MATLAB).
- **`review_meta.txt`** carries the replay's times (started 18:21, 7.9 min),
  not the 80.8 min of the review itself. Not edited.
- **Ingest dry run from this copy** (`ingest_dry_run.txt`; read-only, the
  exchange root pointed at an empty scratch folder): 66 files, 271.2 MB, 13
  unchanged, 59 files to `.pre_ingest/`, labels 51 / 126 / 68, no reviewer
  recorded (an explicit path).

## The tool, checked first on the small crop (`mini/`)

Real MATLAB, the non-square mini session, engine copy of the committed code,
the recorded review `m2_look_marks` of the marking check (27 saved):

- `p1`: #23 added as a motion delete. Recorded part equal value for value (5
  sets, 9 replies). After the update the notice named #11 (similarity 0.28;
  mini footprints jump at every update), so nothing was saved, the checkpoint
  stayed and no MATLAB was left: the stop branch.
- `p2`: the same with `--test-save-anyway` (refused without `--pool`), against
  `r1`: the real window on autopilot marking the same cell in its second final
  look (`spec_plus_one_ref.json`). Outputs identical: A, C, C_raw, S, C_df
  differ by 0, labels and motion tags equal, the six text outputs
  byte-identical, 26 neurons; the last look is the saved set
  (`compare_r1_vs_p2.log`). The window named the same #11 at that look.
- `copy_inputs_again.py` was first run on a throwaway folder (a file changed
  since the manifest, a missing one, a dot folder, both refusals).

## Not checked

- Nobody has seen the 51 on screen after the update; the statement that the
  set is unchanged rests on the numbers above.
- The stop branch at full size, and opening a stopped replay in the window
  (it did not come up: the notice named no cell).

## State

When this was written nothing was ingested; in the real session folder only
the two files of his half-done MATLAB review had been moved, at his word,
into `.stale_matlab_review_2026-12-16\`.

Later that day (18:36) Julian ingested the replay copy himself. Checked
afterwards, read-only: `labels.mat`, `neuron.mat`, `A.txt`, `C.txt`,
`C_raw.txt`, `S.txt`, `C_df.txt`, `Coor.mat`, `spatial_footprints.mat` and
`review_meta.txt` in the real folder have the SHA-256 of the replay copy's;
`.pre_ingest\` holds 60 files; no `labels_provenance.txt`; the vCA1 watcher
retrained at 18:37:55 on 227 sessions (`agent/logs/watcher_vCA1.log`).
