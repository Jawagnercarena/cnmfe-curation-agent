# Global curation model: CNN blend + pooling, validated on the 2026-11 pool

PRE-REGISTRATION. Written 2026-11-29 before any contender was scored. Its
sha256 is recorded in `results/freeze/manifest.json` by `s0_freeze.py`; a
later edit of the rules shows up as a hash mismatch and must be listed under
"Amendments" at the end, with the date and what was already known.

Plan: `~/.claude/plans/from-the-last-time-hidden-pretzel-of-7c4bab2e-e306-413c-bf91-415bbe27cc52.md`
(approved by the user 2026-11-29). Nothing here edits production code, the
September scripts or `rt_lib.py`, and nothing is deployed.

## Question

Three goals, all set by the user (2026-11-29):

- G1  safe auto-reject on animals and preps the model has never seen;
- G2  less review on animals it knows (BLA, vCA1);
- G3  one model for all areas instead of one per area, not worse anywhere.

DG_AL is scored everywhere and gates nothing (user: too few sessions for a
fair comparison). The new-animal bar is 1% missed real cells (user).

## Prior evidence (known before this file was written)

- September bake-off, `../algo_bakeoff_2026-09/RESULTS.md`: the 50/50 blend
  of the CNN `fixed12+nbtrace` with XGBoost passed its gate on the 09-06
  pool; on the 09-19 vCA1 refresh the AUC gain held and the auto-reject gain
  shrank. Pooled CNN: 3 seeds, helped BLA, not vCA1. Tabular pooling: null
  for BLA and vCA1, positive for DG_AL.
- That evaluator (`rt_lib` pool) differs from the deployed fit: no duplicate
  masking, untestable sessions dropped, threshold grid from 0.03.
- Planning-time simulation by the design agent on the saved 09-19 vCA1
  scores (not reproduced when this was written; `s0_censor_sim.py` re-runs
  it): censoring rows by a tabular score inflates the blend's reviewed-AUC
  gain, +0.0102 at 0% censored to +0.0131 at 15% (session view).
- Deployed joblibs read 2026-11-29: BLA 198 sessions, T 0.04, false
  auto-reject 19/2676; vCA1 225 sessions, T 0.02, 5/2830; DG_AL joblib is
  stale (11 sessions, no stored evaluation).

## Pool

Frozen by `s0_freeze.py` from the trainer's own functions
(`train_classifier.load_prospective_session`, `_is_bootstrap_session`,
`_get_bootstrap_recovery`, `_get_bootstrap_ambiguous_mask`,
`_agent_duplicate_mask(write_cache=False)`, `_reviewed_mask`) over
`rt_lib.labeled_sessions(area)`. Sessions labelled after the freeze are not
part of this experiment. A changed `labels.mat` aborts every later step.

- testable = agent session with >= 5 kept cells; untestable agent sessions
  and all bootstrap sessions are training-only;
- duplicate deletes: weight 0 in training, in neither kept cells nor junk;
- fully reviewed session = no auto-rejected candidate (unbiased);
  censored session = at least one (false auto-reject is a lower bound there).

## Arms

September's choices are frozen: XGBoost settings of the deployed fit, CNN
config `fixed12+nbtrace` single member (12 epochs, cosine, no early stop),
blend = 0.5 probability average. No tuning of anything in this round.

| id | model | scope |
|---|---|---|
| T0 | XGBoost, deployed protocol | per area (control) |
| T1 | XGBoost, one fit on the rows of all areas, 35 columns | global |
| C0 | CNN | per area |
| C1 | CNN, one fit on the rows of all areas | global |
| B0 | 0.5 T0 + 0.5 C0 | per area |
| B1 | 0.5 T1 + 0.5 C1 | global |
| B2 | 0.5 T0 + 0.5 C1 | diagnostic |

Weights: every row keeps its own area's rule in every arm (vCA1 agent rows
5.0; BLA and DG_AL agent rows max(sqrt(bootstrap rows / agent rows in the
fit), 4.0) computed on that area's rows in the fit; bootstrap 1.0, 0.4 for a
bad-recovery session, 0 for ambiguous). The class weight comes from all rows
in the fit. DG_AL enters the 35-column model as BLA bootstrap rows do:
13 base columns, within-session ranks, zero-filled v2b, `v2_present` 0. Where
the CNN has no input for a row (auto-rejected candidates of censored
sessions), a blend uses the tabular score; the share is printed per table.

Tabular side lanes (reported, not gating): T0 and T1 without the
`nb_corr_max` column; a 13-column global model; an A/A run (T0 against T0
with another model seed) as the noise floor.

## Views

| view | test | training |
|---|---|---|
| S | testable sessions, 5-fold StratifiedGroupKFold by session | everything else of the pool |
| A | testable sessions, 5-fold by animal | everything else minus the held-out animals' bootstrap and untestable sessions |
| P | testable sessions NOT in the September pool | exactly the sessions of the September pool (BLA 09-06, vCA1 09-19, DG_AL 09-06) |
| X | all testable sessions of one area | all rows of the other areas (global arms only) |

- Seeds: `rt_lib.SEEDS` (8). The seed is the fold seed; where the split is
  fixed (P, X, or as many folds as groups) it is the model seed instead.
- A global fold k is the union of every area's own fold k, so each area is
  tested on exactly the rows of its per-area arm. An area with fewer folds
  (DG_AL by animal: 2) cycles for training and is scored on its own folds.
- DG_AL is grouped by recording plane in view S (12 of its 17 sessions are
  pairs of one recording, averaged and not).
- xgboost threads pinned at 8 (the reproduction gate alone runs unpinned).
- CNN: 8 seeds planned, 5 is the minimum for a verdict; the queue runs seed
  by seed so an early stop leaves the same seeds in every arm.

## Metrics

On testable rows, duplicates left out:

- AUC on reviewed rows (on a fully reviewed session that is every row);
- false auto-reject at T = kept cells scored below T / kept cells;
- junk caught at T = reviewed deletes scored below T / reviewed deletes
  (primary). "Junk, all rows" also counts the auto-rejected rows as junk and
  is printed for continuity with September;
- matched operating point against T0 at the deployed threshold of the area
  (`reject_threshold` of its joblib at the freeze; DG_AL runs at threshold 0
  in production, so its reference is 0.05 as in the August pooled test):
  junk caught at T0's false auto-reject, false auto-reject at T0's junk;
- standing rule: largest T on the grid 0.005 ... 0.12 with mean false
  auto-reject <= 0.85% and worst seed <= 1.0%;
- paired differences over seeds (mean, min, count positive) and a 90%
  session-cluster bootstrap interval (seeds averaged inside each resample);
  exact binomial bounds for false auto-reject.

Every table is printed for: all testable sessions, fully reviewed only,
censored only; per animal; retro-tdTomato vs older prep; seed below 0.70;
reviewer.

## Rules

**G2, known animals.** B0 against T0, view S. PASS = reviewed AUC
>= +0.005 with every seed positive AND junk caught at matched false
auto-reject >= +3 pp (the September gate). Decided on the fully reviewed
sessions for vCA1. BLA has too few of them (7), so BLA is decided on all
reviewed rows and the verdict is labelled "censored evidence".

**G1, new animals.** False auto-reject on fully reviewed sessions of unseen
animals at a threshold chosen without them:

- (i) view A, vCA1: for each animal the threshold is the standing rule
  applied to the view-A scores of all the OTHER animals; the animal's fully
  reviewed sessions are then counted at that threshold;
- (ii) view P, cohort 5 (pnb99, 102, 104, 105, 106, 109): the threshold is
  the standing rule applied to out-of-fold scores of the September pool
  alone (view A on that pool; 8 seeds tabular, 3 seeds CNN).

PASS = at most 1.0% in (i) and in (ii), and the one-sided 95% exact bound
below 1% in (i). "Consistent with 1%, not shown" = both points pass, the
bound does not. FAIL otherwise. Junk caught at the same threshold is printed
beside it; an arm that passes while catching no more junk than T0 at T0's
own threshold is recorded as "safe, no gain". BLA and DG_AL: reported only.

**G3, one model.** T1 against T0 and B1 against B0, views S and A, BLA and
vCA1, each on its G2 block. NOT WORSE = reviewed AUC difference >= -0.002
and junk at matched false auto-reject >= -1 pp, and the 90% bootstrap lower
bounds >= -0.005 and >= -3 pp. INCONCLUSIVE = points pass, a bound does not.
WORSE otherwise. The global model passes G3 only if every gated cell is NOT
WORSE. DG_AL: reported against a per-area refit on its own sessions.

## Known limits

- Misses below a session's curating threshold were never reviewed; BLA has
  267 kept cells in fully reviewed sessions, so it cannot be bounded at 1%.
- Reviewed AUC is computed on rows the curating tabular model let through,
  which can flatter an arm with independent information.
- The fully reviewed cohort-5 block is about 485 kept cells: it separates 3%
  from under 1%, not 1% from 0.5%.
- View P differs from September in more than the animals: the 0.70 / 0.60
  seed (more junk and duplicates per session), new reviewers, two
  re-registered movies.
- In censored sessions the CNN's neighbour inputs are built from the review
  set only; fully reviewed sessions are the only block that is both
  unbiased and what deployment would see.
- cuDNN is not bit-reproducible; CNN numbers reproduce to seed spread.

## Follow-up trigger (a separate step; nothing of it runs here)

Re-open the CNN design (inputs, training regime, session context, fusion
with the tabular columns, capacity) only under a new plan with its own test
data, if any of these holds after scoring:

- C0 or C1 alone does not at least match T0 on the fully reviewed blocks;
- G2 fails on vCA1's fully reviewed block, or G1 fails for every arm;
- the CNN gains no more than XGBoost from the data added since September
  (cohort-5 fully reviewed sessions scored by view-P models against view-A
  models).

`s5_eval.py` saves what such a redesign would start from: seed spread per
arm, that two-point learning curve, the CNN's worst errors on fully reviewed
sessions by animal, prep, seed level, duplicate status and cell size.

## Files

| file | does | writes |
|---|---|---|
| `gm_lib.py` | pool, folds, weights, tabular fits, metrics | nothing |
| `s0_freeze.py` | freeze + reproduction gate | `results/freeze/` |
| `s0_censor_sim.py` | re-run of the censoring simulation | `results/censor_sim.txt` |
| `s1_tabular.py` | T0, T1, lanes, A/A | `results/scores/` |
| `s2_backfill.py` | CNN inputs for sessions labelled since September | `D:\Julian_CNMFe\<AREA>\.feature_expansion\` (new files only) |
| `s4_cnn.py` | C0, C1 | `results/scores/` |
| `s5_eval.py` | blends, tables, verdicts | `RESULTS.md`, `results/tables/` |
| `test_gm_lib.py` | synthetic-data tests | a temp directory |

## Amendments

**Amendment 1, 2026-11-29 22:36 -- PR-AUC with junk as the positive class,
report-only.** Requested by the user after asking which AUC the rules use
(ROC-AUC with a kept cell as the positive class; unchanged). Added to
`s5_eval.py`: average precision with a reviewed delete as the positive class
and a low score meaning junk, on the same rows as the AUC (reviewed,
duplicates left out, rows both arms score), per arm and as a difference to T0
with the 90% session-bootstrap interval; chance level = the junk share of the
block, printed with it. It enters no rule: G1, G2, G3 and the follow-up
trigger read exactly what they read at the freeze, and no verdict line
prints it.

What was already known when this was added: every tabular result (8 seeds,
`RESULTS_TABLES.md` of 20:50) and a one-seed look at the first CNN seed
(seed 42: ROC-AUC of C0 and of the blend in views S and A, and a scratch
dry run of `s5_eval.py` on that seed). No PR-AUC had been computed for any
arm. The CNN queue was at 12 of 97 units. Nothing but this section changed
in this file.

**Amendment 2, 2026-11-30 10:13 -- junk caught at a fixed 0.85% false
auto-reject budget, post hoc.** Requested by the user after reading the
results. New script `s7_budget_posthoc.py` (writes `BUDGET_POSTHOC.md` and
`results/tables/budget_posthoc.json`); 5 checks added to `test_gm_lib.py`.
It compares each arm with T0 at the standing rule's budget instead of at
T0's false auto-reject at the deployed threshold: per seed at the largest
threshold (0.001 steps) within the budget, and as the standing rule itself
would set one threshold per arm; thresholds chosen on the block for every
arm and re-chosen in every session resample. It enters no rule and changes
no verdict: G1, G2, G3 and the follow-up trigger are as scored on 11-30
09:27, and `s5_eval.py` and its tables are unchanged.

What was already known when this was added: everything. All verdicts
(G2 vCA1 FAIL at +1.2 pp junk at the matched point), and the in-sample
"rule T" column of the tables, which already showed the blend at 49.6% junk
against 42.0% for the control on vCA1's fully reviewed block. The budget was
chosen after seeing that, so these numbers are exploratory and count as
evidence only once repeated on sessions labelled after the freeze.
