# Global curation model: results (2026-11-30)

Question (plan approved 2026-11-29; rules in `README.md`, written and hashed
before any contender was scored): on today's labelled sessions, does a CNN
blended with XGBoost, or one model for all areas, do better than the three
per-area XGBoost models ACORN runs now? Three goals were set by the user:
G1 safe auto-reject on animals the model has never seen (bar: 1% missed real
cells), G2 less review on known animals, G3 one model instead of three, not
worse anywhere. DG_AL is scored everywhere and gates nothing.

Every number below is measured and comes from `RESULTS_TABLES.md` (generated
2026-11-30 09:27 by `s5_eval.py`, 1,000 session resamples) unless a line says
otherwise. Nothing here was deployed; no production file was edited.

## Short answer

| goal | verdict by the pre-registered rule | in one line |
|---|---|---|
| G2 known animals, BLA | **PASS** (censored evidence) | blend +0.0098 AUC, +4.9 pp junk at the same miss rate |
| G2 known animals, vCA1 | **FAIL** | blend +0.0097 AUC, but only +1.2 pp junk [-4.9, +7.9] at the deployed operating point |
| G1 new animals | **FAIL for every arm** | under 1% when the pool holds 8 animals of the prep (blend 0.53% missed); 3.5% to 7.5% missed when it held 2 |
| G3 one model | **WORSE** (tabular and blend) | the global model costs BLA 0.003 to 0.005 AUC; elsewhere the test cannot show "not worse" |
| follow-up trigger (re-open the CNN design) | **FIRED** | all three pre-declared signals; see the section on what each one is worth |

- The September result replicates on the larger pool and now has intervals:
  averaging the CNN with XGBoost improves the ranking by about 0.010 ROC-AUC in
  BLA and in vCA1, in every one of 8 seeds, with intervals that exclude zero,
  and also when whole animals are held out.
- The CNN on its own is about as good as XGBoost on the 35 hand-built
  columns, not better. The gain comes from combining the two.
- No arm is safe on a new prep when few of its animals are in training. The
  threshold-0 first pass for a new prep is still needed, whatever the model.
- One model for all areas is not supported for BLA and vCA1. DG_AL, the
  data-poor area, is the exception for the tabular model (advisory).

## What ran

- **Pool**, frozen 2026-11-29 20:33: BLA 198 labelled sessions (87 testable,
  2,676 kept cells; 7 fully reviewed sessions with 267 kept), vCA1 225 (92
  testable, 2,830 kept; 49 fully reviewed with 1,464 kept; cohort 5 = 43
  testable, 15 fully reviewed with 485 kept), DG_AL 17 (11 recording planes).
  `s0_freeze.py --check` on 11-30 09:28: no label file missing or changed.
- **Arms**: T0 per-area XGBoost (control, deployed protocol), T1 one XGBoost
  for all areas, C0 per-area CNN (September config `fixed12+nbtrace`, frozen),
  C1 one CNN for all areas, B0 = 0.5 T0 + 0.5 C0 (the September blend),
  B1 = 0.5 T1 + 0.5 C1 (fully global), B2 = 0.5 T0 + 0.5 C1 (diagnostic).
- **Views**: S sessions held out, A whole animals held out, P trained on
  exactly the September pools and tested on sessions labelled since, X an
  area the model never saw.
- **Seeds**: 8 for every arm in S, A and P; 3 for the CNN where planned (the
  September-pool thresholds and view X). CNN queue: 97 of 97 units, no error,
  12.41 h on the GPU (11-29 21:02 to 11-30 09:27).
- **Terms**: "missed" / false auto-reject = kept cells scored below the
  threshold, as a share of kept cells. "Junk caught" = reviewed deletes scored
  below it. "Matched" = junk caught at the control's own miss rate at the
  area's deployed threshold (BLA 0.04, vCA1 0.02). "Fully reviewed" = a session
  where nothing was auto-rejected before review, the only unbiased block.
  Brackets are 90% session-bootstrap intervals; "n/8" counts seeds with a
  positive difference. AUC is ROC-AUC, kept cell positive, reviewed rows,
  duplicate deletes left out.
- **Checks that passed before any of this was believed**: the frozen pool
  reproduces both deployed joblibs' stored evaluation exactly; views S and A
  equal the saved 11-27 deployed scores exactly; CNN driver matched against the
  unchanged September trainer on the same rows; corpora verified against the
  frozen pool; `test_gm_lib.py` 57 checks, 0 failures (re-run 11-30, with the
  5 added for the post hoc budget script). After
  scoring, the headline blend numbers (AUC, differences, miss rate and junk at
  fixed thresholds, 4 cells) were recomputed from the per-unit score files with
  sklearn, bypassing `s5_eval.py`: identical to the tables.
- **Noise floor** (control against itself with another model seed): AUC within
  0.0007, junk at matched miss rate up to 1.2 pp. Junk differences near 1 pp
  are not resolvable.

## G2: less review on known animals (B0 against T0, sessions held out)

| block | T0 AUC | B0 AUC | AUC difference [90%] | junk at matched miss rate [90%] | verdict |
|---|---|---|---|---|---|
| BLA, all reviewed rows (87 sessions, 2,676 kept) | 0.9119 | 0.9217 | +0.0098 [+0.0068, +0.0127], 8/8 | +4.9 pp [-0.1, +7.4] (38.5% vs 33.7%) | **PASS**, censored evidence |
| vCA1, fully reviewed (49 sessions, 1,464 kept) | 0.9338 | 0.9436 | +0.0097 [+0.0066, +0.0130], 8/8 | +1.2 pp [-4.9, +7.9] (33.9% vs 32.8%) | **FAIL** (junk below +3 pp) |

Rule: AUC >= +0.005 with every seed positive AND junk at matched miss rate
>= +3 pp. vCA1 passes the first half and fails the second.

Context, not part of the rule:

- Same pattern as September: the ranking gain holds in both areas; the
  auto-reject gain is shown for BLA only.
- vCA1's deployed threshold 0.02 sits at a 0.25% miss rate on this block,
  about 4 of 1,464 kept cells. Junk matched at that point has an interval
  about 6 pp wide on each side, so this test could not have shown +3 pp there.
- With whole animals held out the blend's gain is larger: BLA +0.0147
  [+0.0107, +0.0186] and +7.3 pp junk [+2.6, +10.7]; vCA1 fully reviewed
  +0.0101 [+0.0061, +0.0141] and +6.6 pp [-1.7, +12.0].
- At each arm's own standing-rule threshold on the vCA1 fully reviewed block
  (chosen on the block itself, so optimistic for both arms; no interval
  computed): T0 at 0.04 misses 0.62% and catches 42.0% of junk; B0 at 0.10
  misses 0.73% and catches 49.6%.
- BLA's fully reviewed block is 7 sessions: +0.0172 AUC [+0.0004, +0.0329],
  +3.4 pp junk [-2.7, +6.6]. Same direction, too small to decide anything.
- Censoring simulation (`results/censor_sim.txt`): hiding the rows a tabular
  model scores lowest inflates the blend's reviewed-AUC gain, on vCA1's fully
  reviewed block from +0.0097 (nothing hidden) to +0.0121 (15% hidden), on
  BLA's from +0.0172 to +0.0226. BLA's +0.0098 is on censored sessions (13.9%
  of BLA's test rows were auto-rejected and never reviewed) and is overstated
  by an amount of that order; vCA1's +0.0097 is not affected.

## Post hoc (Amendment 2): junk caught at a 0.85% miss-rate budget

Requested by the user on 11-30 after the verdicts were known; exploratory,
it changes no verdict. Full tables: `BUDGET_POSTHOC.md` (generated 11-30
10:13 by `s7_budget_posthoc.py`, 1,000 session resamples). Instead of
matching at the control's miss rate at the deployed threshold (0.25% on
vCA1), both arms are compared at the standing rule's budget of 0.85%.
"Exact" = per seed, the largest threshold in 0.001 steps with a miss rate
within the budget. "Rule" = one threshold per arm set as production would
(coarse grid, mean miss rate <= 0.85%, worst seed <= 1.0%). Thresholds are
chosen on the block for every arm and re-chosen in every resample.

vCA1, blend B0 against the control T0:

| block | held out | junk caught T0 -> B0 (exact) | difference [90%] | rule thresholds T0 / B0 | difference at them [90%] |
|---|---|---|---|---|---|
| fully reviewed (49 sessions, 1,464 kept) | sessions | 44.3% -> 51.7% | +7.5 pp [+1.5, +10.8], 8/8 | 0.04 / 0.10 | +7.6 pp [-0.1, +11.7] |
| all tested (92 sessions, 2,830 kept) | sessions | 38.5% -> 45.3% | +6.9 pp [+2.3, +10.7], 8/8 | 0.04 / 0.09 | +10.1 pp [+2.6, +12.6] |
| censored only (43 sessions, 1,366 kept) | sessions | 29.0% -> 36.9% | +7.9 pp [-0.9, +15.4], 8/8 | 0.05 / 0.07 | +4.8 pp [-5.2, +16.8] |
| fully reviewed | animals | 42.7% -> 51.7% | +8.9 pp [+2.5, +14.2], 8/8 | 0.03 / 0.10 | +11.0 pp [+1.8, +14.9] |
| all tested | animals | 35.0% -> 44.3% | +9.3 pp [+4.0, +13.6], 8/8 | 0.03 / 0.08 | +11.9 pp [+4.1, +15.6] |

- At the rule's budget the blend catches about 7 pp more junk than the
  control on both blocks (9 pp with animals held out), in every seed. The
  intervals exclude zero in the exact reading on both blocks; in the rule
  reading the fully reviewed one touches zero.
- Against the +3 pp of the G2 gate: the points are above it, the lower
  bounds (+1.5, +2.3) are below it. Suggestive, not shown.
- Other budgets, exact reading, sessions held out: at 0.5% the difference is
  +6.5 pp [-1.8, +11.1] (fully reviewed) and +4.7 pp [-0.4, +10.3] (all); at
  1.0% it is +8.0 pp [+1.6, +11.0] and +6.8 pp [+2.5, +11.0].
- BLA, all reviewed rows: +4.8 pp [+0.6, +7.4] with sessions held out
  (35.7% -> 40.6%), +9.6 pp [+3.4, +12.6] with animals held out.
- The CNN alone is not consistent at the budget (+6.5 pp [-2.4, +10.2] on the
  fully reviewed block, -1.3 pp [-9.4, +5.1] on all tested sessions). The
  global XGBoost is level or below (-1.9 pp [-6.7, +1.7], -3.9 pp
  [-6.9, +0.3]).
- Each model needs its own threshold: at the same miss rate the control sits
  near 0.04 to 0.05 and the blend near 0.09 to 0.12 (their scores are on
  different scales). Across resamples the rule threshold ranges 0.03 to 0.07
  for the control and 0.07 to 0.12 for the blend (5th to 95th percentile), so
  the threshold itself is uncertain by about one grid step either way.
- In review work (derived from the first row, not measured separately):
  7.5 pp of 5,177 reviewed deletes is about 390 candidates over 49 sessions,
  about 8 of the roughly 136 non-duplicate candidates of a session.
- Limits. The budget was chosen after seeing the tables. The thresholds are
  in-sample for every arm, so each arm's miss rate is within the budget by
  construction (0.79% and 0.82% on the first row); whether a threshold set in
  advance keeps the budget on new animals is what G1 measures. A 0.85% budget
  on 1,464 kept cells is 12 cells, more than the 4 of the pre-registered
  point, still few.
- Cross-check: the rule reading reproduces the "rule T" column of
  `RESULTS_TABLES.md` in 98 of 98 arm-by-cell entries.

Which metrics are tied to the miss rate: "junk at matched miss rate" is, by
construction (each arm at its own threshold, same miss rate; 0.70% on BLA
and 0.25% on vCA1 in the G2 cells). The fixed-threshold columns of the
tables ("far at T / junk at T") are not: every arm is read at the same
numeric threshold and the miss rates differ. ROC-AUC and PR-AUC are not
either: they summarise the ranking over every possible threshold, most of
them far above a 1% miss rate, which is why no rule here passes on AUC alone.

## G1: safe auto-reject on new animals (vCA1, fully reviewed sessions)

(i) each animal held out, threshold set by the standing rule on the other
animals; (ii) cohort 5 scored by models trained on the September pool, at the
threshold the standing rule gives on that pool alone.

| arm | (i) missed of 1,464 | worst seed | 95% bound | junk caught | (ii) threshold | (ii) missed of 485 | worst seed | junk caught | verdict |
|---|---|---|---|---|---|---|---|---|---|
| T0 control | 10.0 = 0.68% | 0.82% | 1.16% | 38.6% | 0.03 | 24.0 = 4.95% | 5.57% | 63.5% | FAIL |
| T1 global XGBoost | 10.0 = 0.68% | 0.89% | 1.16% | 36.5% | 0.05 | 32.4 = 6.68% | 7.42% | 67.0% | FAIL |
| C0 CNN | 4.2 = 0.29% | 0.34% | 0.62% | 29.4% | 0.05 | 16.9 = 3.48% | 4.54% | 68.1% | FAIL |
| C1 global CNN | 4.2 = 0.29% | 0.41% | 0.62% | 32.2% | 0.06 | 23.1 = 4.77% | 6.60% | 71.6% | FAIL |
| B0 blend | 7.8 = 0.53% | 0.61% | 0.98% | 44.7% | 0.05 | 18.0 = 3.71% | 4.54% | 66.6% | FAIL |
| B1 global blend | 7.1 = 0.49% | 0.68% | 0.90% | 41.6% | 0.09 | 36.2 = 7.47% | 8.87% | 75.4% | FAIL |
| B2 | 8.9 = 0.61% | 0.82% | 1.07% | 44.6% | 0.07 | 28.4 = 5.85% | 7.22% | 72.6% | FAIL |

Rule: at most 1.0% in (i) and in (ii), and the 95% bound under 1% in (i).
Counts are means over seeds, hence the decimals.

- **(i) alone** (today's pool: 9 animals with reviewed agent sessions, 8 of
  them of the retro-tdTomato prep, held out in 5 folds): the
  control is consistent with 1% but not shown (bound 1.16%). The blend B0 is
  under 1% with its bound just under (0.98%), misses fewer kept cells than the
  control (7.8 against 10.0) and catches 6.1 pp more junk. The CNN alone is
  the safest (0.29%) but catches less junk than the control. The control's
  misses concentrate in pnb109 (4.4 of 106 kept); under B0 that is 1.8.
- **(ii) fails for every arm by a wide margin.** A threshold chosen on the
  September pool (3 animals with agent sessions: pnb88 of the older prep,
  pnb97 and pnb98 of the retro prep) is far too aggressive for cohort 5: it
  removes 64% to 75% of the junk and 3.5% to 7.5% of the real cells. The CNN
  is the least bad (3.48% against the control's 4.95%, at more junk caught).
  At the deployed 0.02 the same September-trained models miss 2.81% (T0),
  1.37% (C0), 1.01% (B0) and 0.93% (B1) of cohort 5's kept cells.
- Reading: how safe a new animal is depends on how many animals of its prep
  the model has seen, far more than on which model it is. No arm tested here
  removes the need for a threshold-0 first pass on a new prep.
- (ii) is confounded, as the README says: cohort 5 also differs in seeding
  (0.70 / 0.60, more junk and duplicates per session), reviewers and two
  re-registered movies.
- Reported only: BLA, animals held out, 267 kept: T0 2.6 missed (0.98%),
  B0 0.6 (0.23%) at 34.5% against 33.3% junk caught. DG_AL, 1,028 kept:
  T0 14.0 missed (1.36%), T1 7.4 (0.72%); the CNN arms and blends miss fewer
  but catch almost no junk there (2% to 11%).

## G3: one model instead of three

| comparison | cell | AUC difference [90%] | junk at matched miss rate [90%] | verdict |
|---|---|---|---|---|
| T1 vs T0 | BLA, sessions | -0.0049 [-0.0074, -0.0024] | +1.2 pp [-2.3, +3.6] | WORSE |
| T1 vs T0 | BLA, animals | -0.0003 [-0.0029, +0.0023] | +2.9 pp [+0.1, +5.9] | NOT WORSE |
| T1 vs T0 | vCA1, sessions | -0.0008 [-0.0030, +0.0014] | -2.0 pp [-5.6, -0.8] | WORSE |
| T1 vs T0 | vCA1, animals | +0.0019 [-0.0007, +0.0044] | -2.6 pp [-6.9, +0.1] | WORSE |
| B1 vs B0 | BLA, sessions | -0.0032 [-0.0052, -0.0012] | -2.8 pp [-4.3, +1.1] | WORSE |
| B1 vs B0 | BLA, animals | -0.0012 [-0.0034, +0.0012] | +0.5 pp [-1.5, +3.1] | NOT WORSE |
| B1 vs B0 | vCA1, sessions | -0.0004 [-0.0024, +0.0014] | +0.8 pp [-5.9, +4.3] | INCONCLUSIVE |
| B1 vs B0 | vCA1, animals | +0.0023 [+0.0005, +0.0040] | -1.7 pp [-6.8, +2.8] | WORSE |

Rule: not worse = AUC >= -0.002 and junk >= -1 pp, with the 90% lower bounds
>= -0.005 and >= -3 pp; the global model passes only if every cell does.
BLA uses all reviewed rows, vCA1 its fully reviewed sessions.

- The clear loss is BLA with sessions held out: 0.005 AUC for the tabular
  model (0 of 8 seeds positive) and 0.003 for the blend.
- On vCA1 the AUC is level or slightly up; the verdicts turn on junk
  differences of 2 to 3 pp with wide intervals, close to the 1.2 pp noise
  floor. "Not worse" is not shown; a real loss is not shown either.
- The fully global blend B1 still ranks better than today's per-area XGBoost:
  +0.0066 AUC [+0.0034, +0.0097] on BLA and +0.0094 [+0.0052, +0.0135] on
  vCA1's fully reviewed block (sessions held out, 8/8 seeds). It is below the
  per-area blend, not below what is deployed.

## DG_AL (advisory; reference = a refit on its own 17 sessions)

| arm | planes held out: AUC difference [90%] | animals held out (2 animals) |
|---|---|---|
| T1 global XGBoost | +0.0082 [+0.0021, +0.0140], 8/8 | +0.0315 [+0.0201, +0.0415], 8/8 |
| C0 CNN | -0.0188 [-0.0317, -0.0068], 0/8 | -0.0257 [-0.0435, -0.0083], 0/8 |
| C1 global CNN | -0.0333 [-0.0468, -0.0182], 0/8 | -0.0268 [-0.0405, -0.0127], 0/8 |
| B0 blend | +0.0072 [+0.0007, +0.0131], 8/8 | +0.0089 [+0.0016, +0.0158], 8/8 |
| B1 global blend | +0.0094 [+0.0012, +0.0175], 8/8 | +0.0275 [+0.0162, +0.0376], 8/8 |

Reference AUC 0.8941 (planes) and 0.8638 (animals). Pooling helps the tabular
model on DG_AL, as in the earlier pooled tests; junk at matched miss rate
+4.1 pp [-3.8, +6.3] and +8.9 pp [+0.9, +15.0]. The CNN alone is clearly
worse there (DG_AL has 2,025 candidates in all; probably too few for it, not
tested), and the blends add AUC but no junk at the matched point (-2.9 to
+0.6 pp).

## An area the model never saw (view X; CNN and blend at 3 seeds)

AUC against the area's own per-area XGBoost:

| area | T1 | C1 | B1 |
|---|---|---|---|
| BLA | -0.0182 [-0.0227, -0.0136] | -0.0198 [-0.0263, -0.0135] | -0.0058 [-0.0104, -0.0016] |
| vCA1, all reviewed rows | -0.0376 [-0.0448, -0.0300] | -0.0294 [-0.0371, -0.0217] | -0.0253 [-0.0324, -0.0178] |
| vCA1, fully reviewed | -0.0292 [-0.0418, -0.0172] | -0.0188 [-0.0306, -0.0078] | -0.0169 [-0.0291, -0.0056] |
| DG_AL | -0.0186 [-0.0303, -0.0068] | -0.1164 [-0.1414, -0.0890] | -0.0247 [-0.0422, -0.0067] |

No global arm can stand in for an area's own labels. A new area still needs
its own labelled sessions and a threshold-0 start.

## The CNN on its own, and the follow-up trigger

CNN alone against T0 (AUC difference, 8 seeds):

| block | C0 per-area | C1 global |
|---|---|---|
| vCA1 fully reviewed, sessions held out | +0.0046 [-0.0012, +0.0105], 8/8 | +0.0054 [-0.0008, +0.0115], 8/8 |
| vCA1 fully reviewed, animals held out | +0.0029 [-0.0036, +0.0099], 7/8 | +0.0075 [+0.0008, +0.0145], 8/8 |
| BLA all reviewed, sessions held out | -0.0000 [-0.0056, +0.0054], 3/8 | -0.0024 [-0.0078, +0.0027], 0/8 |
| BLA all reviewed, animals held out | +0.0067 [-0.0006, +0.0138], 8/8 | +0.0042 [-0.0033, +0.0114], 7/8 |
| BLA fully reviewed (7 sessions), sessions held out | +0.0021 [-0.0266, +0.0296], 5/8 | -0.0041 [-0.0294, +0.0211], 1/8 |

Two-point learning curve: cohort 5, fully reviewed sessions (485 kept), AUC.

| arm | trained on the September pool | trained on today's pool, animal held out | gain |
|---|---|---|---|
| T0 | 0.9152 | 0.9429 | +0.0278 |
| T1 | 0.9126 | 0.9395 | +0.0270 |
| C0 | 0.9407 | 0.9459 | +0.0052 |
| C1 | 0.9405 | 0.9487 | +0.0081 |
| B0 | 0.9375 | 0.9531 | +0.0155 |
| B1 | 0.9356 | 0.9531 | +0.0175 |

**The trigger fired on all three pre-declared signals.** What each is worth:

1. *CNN alone below T0 on a fully reviewed block*: true only through BLA's
   global CNN on 7 sessions (-0.0041, interval about 0.025 each side). On
   vCA1's 49 fully reviewed sessions both CNNs are above the control in every
   seed. Formally fired; weak evidence on its own. (On DG_AL, which the
   signal does not read, the CNN is clearly below.)
2. *G2 fails on vCA1, or G1 fails for every arm*: both happened. This is the
   substantive one: the ranking gain has not turned into a shown review
   saving on vCA1 at its operating point, and nothing is safe on a new prep
   from 2 animals of that prep.
3. *The CNN gains no more than XGBoost from the data added since September*:
   true, +0.005 to +0.008 against +0.028. Two readings fit the same numbers
   and this experiment cannot separate them. The CNN trained on the September
   pool already scored the unseen cohort at 0.941, where XGBoost needed the new
   animals to get to 0.943, so the CNN carried over to new animals much
   better (+0.0256 AUC [+0.0121, +0.0368] over T0 on that block, 8/8 seeds).
   But it then barely moved with much more data, which is what a design at
   its limit looks like, and also what a ceiling set by the labels would
   look like.

So the pre-declared condition for re-opening the CNN design is met. That is
a separate step with its own plan and its own untouched test data; nothing of
it ran here. The plan's first rule for that step applies: measure the ceiling
first (a few sessions reviewed twice), because the errors point that way.

What was saved for it:

- `results/tables/cnn_worst_errors.csv`: per area, the 60 kept cells the
  per-area CNN scored lowest and the 60 deletes it scored highest (fully
  reviewed sessions, sessions held out), with animal, seed level, footprint
  area and both models' scores. Of the 60 high-scored deletes, XGBoost also
  scored above 0.5 on 58 (vCA1), 37 (BLA) and 50 (DG_AL): these are mostly
  shared errors, or labels a second reviewer might not repeat. Of the 60
  low-scored kept cells, XGBoost also scored under 0.2 on 32 (vCA1), 12 (BLA)
  and 30 (DG_AL), so in BLA the CNN's misses are mostly its own. (Counted
  from the CSV on 11-30; bla12 holds 42 of BLA's 60, and it has 3 of the 7
  fully reviewed BLA sessions.)
- `results/tables/sheets/*.png`: contact sheets of the first 30 of each
  (footprint, Cn patch, neighbours, trace).
- Where the per-area CNN is weak, animals held out, reviewed AUC against T0:
  pnb106 0.8811 against 0.9268 (6 sessions, 92 kept), pnb99 0.9083 against
  0.9197 (8 sessions, 314 kept), the 11 sessions reviewed by Alisia 0.8841
  against 0.9233 (247 kept), the older prep (pnb88) 0.8297 against 0.8393
  (11 sessions, 110 kept). Where it is strong: the 15 sessions reviewed by
  Aneesh 0.9293 against 0.9135 (476 kept). The blend recovers the weak spots
  (pnb106 0.9259). Seed spread per arm is in the tables (AUC sd 0.0002 to
  0.0034 on vCA1's fully reviewed block).

## PR-AUC with junk as the positive class (report-only, Amendment 1)

It enters no rule. On BLA and vCA1 it tells the same story as ROC-AUC: in
the four gated cells, every arm whose ROC-AUC interval excludes zero has a
PR-AUC interval that excludes zero with the same sign; the one sign
difference is within noise for both (T1 on BLA with animals held out:
ROC-AUC -0.0003, PR-AUC +0.0007). On DG_AL it adds a caveat: the blends'
ROC-AUC gains there are not matched by PR-AUC (B0, animals held out: ROC-AUC
+0.0089 [+0.0016, +0.0158], PR-AUC -0.0038 [-0.0173, +0.0102]), in line with
the blends catching no more junk at the matched point; the pooled tabular
model gains on both. Chance level = the junk share of the block, so values
are not comparable between blocks.

| block (sessions held out) | junk share | T0 | B0 - T0 [90%] | B1 - T0 [90%] | T1 - T0 [90%] | C0 - T0 [90%] |
|---|---|---|---|---|---|---|
| BLA, all reviewed rows | 0.791 | 0.9737 | +0.0030 [+0.0019, +0.0041], 8/8 | +0.0022 [+0.0011, +0.0034], 8/8 | -0.0012 [-0.0021, -0.0003], 0/8 | -0.0004 [-0.0024, +0.0014], 0/8 |
| vCA1, fully reviewed | 0.780 | 0.9798 | +0.0033 [+0.0020, +0.0047], 8/8 | +0.0031 [+0.0016, +0.0048], 8/8 | -0.0004 [-0.0011, +0.0004], 1/8 | +0.0016 [-0.0004, +0.0037], 8/8 |

## Limits

- Everything about BLA's operating point is censored evidence: 7 fully
  reviewed sessions, 267 kept cells. Its miss rate cannot be bounded at 1%
  from existing data.
- The G2 matched point on vCA1 is about 4 kept cells; the test had no power
  for a 3 pp junk difference there.
- Cohort 5's fully reviewed block (485 kept) separates 3% from under 1%, not
  1% from 0.5%; view P is confounded by the seeding, reviewer and movie
  changes since September.
- The CNN's thresholds for G1 (ii) and all view-X CNN numbers rest on 3
  seeds, as planned. CNN numbers reproduce to seed spread, not bit for bit.
- The blend weight (0.5), the CNN config and the XGBoost settings were frozen
  from September; nothing was tuned, so nothing here is optimistic through
  selection. The other side of that: a better blend weight or config was not
  looked for.
- The README was amended twice after the freeze (Amendment 1, the report-only
  PR-AUC column; Amendment 2, the post hoc budget analysis); its hash differs
  from the frozen one for those reasons only. Neither touches a rule.

## Next: prospective confirmation on the 3odor returns (frozen 2026-11-30)

`CONFIRM_3ODOR.md` is a second pre-registration, written and sealed on 11-30
11:36 before any of the 64 staged cohort-5 3odor sessions was pushed or
labelled. It freezes the deployed XGBoost (a copy), one CNN fit on the whole
11-29 pool, and two policies with thresholds from the standing rule: raise
the XGBoost threshold to 0.04, or keep 0.02 and let the blend reject below
0.08 on top. Because those sessions are curated at 0.02, the extra junk each
policy removes and the extra kept cells it loses are measured without bias
once the labels are back. `s8_confirm.py score` stores each session's scores
(16 of 64 at the freeze, all before any label existed); hashes are in
`results/confirm_3odor/manifest.json`. The evaluation script,
`s9_confirm_eval.py`, was written and sealed on 11-30 11:54, also before any
label existed (its hash and those of the modules it imports are in
`results/confirm_3odor/manifest_eval.json`, a second file because the first
manifest is write-once). `run --go` is the one scoring: it refuses when the
script changed after its seal, when fewer than 48 sessions count, or when a
labelled session has no frozen scores. `test_s9_confirm_eval.py` (20 checks)
covers the analysis against brute force, the four outcomes, the session
bookkeeping in a temp directory, and a rehearsal of the whole chain on 28
training-pool sessions with out-of-fold scores as stand-ins.

## Not done in this round

No deployment code and no refreshed Stage 3 brief; no ensemble; no tuning; no
CNN redesign; no scoring of the 3odor sessions staged on 11-29 (kept
untouched as the confirmation set for a later step). No step of the approved
plan was skipped. Nothing was committed.

## Files

| file | holds |
|---|---|
| `README.md` | the pre-registration and Amendment 1 |
| `RESULTS_TABLES.md` | every table: all blocks, per animal, prep, seed level, reviewer, side lanes, G1 per animal |
| `results/tables/eval.json` | the same as data |
| `results/tables/eval_tabular_2237.json`, `results/logs/s5_eval_tabular*.log` | the tabular-only runs made before the CNN scores existed |
| `BUDGET_POSTHOC.md`, `results/tables/budget_posthoc.json` | post hoc: junk caught at a fixed miss-rate budget (Amendment 2) |
| `results/censor_sim.txt` | censoring simulation, September pool and this experiment |
| `results/tables/cnn_worst_errors.csv`, `results/tables/sheets/` | CNN error diagnostics |
| `results/scores/` | out-of-fold scores of every arm, view and seed (`partial/` = one file per CNN unit) |
| `results/freeze/` | the frozen pool and its manifest |
| `results/logs/s4_cnn.log` | the GPU queue |
