# Prospective confirmation on the cohort-5 3odor sessions

PRE-REGISTRATION. Written 2026-11-30, before any of the 64 sessions was
pushed to a reviewer or had a label. Its sha256, and those of the frozen
models, thresholds and session list, are in
`results/confirm_3odor/manifest.json` (`s8_confirm.py seal`). A later edit
shows up as a hash mismatch and must be listed under "Amendments" at the end
with the date and what was already known.

Approved by the user 2026-11-30 ("go, write the protocol and freeze the
models"). Nothing here edits production code and nothing is deployed.

## Why

`RESULTS.md`: by the pre-registered rules the CNN blend failed on vCA1 at the
deployed threshold 0.02 (junk at matched miss rate +1.2 pp [-4.9, +7.9]). A
post hoc look at the standing rule's 0.85% miss-rate budget (Amendment 2 of
`README.md`) showed about +7 pp junk for the blend, and also that most of the
available saving comes from using the budget at all: on the fully reviewed
sessions XGBoost at 0.02 misses 0.25% and catches 30.9% of the junk; XGBoost
at the budget 44.3%; the blend 51.7%. That look was chosen after the results
were seen. This document turns it into a test on sessions nobody has reviewed.

The decision it feeds: keep vCA1 at 0.02, raise the XGBoost threshold, or add
the blend as a second stage.

## What is frozen

- **Sessions**: the 64 cohort-5 3odor sessions staged on 2026-11-29
  (`results/confirm_3odor/sessions.txt`; pnb99 10, pnb102 11, pnb104 8, pnb105
  12, pnb106 11, pnb109 12). At the freeze (11-30 11:35) 16 had been through
  the watcher's automatic pass at 0.02 and were scored on the spot, one was
  running, 47 were still waiting as tifs, none was pushed and none had
  labels. The three 3odor sessions of these animals that were
  reviewed earlier (the dim run) are in the frozen training pool and are not
  part of this.
- **XGBoost**: a copy of the deployed `agent/model/vCA1/classifier.joblib`
  (225 sessions, threshold 0.02, 35 features), scored as `curator.py` does.
  Scored with it, the 16 curated sessions give exactly the watcher's
  auto-reject sets.
- **CNN**: one fit of the September configuration (`fixed12+nbtrace`, 12
  epochs, single member) on every row of the vCA1 pool frozen on 2026-11-29,
  with the training code of `s4_cnn.py` and model seed 4200; weights saved.
  None of the 64 sessions is in that pool.
- **Blend**: 0.5 XGBoost + 0.5 CNN on a review-set candidate; the XGBoost
  score where the CNN has no input (empty footprint).
- **Thresholds**, from the standing rule (largest threshold on the grid with
  mean miss rate <= 0.85% and worst seed <= 1.0%) applied to this experiment's
  out-of-fold scores with sessions held out, and required to hold on the fully
  reviewed block and on all tested sessions:
  - policy X, "raise the XGBoost threshold": reject when XGBoost < **0.04**;
  - policy B, "blend as a second stage": reject when XGBoost < 0.02 or
    blend < **0.08**.
  On the fully reviewed block of the 11-29 pool these gave: today's 0.02
  alone 0.25% missed / 30.9% junk; X 0.62% / 42.0%; B 0.64% / 47.5%
  (`results/confirm_3odor/thresholds.json`).
- **Scores**: `s8_confirm.py score` writes, per session and write-once, the
  frozen XGBoost score of every candidate and the frozen CNN score of every
  review-set candidate, with the sha256 of the session's
  `candidate_features.npz` and `review_neuron.mat` and a flag saying whether
  `labels.mat` existed at that moment. It reads no label.

## What these sessions can and cannot show

They are curated by the deployed model at 0.02, so every candidate the
reviewer sees scored at least 0.02. For a policy stricter than today's, the
candidates it would additionally reject are therefore all reviewed: the extra
junk it removes and the extra kept cells it loses are measured exactly.

Not measurable here: cells already lost below 0.02 (never reviewed), hence
the total miss rate; anything about new animals or preps (these are the same
six animals as in the training pool); replacing XGBoost by the blend outright
(a candidate XGBoost rejects and the blend would keep has no label).

## Rows and definitions

- A session counts once it is ingested with a `labels.mat` that matches its
  live review set. Sessions retired, held or re-run with another review set
  are reported and left out.
- Rows: the review-set candidates of the counted sessions. Kept cell = label
  1. Junk = label 0 that is not a duplicate delete (the trainer's
  `_agent_duplicate_mask`), as everywhere in this experiment.
- Policy X(t): frozen XGBoost score < t. Policy B(t): frozen XGBoost score
  < 0.02 or frozen blend < t.
- Extra miss rate of a policy = kept cells among the rows it rejects / all
  kept cells in the rows. Extra junk = junk among the rows it rejects / all
  junk in the rows.
- Extra-miss budget = **0.60%** of kept cells: the standing rule's 0.85%
  minus the 0.25% that 0.02 already costs on the fully reviewed sessions of
  the 11-29 pool.
- Intervals: 90% session bootstrap, 1,000 resamples; where a threshold is
  chosen on the data it is re-chosen inside every resample.

## Rules

**Q1, safety, per policy at its frozen threshold.** PASS = pooled extra miss
rate <= 0.60%. Printed with it: the count, the one-sided 95% exact upper
bound, and the count per animal. An animal with at least 3 extra misses and
more than 1.0% of its kept cells is flagged CAUTION; the flag does not change
the verdict, it is for the user's decision.

**Q2, gain.** Junk removed at the 0.60% extra-miss budget, each arm at its
own largest threshold (0.001 steps) within the budget on the returned rows,
blend second stage minus XGBoost alone. PASS = at least +3.0 pp and the 90%
interval excludes zero.

**Outcome.**

| Q1 for B(0.08) | Q2 | Q1 for X(0.04) | called | implement |
|---|---|---|---|---|
| pass | pass | any | BLEND CONFIRMED | blend as a second stage for vCA1 at 0.08; BLA on the same code with its own threshold |
| fail | pass | any | RANKS BETTER, THRESHOLD DID NOT HOLD | no blend from this check; then as the rows below |
| any | fail | pass | THRESHOLD ONLY | raise the vCA1 XGBoost threshold to 0.04, no blend |
| any | fail | fail | STAY | keep 0.02, no blend |

The decision stays the user's; this table fixes what the numbers will be
called before anyone has seen them.

Reported beside the rules, deciding nothing: extra misses and extra junk at
the frozen thresholds for both policies, and at 0.03 for X and 0.07 / 0.09 /
0.10 for B; ROC-AUC and PR-AUC (junk positive) of XGBoost, CNN and blend on
the rows; the split by animal, by seeding level and by reviewer; and the
same analysis on only the sessions whose curation equals the frozen XGBoost
at 0.02 (a session curated after a retrain of the deployed model is curated
by another model, and its review set is then not exactly "frozen XGBoost
>= 0.02").

## When it is scored

Once, when the user calls it and at least 48 of the 64 sessions are counted.
Sessions that arrive later go into an addendum with the same code. Until
then this analysis does not read the labels of these sessions. Ingest and
retraining go on as usual: they do not touch the frozen models.

The evaluation script is not written yet. It has to implement exactly the
definitions above, with `s7_budget_posthoc.at_budget` for the budget point
and `s5_eval.boot_weights` for the resampling, and its hash is added to the
manifest before it is run on labels.

## What to expect (from the 11-29 pool; not a promise)

If these sessions behave like the fully reviewed sessions of the pool:
extra misses about 0.37% for X(0.04) and 0.39% for B(0.08); junk removed
about 11 pp (X) and 17 pp (B) beyond 0.02; and the Q2 difference near +7 pp
with an interval of roughly 4 pp either side, as on the 92 tested sessions.
Sixty-four sessions are enough to see +7 pp, not enough to separate +3 from
+5.

Q1 is expected to be close for these animals. On the cohort-5 sessions of
the pool (out-of-fold scores, sessions held out, rows that a 0.02 curation
shows) the extra misses were 0.59% for both policies on the 15 fully reviewed
sessions, and 0.47% (X) and 0.70% (B) on the 28 censored ones, against the
0.60% budget. The thresholds were set by the standing rule on all animals and
are left as the rule gave them.

Without labels, the 16 sessions scored at the freeze look like the pool's
cohort-5 sessions: of their 1,839 review-set candidates X(0.04) would reject
191 more (10.4%; pool 10.6% to 12.1%) and B(0.08) 416 more (22.6%; pool
20.3% to 21.5%). No shift of the score scale is visible.

## Limits

- Same six animals as the training pool: this is the known-animal case. A
  new animal or prep still starts at threshold 0.
- The total miss rate rests on the 0.25% base measured elsewhere; if 0.02
  loses more than that on 3odor, every total is higher by the same amount for
  every policy.
- One reviewer (all 64 go to Taylor), one CNN fit, one task.
- The second-stage policy is what is tested. It never shows a reviewer more
  than today's 0.02 does; it cannot recover a cell that 0.02 already loses.

## Files

| file | does | writes |
|---|---|---|
| `s8_confirm.py` | session list, model copies, thresholds, CNN fit, input parity check, per-session scores, manifest | `results/confirm_3odor/` only |
| `extract_confirm.m` | review-set footprints and traces out of `review_neuron.mat` (explicit paths) | `results/confirm_3odor/ext/` only |
| `results/confirm_3odor/sessions.txt` | the 64 sessions | |
| `results/confirm_3odor/models/` | frozen XGBoost copy and CNN weights (local, not in git) with their `.json` records | |
| `results/confirm_3odor/thresholds.json` | the standing-rule tables behind 0.04 and 0.08 | |
| `results/confirm_3odor/scores/` | one `.npz` (local) and one `.json` record per scored session | |
| `results/confirm_3odor/manifest.json` | the hashes | |

## Amendments

(none)
