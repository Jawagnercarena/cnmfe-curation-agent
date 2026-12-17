"""
reference.py -- what the numbers in the statistics panel mean, and what they
looked like on labelled sessions.

Two parts:

EXPLAIN  the fixed part: what each statistic is and how to read it.  Written
         from the code that computes it (stats.py, features.py); no cut-off in
         it is a validated threshold.

Reference  the measured part, read from reference/<AREA>.json.  That file is
         written by agent/review_stats_reference.py from labelled sessions: per
         statistic, the spread among candidates the reviewers kept and among
         candidates they deleted.  The panel prints the middle 90% of the kept
         candidates beside each value and marks a value LOW / HIGH when it lies
         outside that range on a side where deleted candidates are at least
         FLAG_RATIO times as common as kept ones.

An area without a file simply has no reference: the panel then shows the
numbers and the explanations only.
"""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import numpy as np

REF_DIR = Path(__file__).resolve().parent / "reference"
SCHEMA = 1
TAIL = 0.05            # the kept range runs from this quantile to 1 - this
# A side of the kept range is marked only when deleted candidates are at least
# this many times as common there as kept ones (which are TAIL there by
# construction).  A display choice: it decides what gets a mark, nothing else.
FLAG_RATIO = 4.0
WRAP = 51              # characters of explanation text per line in the panel

# statistic -> factor from the stored value to the number the panel prints
SHOWN_AS = {"dff_peak": 100.0, "dff_median": 100.0, "occupancy": 10.0, "top_share": 100.0}

EXPLAIN = {
    "legend":
        "pNN is this candidate's rank among the candidates of THIS session "
        "(p50 = the middle one). It says unusual here; it does not say good or bad.",
    "events":
        "An event: the 3-frame smoothed raw trace rises 3.5 noise SD above its "
        "median and reaches at least 5 SD within 15 frames. This is ACORN's own "
        "detector (the one behind the classifier's event features), not part of "
        "CNMF-E. A transient that crosses the threshold twice on the way up "
        "counts once.",
    "n_events":
        "Events found in the whole session.",
    "ev_per_1000":
        "The count per 1000 frames, so sessions of different length compare. "
        "With 0 events the clip shows the trace's largest bump, which did not "
        "qualify as an event.",
    "z_median":
        "Typical event height above the trace's median, in units of the trace's "
        "own frame-to-frame noise. The detector's floor is 5, so a value just "
        "above 5 means the events only just clear it.",
    "z_max":
        "Height of the single largest event, same unit. One large event with "
        "nothing else is worth a look at its clip.",
    "dff_peak":
        "The largest event as a percentage of the resting brightness under the "
        "footprint (display dF/F). It depends on how bright the resting pixels "
        "are: the same cell on a brighter background reads lower.",
    "dff_median":
        "The typical event in the same percentage.",
    "sigma":
        "Frame-to-frame noise of the raw trace, in C_raw units. It is the "
        "'noise sd' unit used above. It is not comparable between sessions, so "
        "only the rank is shown.",
    "noise_ratio":
        "The session is cut into 10 equal blocks. This is the noise of the "
        "noisiest block divided by the noise of the quietest. 1.0 = the same "
        "noise all session. A high value means the noise changed during the "
        "session; the strip under the whole-session trace shows where.",
    "wander":
        "Each block's resting level (its 20th percentile); highest minus "
        "lowest, in noise SD. How far the floor of the trace moved over the "
        "session: bleaching, slow focus drift or a background change. It does "
        "not say which.",
    "occupancy":
        "How many of the 10 blocks hold at least one event: activity spread "
        "over the session, or confined to part of it.",
    "top_share":
        "Share of all events that fall in the single busiest block. 100% = "
        "every event in one tenth of the session. With N events it cannot be "
        "below 1/N, so read it together with the count. A cell that answers to "
        "one part of the task and an artifact at one moment look the same "
        "here: play the clips of that block.",
    "eta_r":
        "Does the movie brighten where the footprint is? The mean change of the "
        "raw movie at the 6 largest events (3 frames at the peak minus 3 frames "
        "before the onset) is correlated, pixel by pixel, with the footprint, "
        "over the footprint and 4 px around it. 1 = the brightening has the "
        "footprint's shape and place. Near 0 = it has another shape or place: "
        "a neighbour, neuropil, or a change of the whole field. A cell that "
        "moves in and out of focus in place can still score high.",
    "eta_shift":
        "Distance in pixels between the footprint's centre and the centre of "
        "that brightening. Read it against the cell's size.",
    "field_share":
        "Share of this candidate's events that start within 1-2 frames of a "
        "frame in which the WHOLE field changed (score of 12 or more). Read it "
        "against the 'by chance' line: that is the share events at random times "
        "would give. Well above chance = its events are timed with field-wide "
        "changes; play those clips. The cut of 12 was chosen by eye on one "
        "session and has not been checked against labels.",
    "area":
        "Pixels above 20% of the footprint's peak, largest connected piece "
        "only. 'pixels>0' counts every non-zero pixel, so a wide faint skirt "
        "shows as a large gap between the two.",
    "circularity":
        "4 pi area / perimeter^2 of that piece: a smooth disc is 1, a ragged "
        "or branching outline is far lower. It measures how smooth the edge "
        "is more than how round the cell looks.",
    "eccentricity":
        "Elongation of that piece: 0 = round, 1 = a line.",
    "ring_contrast":
        "Mean of the correlation image (Cn) inside the footprint's core (above "
        "half its peak) minus its mean in a ring 3-8 px outside, in SD of the "
        "whole Cn image. Positive = the candidate stands out from its "
        "surroundings in Cn. Near 0 or negative = it does not.",
    "cn_correlation":
        "Correlation between the footprint's weights and the Cn image over the "
        "footprint. High = the footprint has the shape of a spot in Cn.",
    "neighbours":
        "Candidates whose centre lies within 60 px. ov = shared area as a share "
        "of the smaller footprint; r = correlation of the two raw traces. "
        "'<< merge?' marks ov >= 0.30 together with r >= 0.70 (the curator's "
        "merge hint): possibly one cell found twice. High ov with low r = two "
        "different sources on top of each other.",
    "dff":
        "Resting brightness under the footprint, in grey levels. Below 5 the "
        "dF/F percentages are unstable (a division by almost nothing); read "
        "the SD units instead.",
}


def wrap(text: str, indent: str = "     ") -> list:
    return [indent + line for line in textwrap.wrap(text, WRAP)]


def _num(v: float) -> str:
    """Three significant digits at most; a whole number is printed as one."""
    a = abs(v)
    if a >= 100 or (a >= 1 and abs(v - round(v)) < 1e-6):
        return f"{v:.0f}"
    if a >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}"


class Reference:
    """The measured spread of each statistic on one area's labelled sessions."""

    def __init__(self, js: dict, path: Path | None = None):
        if js.get("schema") != SCHEMA:
            raise ValueError(f"reference schema {js.get('schema')!r}, expected {SCHEMA}")
        self.js = js
        self.path = path
        self.area = str(js["area"])
        self.stats = js["stats"]
        self.n_sessions = int(js["n_sessions"])
        self.groups = {k: int(v) for k, v in js["groups"].items()}
        self.made = str(js.get("made", ""))[:10]

    # ---------------------------------------------------------------- ranges
    def _entry(self, key: str):
        e = self.stats.get(key)
        if not e or "p5" not in e.get("keep", {}) or "p95" not in e.get("keep", {}):
            return None
        return e

    def kept_range(self, key: str):
        """(low, high) of the middle 90% of kept candidates, in stored units."""
        e = self._entry(key)
        return None if e is None else (float(e["keep"]["p5"]), float(e["keep"]["p95"]))

    def telling(self, key: str) -> tuple:
        """(low side is marked, high side is marked) for this statistic."""
        e = self._entry(key)
        if e is None:
            return False, False
        need = FLAG_RATIO * TAIL
        return (float(e.get("delete_below_keep_p5", 0.0)) >= need,
                float(e.get("delete_above_keep_p95", 0.0)) >= need)

    def flag(self, key: str, value) -> str:
        """'LOW' / 'HIGH' when the value lies outside the kept range on a side
        that is marked for this statistic, else ''.  A missing value gets none."""
        rng = self.kept_range(key)
        if rng is None or value is None or not np.isfinite(value):
            return ""
        low, high = self.telling(key)
        if low and value < rng[0]:
            return "LOW"
        if high and value > rng[1]:
            return "HIGH"
        return ""

    def range_text(self, key: str) -> str:
        """'[0.16 to 3.9]' in the units the panel prints, '' without a range."""
        rng = self.kept_range(key)
        if rng is None:
            return ""
        f = SHOWN_AS.get(key, 1.0)
        return f"[{_num(f * rng[0])} to {_num(f * rng[1])}]"

    # ------------------------------------------------------------- sentences
    def lines(self, key: str) -> list:
        """What was measured for one statistic, as short lines of text."""
        e = self._entry(key)
        if e is None:
            return []
        f = SHOWN_AS.get(key, 1.0)
        k, d = e["keep"], e.get("delete", {})
        out = [f"kept:    {_num(f * k['p5'])} to {_num(f * k['p95'])}, typical {_num(f * k['p50'])}"]
        if "p5" in d:
            out.append(f"deleted: {_num(f * d['p5'])} to {_num(f * d['p95'])}, "
                       f"typical {_num(f * d['p50'])}")
        low, high = self.telling(key)
        if "delete_below_keep_p5" in e and "delete_above_keep_p95" in e:
            out.append(f"deleted outside it: {100 * e['delete_below_keep_p5']:.0f} in 100 below, "
                       f"{100 * e['delete_above_keep_p95']:.0f} above")
        for marked, side in ((low, "below"), (high, "above")):
            ks = e.get(f"kept_share_{side}_keep_p{5 if side == 'below' else 95}")
            if marked and ks is not None:
                out.append(f"of all candidates {side} it, {100 * ks:.0f} in 100 were kept")
        a = e.get("auc_keep_over_delete")
        if a is not None and np.isfinite(a):
            n = int(round(100 * a))
            if 45 <= n <= 55:
                out.append(f"neither group is higher on average ({n} of 100 pairs)")
            elif n > 55:
                out.append(f"kept one is higher in {n} of 100 kept-deleted pairs")
            else:
                out.append(f"kept one is lower in {100 - n} of 100 kept-deleted pairs")
        return ["     " + s for s in out]

    def legend(self) -> str:
        return f"[a to b] = 9 in 10 kept cells ({self.area} reference)"

    def about(self) -> list:
        """The closing block: where the ranges come from and what they are not."""
        g = self.groups
        n_all = int(self.js.get("n_candidates", sum(g.values())))
        text = (
            f"From {self.n_sessions} labelled {self.area} sessions, measured {self.made}: "
            f"{n_all} candidates that went through a MATLAB review -- {g.get('keep', 0)} "
            f"kept, {g.get('delete', 0)} deleted, {g.get('motion', 0)} motion-tagged, "
            f"{g.get('duplicate', 0)} deleted as a second copy of a kept cell (those two "
            f"groups are left out of 'deleted'). "
            + (f"{100 * g.get('keep', 0) / n_all:.0f} in 100 of all of them were kept. "
               if n_all else ""))
        rule = (
            "[a to b] is the middle 90% of the KEPT candidates, so 5 in 100 kept lie below "
            "it and 5 above. LOW / HIGH marks a value outside it on a side where deleted "
            f"candidates are at least {FLAG_RATIO:.0f} times as common as kept ones; other "
            "sides get no mark. A mark is a reason to look at the clips, not a verdict.")
        limits = (
            "Limits: the numbers describe what earlier reviewers decided on first-pass "
            "candidates of these sessions, with the labels as labels.mat has them. They "
            "are not a ground truth, and other preparations may differ.")
        return wrap(text, "  ") + wrap(rule, "  ") + wrap(self._marks_text(), "  ") \
            + wrap(limits, "  ")

    def _marks_text(self) -> str:
        """How many marks kept and deleted candidates carry, when the file's
        count was made with the rule this window uses; else ''."""
        m = self.js.get("marks")
        if not m or m.get("flag_ratio") != FLAG_RATIO or m.get("tail") != TAIL:
            return ""
        try:
            k, d, by = m["by_group"]["keep"], m["by_group"]["delete"], m["by_marks"]
            return (
                f"Marks per candidate on these sessions: of the kept, {100 * k['0']:.0f} in 100 "
                f"carry none and {100 * k['3+']:.0f} in 100 carry three or more; of the "
                f"deleted, {100 * d['0']:.0f} carry none and {100 * d['3+']:.0f} three or more. "
                f"Of the candidates with no mark, {100 * by['0']['kept']:.0f} in 100 were "
                f"kept; with three or more, {100 * by['3+']['kept']:.0f} in 100. So marks "
                f"count against a candidate, and no mark is not by itself a reason to keep.")
        except (KeyError, TypeError):
            return ""


def area_of(session_dir, override: str | None = None):
    """Area whose reference fits this session folder: the override, else the
    folder two levels up (DATA_PARENT/<area>/<task>/<session>), when a
    reference file for it exists."""
    if override:
        return override
    p = Path(session_dir)
    for cand in (p.parent.parent.name, p.parent.name):
        if cand and (REF_DIR / f"{cand}.json").is_file():
            return cand
    return None


def load(area: str | None, ref_dir: Path | None = None):
    """Reference for an area, or None when there is no (readable) file."""
    if not area:
        return None
    path = Path(ref_dir or REF_DIR) / f"{area}.json"
    if not path.is_file():
        return None
    try:
        return Reference(json.loads(path.read_text(encoding="utf-8", errors="replace")), path)
    except Exception:
        return None
