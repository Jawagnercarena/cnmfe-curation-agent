"""
model.py -- what the window knows about a session: geometry, statistics, marks.

No Tk, no matplotlib.  Phase 1 (read-only viewer): marks live in memory only and
are never written anywhere.
"""
from __future__ import annotations

import numpy as np

from . import contours as _contours
from . import display as D
from . import stats as S
from .session_files import SessionData

N_CLIP_TRANSIENTS = 8     # n / N: these highest peaks first, then every other event
# Two drawn outlines count as lying on top of each other when the shared area is
# at least this share of the smaller outline.  A display choice (what gets a line
# of text), not a merge rule.
STACK_MIN = 0.10


def _box(center, half: int, d1: int, d2: int):
    """Fixed-size window (r0, r1, c0, c1) of side 2*half+1 around a centre,
    shifted (not shrunk) to stay inside the frame."""
    side = 2 * half + 1
    side_r, side_c = min(side, d1), min(side, d2)
    r0 = int(np.clip(round(center[0]) - half, 0, d1 - side_r))
    c0 = int(np.clip(round(center[1]) - half, 0, d2 - side_c))
    return r0, r0 + side_r, c0, c0 + side_c


class ReviewModel:
    def __init__(self, sess: SessionData, progress=None):
        self.sess = sess
        K, d1, d2, T = sess.K, sess.d1, sess.d2, sess.T
        fp = sess.footprints
        say = progress or (lambda msg: None)

        say("contours")
        self.contours = _contours.all_contours(fp)
        self.cents = S.centroids(fp)
        self.masks = S.overlap_masks(fp)
        areas = self.masks.reshape(K, -1).sum(axis=1).astype(np.float64)
        diam = 2.0 * np.sqrt(np.median(areas[areas > 0]) / np.pi) if (areas > 0).any() else 12.0
        self.diam = float(diam)
        self.half_crop = int(np.clip(round(2.0 * diam), 20, 64))
        self.half_ctx = int(np.clip(round(4.5 * diam), 48, 128))
        cents_ok = np.where(np.isfinite(self.cents), self.cents, [[d1 / 2, d2 / 2]])
        self.crop_box = [_box(c, self.half_crop, d1, d2) for c in cents_ok]
        self.ctx_box = [_box(c, self.half_ctx, d1, d2) for c in cents_ok]
        # tighter window for the footprint and event-image panels: the cell's own
        # extent plus a margin, never wider than the clip crop
        self.fp_box = []
        for k in range(K):
            rr, cc = np.nonzero(self.masks[k])
            ext = max(np.ptp(rr), np.ptp(cc)) + 1 if rr.size else 0
            half = int(np.clip(np.ceil(0.75 * ext) + 8, 14, self.half_crop))
            self.fp_box.append(_box(cents_ok[k], half, d1, d2))

        say("events")
        self.events = [S.distinct_events(S.detect_events(sess.C_raw[k])) for k in range(K)]
        self.blocks = [S.block_stats(sess.C_raw[k], self.events[k]["peaks"]) for k in range(K)]
        self.transients = [S.clip_transients(sess.C[k], self.events[k], N_CLIP_TRANSIENTS, 10)
                           for k in range(K)]

        say("footprints and neighbours")
        self.fpfeat = [S.footprint_features(fp[k], sess.Cn) for k in range(K)]
        self.neigh = S.neighbour_table(self.cents, self.masks, sess.C_raw)

        # outlines lying on top of each other: shared area of the drawn (80%-energy)
        # outlines, as a share of the smaller one
        self.outline_px = [_contours.interior_pixels(c, (d1, d2)) for c in self.contours]
        self.stacked = [[] for _ in range(K)]
        for k in range(K):
            a = self.outline_px[k]
            for e in self.neigh[k]:
                j = e["j"]
                b = self.outline_px[j]
                if j <= k or a.size == 0 or b.size == 0:
                    continue
                share = np.intersect1d(a, b, assume_unique=True).size / min(a.size, b.size)
                if share >= STACK_MIN:
                    self.stacked[k].append({"j": j, "share": float(share), "r": e["r"]})
                    self.stacked[j].append({"j": k, "share": float(share), "r": e["r"]})
        for lst in self.stacked:
            lst.sort(key=lambda e: -e["share"])

        # per-cell table of numbers; movie-based columns are filled in later
        nan = np.full(K, np.nan)
        self.tab = {
            "n_events": np.array([len(e["peaks"]) for e in self.events], np.float64),
            "ev_per_1000": np.array([len(e["peaks"]) / T * 1000.0 for e in self.events]),
            "z_median": np.array([np.median(e["z"]) if len(e["z"]) else np.nan
                                  for e in self.events]),
            "z_max": np.array([e["z"].max() if len(e["z"]) else np.nan for e in self.events]),
            "sigma": np.array([e["sigma"] for e in self.events]),
            "wander": np.array([b["wander"] for b in self.blocks]),
            "occupancy": np.array([b["occupancy"] for b in self.blocks]),
            "top_share": np.array([b["top_share"] for b in self.blocks]),
            "noise_ratio": np.array([b["noise_ratio"] for b in self.blocks]),
            "area": np.array([f["area"] for f in self.fpfeat], np.float64),
            "circularity": np.array([f["circularity"] for f in self.fpfeat]),
            "eccentricity": np.array([f["eccentricity"] for f in self.fpfeat]),
            "ring_contrast": np.array([f["ring_contrast"] for f in self.fpfeat]),
            "cn_correlation": np.array([f["cn_correlation"] for f in self.fpfeat]),
            "f0": nan.copy(), "dff_peak": nan.copy(), "dff_median": nan.copy(),
            "eta_r": nan.copy(), "eta_shift": nan.copy(), "field_share": nan.copy(),
        }
        self.pct = {}
        self._rank()

        # display dF/F (set by attach_movie_stats)
        self.A_hat, self.nA_all = S.unit_footprints(sess.A_all)
        self.dff_scale = np.full(K, np.nan)       # multiply C_raw by this -> dF/F
        self.zeroed_row = None                    # file row extract_DF_F would zero
        self.f0_all = None
        self.eta = {}                             # k -> (image in noise units, n events)
        self.box_lim = {}                         # k -> raw limits of the context window
        self.disturbance = None
        self.field_z = None                       # whole-field change score per frame
        self.field_chance = np.nan                # share expected for random onsets
        self.field_state = "pending"              # 'pending' | 'skipped' | 'failed'

        # marks: in memory only
        self.marks = np.zeros(K, np.int8)
        self._undo: list = []                     # ('mark', k, old code) | ('edit', k, None)
        self.undone = None                        # kind of the entry undo() took back last
        # splits and trims drawn in the review window (see add_edit)
        self.edits: list = []
        self.part_contours = {}                   # k -> outlines of the parts split off it

    # ------------------------------------------------------------------ ranks
    def _rank(self):
        for key, v in self.tab.items():
            self.pct[key] = S.percentile_ranks(v)

    # ------------------------------------------------------------ movie-based
    def attach_movie_stats(self, mstats):
        """Display dF/F baselines from the sampled frames."""
        sess = self.sess
        f0_all = S.compute_f0(self.A_hat, self.nA_all,
                              sess.C_raw_all[:, mstats.sample_idx], mstats.sample)
        self.f0_all = f0_all                      # projection units, every file row
        f0 = f0_all[sess.rows]
        nA = self.nA_all[sess.rows]
        ok = f0 > 0
        # F0 is a projection onto the unit-energy footprint, not a grey level.
        # Divided by the footprint's summed weights it is the weighted mean
        # baseline pixel value under the footprint, which IS in grey levels.
        a_sum = np.asarray(self.A_hat.sum(axis=1)).ravel()[sess.rows]
        self.tab["f0"] = np.where(a_sum > 0, f0 / np.where(a_sum > 0, a_sum, 1.0), np.nan)
        self.dff_scale = np.where(ok, nA / np.where(ok, f0, 1.0), np.nan)
        for k in range(sess.K):
            ev = self.events[k]
            if len(ev["peaks"]) and np.isfinite(self.dff_scale[k]):
                amp = (ev["xs"][ev["peaks"]] - ev["base"]) * self.dff_scale[k]
                self.tab["dff_peak"][k] = float(amp.max())
                self.tab["dff_median"][k] = float(np.median(amp))
        self.zeroed_row = S.zeroed_by_save(self.A_hat[sess.rows])
        self._rank()

    def ensure_box_lim(self, k: int, mstats):
        """Fixed raw-view limits of cell k's context window, from the sampled
        frames (every third one; computed once per cell)."""
        if k not in self.box_lim:
            from .movie import box_limits
            self.box_lim[k] = box_limits(mstats.sample[::3], self.ctx_box[k])
        return self.box_lim[k]

    def set_disturbance(self, dist):
        """dist: per-frame whole-field disturbance (movie.whole_field_disturbance)."""
        self.disturbance = dist
        self.field_z = S.field_change_z(dist)
        self.field_chance = S.field_chance(self.field_z)
        for k in range(self.sess.K):
            share, _ = S.field_coincidence(self.events[k]["onsets"], self.field_z)
            self.tab["field_share"][k] = share
        self._rank()

    def compute_eta(self, k: int, movie, mstats):
        """Event-triggered image of cell k on its crop window, in noise units,
        plus its agreement with the footprint.  Safe to call from a worker
        thread; store the result with store_eta on the GUI thread."""
        from .movie import SMOOTH_SIGMA
        import scipy.ndimage as ndi
        ev = self.events[k]
        if len(ev["peaks"]):
            order = np.argsort(-ev["z"])
            peaks, onsets = ev["peaks"][order], ev["onsets"][order]
        else:
            peaks, onsets = self.transients[k]
        box = self.crop_box[k]
        img, n = S.event_triggered_image(movie, peaks, onsets, box)
        if img is None:
            return None
        r0, r1, c0, c1 = box
        z = ndi.gaussian_filter(img, SMOOTH_SIGMA, mode="nearest") / mstats.noise[r0:r1, c0:c1]
        agree = S.footprint_agreement(z, self.sess.footprints[k][r0:r1, c0:c1])
        return {"k": k, "img": z.astype(np.float32), "n": n, "raw": img, **agree}

    def store_eta(self, res):
        if res is None:
            return
        k = res["k"]
        self.eta[k] = res
        self.tab["eta_r"][k] = res["r"]
        self.tab["eta_shift"][k] = res["shift"]
        self.pct["eta_r"] = S.percentile_ranks(self.tab["eta_r"])
        self.pct["eta_shift"] = S.percentile_ranks(self.tab["eta_shift"])

    # ------------------------------------------------------------------ marks
    def mark(self, k: int, code: int):
        self._undo.append(("mark", k, int(self.marks[k])))
        self.marks[k] = code

    def undo(self):
        """Take back the latest mark or edit.  Returns the cell it belonged
        to (None when there is nothing to undo); self.undone says which kind."""
        if not self._undo:
            return None
        kind, k, old = self._undo.pop()
        self.undone = kind
        if kind == "mark":
            self.marks[k] = old
        else:
            self.edits.pop()              # edits and their undo entries share one order
            self._refresh_outline(k)
        return k

    # ------------------------------------------------------------------ edits
    # Splits and trims of the pass being reviewed.  Here they are only kept
    # and drawn; MATLAB applies them when the pass ends, with the statements of
    # viewNeurons.m.  The rules below mirror those statements:
    #   split   the part inside the outline becomes a NEW neuron at the end of
    #           the set (same trace); the cell keeps the rest.  Applied at once,
    #           so a second split cuts what the first one left.
    #   trim    the cell keeps only what is inside the outline.  Applied when
    #           the pass ends, to the cell itself and not to parts split off it;
    #           a later trim replaces an earlier one, trim cancel removes it.
    def add_edit(self, kind: str, k: int, mask=None):
        if kind not in ("split", "trim", "trim_cancel"):
            raise ValueError(kind)
        self.edits.append({"kind": kind, "k": int(k),
                           "mask": None if mask is None else np.asarray(mask, bool)})
        self._undo.append(("edit", int(k), None))
        self._refresh_outline(k)

    def splits_of(self, k: int) -> list:
        return [e["mask"] for e in self.edits if e["k"] == k and e["kind"] == "split"]

    def trim_of(self, k: int):
        """The trim outline standing for cell k, or None."""
        mask = None
        for e in self.edits:
            if e["k"] == k and e["kind"] in ("trim", "trim_cancel"):
                mask = e["mask"]
        return mask

    def is_edited(self, k: int) -> bool:
        return bool(self.splits_of(k)) or self.trim_of(k) is not None

    def current_fp(self, k: int, extra=None) -> np.ndarray:
        """Footprint of cell k as it will be after the pass: what the splits
        left, inside the trim outline.  extra = (kind, mask) previews one more
        edit that has not been accepted yet."""
        fp = self.sess.footprints[k]
        splits, trim = self.splits_of(k), self.trim_of(k)
        if extra is not None:
            if extra[0] == "split":
                splits = splits + [extra[1]]
            else:
                trim = extra[1]
        if not splits and trim is None:
            return fp
        fp = fp.copy()
        for mask in splits:
            fp[mask] = 0
        if trim is not None:
            fp[~trim] = 0
        return fp

    def split_parts(self, k: int, extra=None) -> list:
        """Footprints of the new neurons split off cell k, in the order made."""
        splits = self.splits_of(k)
        if extra is not None and extra[0] == "split":
            splits = splits + [extra[1]]
        parts, fp = [], self.sess.footprints[k].copy()
        for mask in splits:
            parts.append(np.where(mask, fp, 0).astype(fp.dtype))
            fp[mask] = 0
        return parts

    def edit_share(self, k: int, kind: str, mask) -> float:
        """Share of the cell's summed footprint weight inside the outline
        (of what earlier splits left, for a split)."""
        fp = self.current_fp(k, ("trim", None))       # what the splits left, untrimmed
        total = float(fp.sum())
        return float(fp[np.asarray(mask, bool)].sum()) / total if total > 0 else 0.0

    def edit_counts(self) -> dict:
        ks = sorted({e["k"] for e in self.edits})
        return {"split": sum(len(self.splits_of(k)) for k in ks),
                "trim": sum(1 for k in ks if self.trim_of(k) is not None)}

    def edit_text(self, k: int) -> str:
        """'' or e.g. 'split x2, trimmed' for the side panel."""
        n, t = len(self.splits_of(k)), self.trim_of(k) is not None
        parts = ([f"split x{n}" if n > 1 else "split"] if n else []) + (["trimmed"] if t else [])
        return ", ".join(parts)

    def _refresh_outline(self, k: int):
        self.contours[k] = _contours.footprint_contour(self.current_fp(k))
        self.part_contours[k] = [_contours.footprint_contour(p) for p in self.split_parts(k)]

    def counts(self) -> dict:
        m = self.marks
        return {"keep": int((m == D.KEEP).sum()), "delete": int((m == D.DELETE).sum()),
                "motion": int((m == D.MOTION).sum()),
                "undecided": int((m == D.UNDECIDED).sum())}

    def orientation_check(self, movie, n_cells: int = 8) -> dict:
        """Where cells brighten in the movie has to be where their footprints
        are, and clearly better than on the transposed footprints: the guard
        against a movie read in the wrong pixel order.  Uses the cells with the
        largest events.  Returns orient.check_orientation's dict (ok True /
        False / None, detail)."""
        from . import orient
        sess = self.sess
        order = np.argsort(-np.nan_to_num(self.tab["z_max"], nan=-1.0))
        pairs = []
        for k in order[:n_cells]:
            ev = self.events[int(k)]
            if len(ev["peaks"]) == 0:
                continue
            top = np.argsort(-ev["z"])[:4]
            img, _ = S.event_triggered_image(movie, ev["peaks"][top], ev["onsets"][top],
                                             (0, sess.d1, 0, sess.d2), max_events=4)
            if img is not None:
                pairs.append((img, sess.footprints[int(k)]))
        return orient.check_orientation(pairs)

    # --------------------------------------------------------------- outlines
    def cells_at(self, row: float, col: float) -> list:
        """Candidates whose drawn outline contains the point, nearest centre
        first.  What the MATLAB video viewer prints on a click ("Clicked on
        neuron i" for every contour around the point)."""
        hits = [k for k, con in enumerate(self.contours) if _contours.contains(con, row, col)]

        def dist(k):
            c = self.cents[k]
            return float(np.hypot(c[0] - row, c[1] - col)) if np.isfinite(c).all() else np.inf

        return sorted(hits, key=dist)

    def name_mark(self, k: int) -> str:
        """'#12 (keep)' -- candidate number and its current mark."""
        return f"#{int(self.sess.cand_no[k])} ({D.DECISION_NAMES[int(self.marks[k])]})"

    def stacked_line(self, k: int, limit: int = 4) -> str:
        """One line of text for a candidate whose outline lies on others ('' if
        it does not): who, how much of the smaller outline is shared, how alike
        the traces are, and the other's mark once it has one."""
        st = self.stacked[k]
        if not st:
            return ""
        parts = []
        for e in st[:limit]:
            j = e["j"]
            r = f"{e['r']:.2f}" if np.isfinite(e["r"]) else "--"
            mark = int(self.marks[j])
            tail = "" if mark == D.UNDECIDED else f" ({D.DECISION_NAMES[mark]})"
            parts.append(f"#{int(self.sess.cand_no[j])} {100 * e['share']:.0f}% r {r}{tail}")
        more = f"; +{len(st) - limit} more" if len(st) > limit else ""
        n = len(st)
        return (f"#{int(self.sess.cand_no[k])} outline lies on {n} other{'s' if n > 1 else ''}: "
                + "; ".join(parts) + more
                + "   [% of the smaller outline shared, r = trace correlation]")

    # ------------------------------------------------------------------ merge
    def merge_suggestions(self) -> list:
        """Pairs at the curator's merge-hint thresholds (the 20%-of-max masks
        share at least S.MERGE_OVERLAP_MIN of the smaller one and the raw traces
        correlate at S.MERGE_CORR_MIN or more), most alike first:
        [(a, b, overlap, r), ...] with a < b.  A hint, not a decision."""
        out = []
        for a in range(self.sess.K):
            for e in self.neigh[a]:
                if e["merge"] and e["j"] > a:
                    out.append((a, int(e["j"]), float(e["overlap"]), float(e["r"])))
        out.sort(key=lambda t: -(t[2] * t[3]))
        return out

    def pair_numbers(self, a: int, b: int):
        """(overlap, trace r) of two cells, or (0.0, nan) when they are further
        apart than the neighbour table reaches."""
        for e in self.neigh[a]:
            if e["j"] == b:
                return float(e["overlap"]), float(e["r"])
        return 0.0, float("nan")

    def merge_preview(self, ks):
        """What merging the cells ks would give, for DISPLAY: (footprint image,
        trace).  The same alternating rank-1 fit as
        cnmfe_manual_merge_merge_neurons.m (ks[0] is the survivor and the
        starting trace) without its noise scaling, so shape and time course are
        right and the scale is arbitrary.  MATLAB computes the real neuron."""
        sess = self.sess
        ks = [int(k) for k in ks]
        A = sess.footprints[ks].reshape(len(ks), -1).astype(np.float64)    # (n, pixels)
        C = sess.C_raw[ks].astype(np.float64)                              # (n, T)
        active = A.sum(axis=0) > 0
        Aa = A[:, active]
        ci = C[0].copy()
        ai = np.zeros(int(active.sum()))
        for _ in range(10):                  # data = Aa.T @ C, never formed
            den = float(ci @ ci)
            if den <= 0:
                break
            ai = Aa.T @ (C @ ci) / den
            den = float(ai @ ai)
            if den <= 0:
                break
            ci = (ai @ Aa.T) @ C / den
        img = np.zeros(A.shape[1])
        img[active] = ai
        return img.reshape(sess.d1, sess.d2).astype(np.float32), ci

    # ------------------------------------------------------------------- clip
    def clip_window(self, k: int, ti: int):
        """(start, stop, peak, onset) of the clip for transient ti of cell k."""
        peaks, onsets = self.transients[k]
        ti = int(ti) % len(peaks)
        pk, on = int(peaks[ti]), int(onsets[ti])
        start = max(0, on - D.CLIP_PRE)
        stop = min(self.sess.T, pk + D.CLIP_POST + 1)
        return start, stop, pk, on

    def gallery(self, k: int):
        """Events for the gallery: (largest, spread), each a list of event
        indices into self.events[k] (largest by z; spread = evenly over time)."""
        ev = self.events[k]
        n = len(ev["peaks"])
        if n == 0:
            return [], []
        largest = list(np.argsort(-ev["z"])[:D.GALLERY_N])
        if n <= D.GALLERY_N:
            spread = list(range(n))
        else:
            spread = sorted(set(int(round(v)) for v in np.linspace(0, n - 1, D.GALLERY_N)))
        return [int(i) for i in largest], [int(i) for i in spread]

    # ------------------------------------------------------------------- text
    def _p(self, key: str, k: int) -> str:
        v = self.pct[key][k]
        return f"p{v:3.0f}" if np.isfinite(v) else "    "

    def stats_text(self, k: int) -> str:
        """The statistics panel as plain text (no reference, no explanations)."""
        return "\n".join(text for text, _ in self.stats_rows(k))

    def stats_rows(self, k: int, ref=None, explain: bool = False) -> list:
        """
        The statistics panel as (line, tag) pairs.
          tag  'head'  a section title
               'warn'  a value marked LOW / HIGH against the reference
               'note'  explanation text        'ref'  what was measured
               ''      everything else
        ref      reference.Reference of the session's area, or None: adds the
                 kept-cell range (and the mark) to the lines that have one
        explain  adds, under each line, what the number is and how to read it
        """
        from . import reference as R
        t, sess = self.tab, self.sess
        ev, b, f = self.events[k], self.blocks[k], self.fpfeat[k]
        rows: list = []

        def num(v, fmt):
            return format(v, fmt) if np.isfinite(v) else "--"

        def note(key):
            if explain and key in R.EXPLAIN:
                rows.extend((s, "note") for s in R.wrap(R.EXPLAIN[key]))

        def head(text, key=None):
            rows.append((text, "head"))
            note(key)

        def stat(text, key=None, value=None):
            tag = ""
            if ref is not None and key is not None:
                rng = ref.range_text(key)
                if rng:
                    flag = ref.flag(key, value)
                    text = f"{text:<38s} {rng}" + (f" {flag}" if flag else "")
                    tag = "warn" if flag else ""
            rows.append((text, tag))
            note(key)
            if explain and ref is not None and key is not None:
                rows.extend((s, "ref") for s in ref.lines(key))

        def val(key):
            return float(t[key][k])

        if ref is not None:
            rows.append((ref.legend(), "note"))
        if explain:
            rows.extend((s, "note") for s in R.wrap(R.EXPLAIN["legend"], ""))
        head("EVENTS (shape-qualified, distinct peaks)", "events")
        stat(f"  count          {int(t['n_events'][k]):5d}            {self._p('n_events', k)}",
             "n_events")
        stat(f"  per 1000 fr    {num(t['ev_per_1000'][k], '5.2f')}            "
             f"{self._p('ev_per_1000', k)}", "ev_per_1000", val("ev_per_1000"))
        stat(f"  median peak    {num(t['z_median'][k], '5.1f')} noise sd   {self._p('z_median', k)}",
             "z_median", val("z_median"))
        stat(f"  largest peak   {num(t['z_max'][k], '5.1f')} noise sd   {self._p('z_max', k)}",
             "z_max", val("z_max"))
        if np.isfinite(self.dff_scale[k]):
            stat(f"  dF/F largest   {num(100 * t['dff_peak'][k], '5.1f')} %          "
                 f"{self._p('dff_peak', k)}", "dff_peak", val("dff_peak"))
            stat(f"  dF/F median    {num(100 * t['dff_median'][k], '5.1f')} %          "
                 f"{self._p('dff_median', k)}", "dff_median", val("dff_median"))
        else:
            stat("  dF/F           -- (no baseline)")
        head("NOISE")
        stat(f"  trace sigma    {num(t['sigma'][k], '5.2f')} C_raw      {self._p('sigma', k)}",
             "sigma")
        stat(f"  block max/min  {num(t['noise_ratio'][k], '5.2f')} x          "
             f"{self._p('noise_ratio', k)}", "noise_ratio", val("noise_ratio"))
        head("STABILITY (10 blocks)")
        stat(f"  baseline wander {num(t['wander'][k], '4.1f')} noise sd   {self._p('wander', k)}",
             "wander", val("wander"))
        nb = int((b['n_events'] > 0).sum())
        stat(f"  blocks w/ event {nb:2d} / {len(b['n_events'])}", "occupancy", val("occupancy"))
        stat(f"  busiest block  {num(100 * t['top_share'][k], '5.0f')} % of events",
             "top_share", val("top_share"))
        head("MOVIE")
        if k in self.eta:
            stat(f"  footprint match r {num(t['eta_r'][k], '5.2f')}      {self._p('eta_r', k)}",
                 "eta_r", val("eta_r"))
            stat(f"  centre shift     {num(t['eta_shift'][k], '5.1f')} px",
                 "eta_shift", val("eta_shift"))
        else:
            stat("  footprint match  ... computing")
            note("eta_r")
        if self.disturbance is not None:
            share = t['field_share'][k]
            hit = int(round(share * len(ev['onsets']))) if np.isfinite(share) else 0
            pc = f"{100 * share:.0f}%" if np.isfinite(share) else "--"
            rows.append((f"  at whole-field change {hit:3d} / {len(ev['onsets'])} events = {pc}", ""))
            rows.append((f"    (by chance {100 * self.field_chance:.1f}%; advisory, not validated)",
                         ""))
        else:
            rows.append(({"pending": "  at whole-field change ... scanning movie",
                          "skipped": "  at whole-field change -- (scan skipped)",
                          "failed": "  at whole-field change -- (scan failed)"}[self.field_state],
                         ""))
        note("field_share")
        head("FOOTPRINT")
        stat(f"  area {int(f['area']):4d} px   pixels>0 {f['n_pixels']:4d}", "area", val("area"))
        stat(f"  circularity     {f['circularity']:5.2f}", "circularity", val("circularity"))
        stat(f"  eccentricity    {f['eccentricity']:5.2f}", "eccentricity", val("eccentricity"))
        stat(f"  ring contrast {f['ring_contrast']:5.2f}       {self._p('ring_contrast', k)}",
             "ring_contrast", val("ring_contrast"))
        stat(f"  Cn correlation {f['cn_correlation']:5.2f}      {self._p('cn_correlation', k)}",
             "cn_correlation", val("cn_correlation"))
        nb_list = self.neigh[k]
        head(f"NEIGHBOURS within {int(S.NB_DIST)} px: {len(nb_list)}", "neighbours")
        for e in nb_list[:6]:
            tag = "  << merge?" if e["merge"] else ""
            rows.append((f"  #{int(sess.cand_no[e['j']]):<4d} {e['dist']:4.0f} px  ov "
                         f"{e['overlap']:.2f}  r {num(e['r'], '5.2f')}{tag}", ""))
        if len(nb_list) > 6:
            rows.append((f"  ... {len(nb_list) - 6} more", ""))
        head("DISPLAY dF/F", "dff")
        if np.isfinite(t['f0'][k]):
            flag = "  LOW: dF/F unstable" if t['f0'][k] < S.F0_UNSTABLE else ""
            rows.append((f"  baseline under footprint {t['f0'][k]:6.1f} grey{flag}", ""))
        else:
            rows.append(("  baseline under footprint --", ""))
        if self.zeroed_row is not None and self.zeroed_row == k:
            rows.append(("  NOTE: as the set stands, the save would", ""))
            rows.append(("  zero this cell's row in C_df.txt", ""))
        if explain:
            if ref is not None:
                head("REFERENCE (the [a to b] ranges, LOW / HIGH)")
                rows.extend((s, "note") for s in ref.about())
            else:
                head("REFERENCE")
                rows.extend((s, "note") for s in R.wrap(
                    "None for this session's area: the kept-cell ranges are measured on "
                    "labelled sessions (agent/review_stats_reference.py) and no file "
                    "exists for it.", "  "))
        return rows
