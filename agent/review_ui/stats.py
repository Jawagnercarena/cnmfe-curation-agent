"""
stats.py -- per-candidate statistics for the review window.

Everything is in FRAMES.  The stored frame rate (3.75 Hz) is known to be wrong
for AVG5x data, so nothing here is in seconds, Hz or per-minute.

The event detector is the one behind the classifier's v2b features
(features.event_features_b); its constants are imported from there so the two
cannot drift apart, and test_review_ui_stats.py checks they agree.
"""
from __future__ import annotations

import numpy as np
import scipy.ndimage as ndi

from . import _AGENT  # noqa: F401
import features
from features import (_V2B_K, _V2B_PEAK_WIN, _V2B_PEAK_Z, _V2B_REFRACT, NB_DIST)

N_BLOCKS = 10
MERGE_OVERLAP_MIN = 0.30      # same thresholds as curator.py:55-56
MERGE_CORR_MIN = 0.70
# Whole-field change.  FIELD_Z is a display choice, NOT a validated cut: on the
# one session it was looked at (091526-pnb106, 2026-12-09) the score is heavy
# tailed, z >= 12 marked 0.7% of frames in 74 runs, and the largest runs were
# field-wide deformations that rigid registration had left (not brightness, not
# population activity).  Treat the count as a pointer to look, not a verdict.
FIELD_WIN = 301               # frames, running median removed before scoring
FIELD_Z = 12.0
F0_UNSTABLE = 5.0             # grey levels; below this a dF/F is not trustworthy


# ---------------------------------------------------------------- transients

def find_trace_transients(c, k: int = 5, minsep: int = 10, onset_frac: float = 0.1):
    """Port of ca_source_extraction/utilities/find_trace_transients.m.
    Returns (peaks, onsets), 0-based frame numbers, highest peak first."""
    c = np.asarray(c, np.float64).ravel()
    n = c.size
    if n < 3:
        pk = int(np.argmax(c)) if n else 0
        return np.array([pk], np.int64), np.array([pk], np.int64)
    cand = np.flatnonzero((c[1:-1] > c[:-2]) & (c[1:-1] >= c[2:])) + 1
    if cand.size == 0:
        cand = np.array([int(np.argmax(c))])
    cand = cand[np.argsort(-c[cand], kind="stable")]
    peaks: list[int] = []
    for ci in cand:
        if not peaks or all(abs(int(ci) - p) >= minsep for p in peaks):
            peaks.append(int(ci))
        if len(peaks) >= k:
            break
    onsets = []
    for pk in peaks:
        thr = onset_frac * c[pk]
        i = pk
        while i > 0 and c[i - 1] > thr and c[i - 1] < c[i]:
            i -= 1
        onsets.append(i)
    return np.array(peaks, np.int64), np.array(onsets, np.int64)


def clip_transients(c, ev: dict, k: int = 8, minsep: int = 10):
    """What the n / N keys step through for one cell: (peaks, onsets), 0-based.

    First the k highest peaks of the denoised trace c, highest first
    (find_trace_transients, what the MATLAB video viewer steps through), then
    every other qualified event of ev (distinct_events), largest first.  An
    event whose peak lies within minsep frames of one of the first k is that
    transient and is not listed twice.  So every event the statistics count can
    be reached with n, and the first k presses show what they always showed."""
    peaks, onsets = find_trace_transients(c, k, minsep)
    pk, on = [int(p) for p in peaks], [int(o) for o in onsets]
    first = list(pk)
    ev_peaks = np.asarray(ev.get("peaks", []), np.int64)
    if ev_peaks.size:
        z = np.asarray(ev["z"], np.float64)
        ev_onsets = np.asarray(ev["onsets"], np.int64)
        for i in np.argsort(-z, kind="stable"):
            p = int(ev_peaks[i])
            if all(abs(p - q) >= minsep for q in first):
                pk.append(p)
                on.append(int(ev_onsets[i]))
    return np.array(pk, np.int64), np.array(on, np.int64)


# -------------------------------------------------------------------- events

def noise_sigma(x) -> float:
    """Robust frame-to-frame noise of a trace (features.event_features_b's
    sigma): 1.4826 * median(|diff|) / sqrt(2); falls back to the SD."""
    x = np.asarray(x, np.float64)
    if x.size < 2:
        return 1.0
    sig = 1.4826 * float(np.median(np.abs(np.diff(x)))) / np.sqrt(2)
    if sig <= 0:
        sig = float(x.std()) or 1.0
    return sig


def detect_events(x) -> dict:
    """Shape-qualified transients of one raw trace, same rule as
    features.event_features_b.  Returns onsets, peaks, z (peak height in noise
    units), base (median of the smoothed trace), sigma, xs (smoothed trace)."""
    x = np.asarray(x, np.float64)
    T = len(x)
    xs = np.convolve(x, np.ones(3) / 3, mode="same")
    base = float(np.median(xs))
    sig = noise_sigma(x)
    above = xs > base + _V2B_K * sig
    ons = np.where(above[1:] & ~above[:-1])[0] + 1
    if len(ons):
        keep = [ons[0]]
        for o in ons[1:]:
            if o - keep[-1] >= _V2B_REFRACT:
                keep.append(o)
        ons = np.asarray(keep)
    onsets, peaks, zs = [], [], []
    for o in ons:
        pk_end = min(o + _V2B_PEAK_WIN, T)
        pk = o + int(np.argmax(xs[o:pk_end]))
        z = (xs[pk] - base) / sig
        if z >= _V2B_PEAK_Z:
            onsets.append(int(o))
            peaks.append(int(pk))
            zs.append(float(z))
    return {"onsets": np.array(onsets, np.int64), "peaks": np.array(peaks, np.int64),
            "z": np.array(zs, np.float64), "base": base, "sigma": sig, "xs": xs}


def distinct_events(ev: dict) -> dict:
    """
    One entry per distinct peak.  detect_events (like the classifier feature it
    mirrors) counts every upward threshold crossing, so a transient that wobbles
    across the threshold on its way up is counted more than once, each time with
    the same peak.  For a reviewer's count and for the gallery that is one event:
    keep the earliest onset of each peak.  n_crossings keeps the detector's count.
    """
    out = dict(ev)
    out["n_crossings"] = int(len(ev["peaks"]))
    if len(ev["peaks"]):
        _, first = np.unique(ev["peaks"], return_index=True)
        first = np.sort(first)
        out["onsets"] = ev["onsets"][first]
        out["peaks"] = ev["peaks"][first]
        out["z"] = ev["z"][first]
    return out


def block_stats(x, ev_peaks, n_blocks: int = N_BLOCKS) -> dict:
    """
    Session cut into n_blocks equal blocks.
      baseline  20th percentile of the 3-frame smoothed trace, per block
      noise     noise_sigma per block
      n_events  qualified events per block
    Summaries:
      wander       (max baseline - min baseline) / session noise  [noise units]
      occupancy    share of blocks holding at least one event     [0..1]
      top_share    share of all events that fall in the busiest block
      noise_ratio  highest block noise / lowest block noise
    """
    x = np.asarray(x, np.float64)
    T = len(x)
    edges = np.linspace(0, T, n_blocks + 1).astype(np.int64)
    xs = np.convolve(x, np.ones(3) / 3, mode="same")
    sig = noise_sigma(x)
    base_b = np.zeros(n_blocks)
    noise_b = np.zeros(n_blocks)
    for b in range(n_blocks):
        a, e = int(edges[b]), int(edges[b + 1])
        seg = xs[a:e]
        base_b[b] = float(np.percentile(seg, 20)) if seg.size else np.nan
        noise_b[b] = noise_sigma(x[a:e]) if e - a >= 3 else np.nan
    ev_peaks = np.asarray(ev_peaks, np.int64)
    n_b = np.histogram(ev_peaks, bins=edges)[0].astype(np.int64) if T else np.zeros(n_blocks, np.int64)
    n_tot = int(n_b.sum())
    nmin = float(np.nanmin(noise_b)) if np.isfinite(noise_b).any() else np.nan
    return {
        "edges": edges, "baseline": base_b, "noise": noise_b, "n_events": n_b,
        "wander": float((np.nanmax(base_b) - np.nanmin(base_b)) / sig) if sig > 0 else np.nan,
        "occupancy": float((n_b > 0).mean()),
        "top_share": float(n_b.max() / n_tot) if n_tot else np.nan,
        "noise_ratio": float(np.nanmax(noise_b) / nmin) if nmin and nmin > 0 else np.nan,
    }


# ------------------------------------------------------------- display dF/F

def unit_footprints(A):
    """Rows of a (N, P) sparse footprint matrix scaled to unit energy.
    Returns (A_hat csr float32, norms (N,))."""
    import scipy.sparse as sp
    A = sp.csr_matrix(A, dtype=np.float32)
    nA = np.sqrt(np.asarray(A.multiply(A).sum(axis=1)).ravel())
    inv = np.where(nA > 0, 1.0 / np.where(nA > 0, nA, 1.0), 0.0)
    return sp.diags(inv.astype(np.float32)) @ A, nA.astype(np.float64)


def compute_f0(A_hat, nA, C_raw_at_sample, sample, chunk: int = 64) -> np.ndarray:
    """
    Baseline fluorescence F0 of every component, from sampled frames:

        F0_k = median_t [ a_k' Y(t) - sum_j (a_k' a_j) ||A_j|| C_raw_j(t) ]

    with a_k the unit-energy footprint.  This is extract_DF_F.m's Df
    (df_window empty, median) WITHOUT its step that treats the most diffuse
    component as background and zeroes it -- so every cell gets a baseline.
    The display dF/F is then  ||A_k|| C_raw_k(t) / F0_k.

    A_hat (N, P) csr, nA (N,), C_raw_at_sample (N, n), sample (n, d1, d2) with
    pixels flattened in the same (row-major) order as A_hat's columns.
    """
    N = A_hat.shape[0]
    n = sample.shape[0]
    P = A_hat.shape[1]
    proj = np.empty((N, n), np.float64)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        Y = np.ascontiguousarray(sample[s:e].reshape(e - s, P).T, dtype=np.float32)
        proj[:, s:e] = A_hat @ Y
    G = np.asarray((A_hat @ A_hat.T).todense(), np.float64)
    model = G @ (nA[:, None] * np.asarray(C_raw_at_sample, np.float64))
    return np.median(proj - model, axis=1)


def zeroed_by_save(A_hat) -> int:
    """Row that extract_DF_F.m would treat as background and zero in C_df:
    argmin over components of sum(a^6) on unit-energy footprints."""
    a2 = A_hat.multiply(A_hat)
    a6 = a2.multiply(a2).multiply(a2)
    return int(np.argmin(np.asarray(a6.sum(axis=1)).ravel()))


# ----------------------------------------------------- movie-based measures

def event_triggered_image(movie, peaks, onsets, box, max_events: int = 6):
    """
    Mean over up to max_events events of
        mean(frames peak-1 .. peak+1) - mean(3 frames ending 2 before the onset)
    on the window box = (r0, r1, c0, c1).  Raw grey levels, unsmoothed.
    Returns (image, n_used); image is None when no event is usable.
    """
    r0, r1, c0, c1 = box
    acc = np.zeros((r1 - r0, c1 - c0), np.float64)
    n = 0
    for pk, on in zip(list(peaks)[:max_events], list(onsets)[:max_events]):
        pk, on = int(pk), int(on)
        a0, a1 = max(0, pk - 1), min(movie.T, pk + 2)
        b1 = max(0, on - 2)
        b0 = max(0, b1 - 3)
        if b1 - b0 < 1 or a1 - a0 < 1:
            continue
        fa = movie.frames(a0, a1)[:, r0:r1, c0:c1].astype(np.float64).mean(axis=0)
        fb = movie.frames(b0, b1)[:, r0:r1, c0:c1].astype(np.float64).mean(axis=0)
        acc += fa - fb
        n += 1
    if n == 0:
        return None, 0
    return (acc / n).astype(np.float32), n


def footprint_agreement(eta: np.ndarray, fp_crop: np.ndarray) -> dict:
    """
    Does the brightening have the footprint's shape and place?
      r      Pearson r between the event-triggered image and the footprint over
             the footprint's 20%-of-max mask dilated by 4 px
      shift  distance in px between the footprint's weight centroid and the
             centroid of the positive part of the event image in that region
    """
    fp = np.asarray(fp_crop, np.float64)
    if fp.max() <= 0 or eta is None:
        return {"r": np.nan, "shift": np.nan}
    region = ndi.binary_dilation(fp > 0.2 * fp.max(), iterations=4)
    if region.sum() < 5:
        return {"r": np.nan, "shift": np.nan}
    e = np.asarray(eta, np.float64)
    a = e[region] - e[region].mean()
    b = fp[region] - fp[region].mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    r = float((a * b).sum() / den) if den > 0 else np.nan
    rr, cc = np.mgrid[0:fp.shape[0], 0:fp.shape[1]]
    wf = fp
    we = np.clip(e, 0, None) * region
    if we.sum() <= 0:
        return {"r": r, "shift": np.nan}
    cf = np.array([(rr * wf).sum(), (cc * wf).sum()]) / wf.sum()
    ce = np.array([(rr * we).sum(), (cc * we).sum()]) / we.sum()
    return {"r": r, "shift": float(np.hypot(*(cf - ce)))}


def field_change_z(disturbance, win: int = FIELD_WIN) -> np.ndarray:
    """
    Whole-field change score per frame: the disturbance (1 - correlation of the
    frame with the session mean image) minus its running median over `win`
    frames, in robust SD units (MAD of the residual).  The running median takes
    out slow changes of the field, so the score marks frames that depart from
    their own surroundings.
    """
    d = np.asarray(disturbance, np.float64)
    res = d - ndi.median_filter(d, size=min(win, max(3, len(d) | 1)), mode="nearest")
    mad = 1.4826 * float(np.median(np.abs(res - np.median(res))))
    return res / (mad if mad > 0 else 1.0)


def field_chance(field_z, z_thr: float = FIELD_Z) -> float:
    """Share of ALL frames that, taken as an event onset, would count as
    coinciding with a whole-field change -- what field_coincidence returns for
    events placed at random.  The number a cell's share has to be read against."""
    if field_z is None:
        return np.nan
    high = np.asarray(field_z) >= z_thr
    T = len(high)
    covered = np.zeros(T, bool)
    for off in (-1, 0, 1, 2):                 # the window [onset-1, onset+2]
        a, e = max(0, -off), min(T, T - off)
        covered[a:e] |= high[a + off:e + off]
    return float(covered.mean()) if T else np.nan


def field_coincidence(ev_onsets, field_z, z_thr: float = FIELD_Z):
    """Share of events whose window [onset-1, onset+2] holds a frame with a
    whole-field change score of at least z_thr.  Returns (share, n_hit); share
    is nan with no events.  Advisory: it says an event coincides with a change
    of the whole field, not that the change caused it."""
    ev_onsets = np.asarray(ev_onsets, np.int64)
    if ev_onsets.size == 0 or field_z is None:
        return np.nan, 0
    high = np.asarray(field_z) >= z_thr
    T = len(high)
    hit = 0
    for o in ev_onsets:
        a, e = max(0, int(o) - 1), min(T, int(o) + 3)
        if high[a:e].any():
            hit += 1
    return hit / len(ev_onsets), hit


# ------------------------------------------------------- footprints, neighbours

def footprint_features(fp: np.ndarray, Cn) -> dict:
    """Size and shape from the classifier's own feature code."""
    out = dict(features.spatial_features(fp))
    out["cn_correlation"] = features.cn_features(fp, Cn)["cn_correlation"]
    fmax = float(fp.max())
    half = fp >= 0.5 * fmax if fmax > 0 else np.zeros(fp.shape, bool)
    out["ring_contrast"] = features._v2b_ring_contrast(half, Cn)
    out["n_pixels"] = int((fp > 0).sum())
    return out


def centroids(footprints: np.ndarray) -> np.ndarray:
    """Weight centroid (row, col) of each footprint of an (N, d1, d2) stack."""
    n, d1, d2 = footprints.shape
    rr = np.arange(d1, dtype=np.float64)
    cc = np.arange(d2, dtype=np.float64)
    out = np.full((n, 2), np.nan)
    for i in range(n):
        w = footprints[i].astype(np.float64)
        s = w.sum()
        if s > 0:
            out[i, 0] = (w.sum(axis=1) * rr).sum() / s
            out[i, 1] = (w.sum(axis=0) * cc).sum() / s
    return out


def overlap_masks(footprints: np.ndarray) -> np.ndarray:
    """Boolean masks at 20% of each footprint's max (features.pairwise_overlap)."""
    return np.array([fp > 0.20 * fp.max() for fp in footprints])


def neighbour_table(cents: np.ndarray, masks: np.ndarray, traces: np.ndarray,
                    max_dist: float = NB_DIST) -> list:
    """
    For each cell, its neighbours within max_dist px (centroid distance), nearest
    first: list of dicts {j, dist, overlap, r, merge}.
      overlap  intersection / smaller area on the 20%-of-max masks
               (features.pairwise_overlap's definition)
      r        Pearson r of the raw traces
      merge    True at the curator's merge-hint thresholds
    """
    n = len(cents)
    areas = masks.reshape(n, -1).sum(axis=1).astype(np.float64)
    tr = np.asarray(traces, np.float64)
    tc = tr - tr.mean(axis=1, keepdims=True)
    tn = np.sqrt((tc * tc).sum(axis=1))
    out = [[] for _ in range(n)]
    for i in range(n):
        if not np.isfinite(cents[i]).all():
            continue
        d = np.hypot(cents[:, 0] - cents[i, 0], cents[:, 1] - cents[i, 1])
        for j in np.flatnonzero((d <= max_dist) & (np.arange(n) > i)):
            j = int(j)
            mn = min(areas[i], areas[j])
            ov = float((masks[i] & masks[j]).sum() / mn) if mn > 0 else 0.0
            den = tn[i] * tn[j]
            r = float((tc[i] * tc[j]).sum() / den) if den > 0 else np.nan
            merge = bool(ov >= MERGE_OVERLAP_MIN and np.isfinite(r) and r >= MERGE_CORR_MIN)
            out[i].append({"j": j, "dist": float(d[j]), "overlap": ov, "r": r, "merge": merge})
            out[j].append({"j": i, "dist": float(d[j]), "overlap": ov, "r": r, "merge": merge})
    for lst in out:
        lst.sort(key=lambda e: e["dist"])
    return out


def percentile_ranks(values) -> np.ndarray:
    """Percentile (0..100) of each value within the set; nan stays nan."""
    from scipy.stats import rankdata
    v = np.asarray(values, np.float64)
    out = np.full(v.shape, np.nan)
    ok = np.isfinite(v)
    if ok.sum():
        out[ok] = 100.0 * rankdata(v[ok], method="average") / ok.sum()
    return out
