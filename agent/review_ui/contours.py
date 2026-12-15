"""
contours.py -- the outline the reviewers already know, computed in Python.

Port of Sources2D.get_contours(0.8) (ca_source_extraction/@Sources2D/
Sources2D.m:923-956): 3 x 3 median filter (zero padded, as medfilt2), then the
level above which the footprint holds 80% of its energy.  Computed on the
footprint's bounding box only, and once per footprint -- the MATLAB viewer
recomputed every contour on every keypress.

Not ported: the 3-point median the MATLAB code runs over the contour
coordinates afterwards (cosmetic).

Coordinates are (row, col), 0-based, in full-frame pixels.
"""
from __future__ import annotations

import numpy as np
import scipy.ndimage as ndi

PAD = 3


def energy_level(filtered: np.ndarray, thr: float = 0.8) -> float:
    """The value v such that pixels above v hold `thr` of the summed squares."""
    v = np.sort(np.asarray(filtered, np.float64).ravel() ** 2)
    cs = np.cumsum(v)
    if cs.size == 0 or cs[-1] <= 0:
        return 0.0
    ff = int(np.searchsorted(cs, (1.0 - thr) * cs[-1], side="right"))
    ff = min(ff, v.size - 1)
    return float(np.sqrt(v[ff]))


def footprint_contour(fp: np.ndarray, thr: float = 0.8):
    """Longest closed contour of one (d1, d2) footprint as an (M, 2) array of
    (row, col), or None for an empty / degenerate footprint."""
    from skimage import measure

    fp = np.asarray(fp)
    rr, cc = np.nonzero(fp > 0)
    if rr.size == 0:
        return None
    r0, r1 = max(int(rr.min()) - PAD, 0), min(int(rr.max()) + PAD + 1, fp.shape[0])
    c0, c1 = max(int(cc.min()) - PAD, 0), min(int(cc.max()) + PAD + 1, fp.shape[1])
    crop = np.pad(np.asarray(fp[r0:r1, c0:c1], np.float64), PAD, mode="constant")
    filt = ndi.median_filter(crop, size=3, mode="constant", cval=0.0)
    level = energy_level(filt, thr)
    if level <= 0:
        pos = filt[filt > 0]
        if pos.size == 0:
            return None
        level = float(pos.min()) * 0.5
    cons = measure.find_contours(filt, level)
    if not cons:
        return None
    con = max(cons, key=len)
    out = con.copy()
    out[:, 0] += r0 - PAD
    out[:, 1] += c0 - PAD
    return out


def contains(con, row: float, col: float) -> bool:
    """True when the point lies inside the closed contour -- the test the MATLAB
    video viewer runs on a click (inpolygon on get_contours(0.8))."""
    if con is None or len(con) < 3:
        return False
    if not (con[:, 0].min() <= row <= con[:, 0].max()
            and con[:, 1].min() <= col <= con[:, 1].max()):
        return False
    from skimage.measure import points_in_poly
    return bool(points_in_poly(np.array([[row, col]], np.float64), con)[0])


def interior_pixels(con, shape) -> np.ndarray:
    """Flat (row-major) indices of the pixels inside a closed contour on a
    frame of the given (d1, d2); empty for no contour."""
    if con is None or len(con) < 3:
        return np.zeros(0, np.int64)
    from skimage.draw import polygon
    rr, cc = polygon(con[:, 0], con[:, 1], shape)
    return np.unique(rr.astype(np.int64) * int(shape[1]) + cc.astype(np.int64))


def polygon_mask(rows, cols, shape) -> np.ndarray:
    """Boolean (d1, d2) mask of the pixels whose centre lies inside the closed
    polygon through the given (row, col) points -- an outline drawn by hand."""
    from skimage.draw import polygon
    mask = np.zeros(shape, bool)
    rows, cols = np.asarray(rows, np.float64), np.asarray(cols, np.float64)
    if rows.size >= 3:
        rr, cc = polygon(rows, cols, shape)
        mask[rr, cc] = True
    return mask


def all_contours(footprints: np.ndarray, thr: float = 0.8) -> list:
    """One contour (or None) per footprint of an (N, d1, d2) stack."""
    return [footprint_contour(fp, thr) for fp in footprints]
