"""
orient.py -- the only place where MATLAB pixel order meets numpy images.

Convention for the whole review_ui package: an image is a numpy array of shape
(d1, d2) = (rows, cols), laid out like MATLAB's Y(:, :, t) and like a page of
the session .tif, and drawn with origin='upper'.  Nothing outside this module
reshapes a MATLAB column or transposes a movie frame.

Why a module for this: a square 512 x 512 frame hides a transpose from every
shape check, and this repo has shipped that bug before (see
features.fcols_to_images).  check_orientation() is the runtime guard: where a
cell brightens in the movie has to be where its footprint is.
"""
from __future__ import annotations

import numpy as np

from . import _AGENT  # noqa: F401  (puts agent/ on sys.path)
import features


def tif_page_to_image(page) -> np.ndarray:
    """A tif page already is an image in the package convention."""
    return np.asarray(page)


def h5_frame_to_image(frame) -> np.ndarray:
    """One frame of the movie .mat as h5py returns it (d2, d1) -> (d1, d2)."""
    return np.asarray(frame).T


def h5_frames_to_images(frames) -> np.ndarray:
    """(n, d2, d1) from h5py -> (n, d1, d2)."""
    return np.asarray(frames).transpose(0, 2, 1)


def fcols_to_images(A, d1: int, d2: int) -> np.ndarray:
    """(pixels, N) MATLAB columns (neuron.A, A.txt) -> (N, d1, d2) images."""
    return features.fcols_to_images(A, d1, d2)


def images_to_fcols(imgs) -> np.ndarray:
    """(N, d1, d2) images -> (pixels, N) MATLAB column-major columns."""
    imgs = np.asarray(imgs)
    if imgs.ndim == 2:
        imgs = imgs[None]
    n, d1, d2 = imgs.shape
    return np.ascontiguousarray(imgs.transpose(0, 2, 1).reshape(n, d1 * d2).T)


def mask_to_matlab_index(mask) -> np.ndarray:
    """Boolean (d1, d2) mask -> sorted 1-based column-major linear indices."""
    return np.flatnonzero(np.asarray(mask, bool).flatten(order="F")) + 1


def matlab_index_to_mask(idx, d1: int, d2: int) -> np.ndarray:
    """1-based column-major linear indices -> boolean (d1, d2) mask."""
    flat = np.zeros(d1 * d2, bool)
    idx = np.asarray(idx, np.int64).ravel()
    if idx.size:
        if idx.min() < 1 or idx.max() > d1 * d2:
            raise ValueError(f"index outside 1..{d1 * d2}")
        flat[idx - 1] = True
    return flat.reshape((d1, d2), order="F")


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64) - a.mean()
    b = b.astype(np.float64) - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else float("nan")


def orientation_evidence(event_img: np.ndarray, footprint: np.ndarray):
    """
    (r, r_transposed): Pearson r of a full-frame event image with a footprint,
    and with the footprint transposed, over the pixels either footprint covers.
    r_transposed is nan for a non-square frame (a transpose cannot fit there).
    """
    event_img = np.asarray(event_img)
    footprint = np.asarray(footprint)
    if event_img.shape != footprint.shape:
        raise ValueError(f"shape mismatch {event_img.shape} vs {footprint.shape}")
    square = footprint.shape[0] == footprint.shape[1]
    sel = footprint > 0
    if square:
        sel = sel | (footprint.T > 0)
    if sel.sum() < 5:
        return float("nan"), float("nan")
    r = _pearson(event_img[sel], footprint[sel])
    r_t = _pearson(event_img[sel], footprint.T[sel]) if square else float("nan")
    return r, r_t


def check_orientation(pairs, margin: float = 0.15, min_pairs: int = 3) -> dict:
    """
    pairs: iterable of (event_img, footprint), both full frame.
    ok is True when the event images sit on the footprints clearly better than
    on their transposes, False when the transpose fits as well or better, and
    None when there is too little to tell (fewer than min_pairs usable pairs).
    """
    rs, rts = [], []
    for ev, fp in pairs:
        r, rt = orientation_evidence(ev, fp)
        if np.isfinite(r):
            rs.append(r)
            rts.append(rt)
    n = len(rs)
    out = {"n": n, "r_median": float("nan"), "r_transposed_median": float("nan"),
           "ok": None}
    if n < min_pairs:
        out["detail"] = f"only {n} usable cell(s); orientation not checked"
        return out
    r_med = float(np.median(rs))
    out["r_median"] = r_med
    finite_t = [v for v in rts if np.isfinite(v)]
    if not finite_t:
        out["ok"] = bool(r_med > 0.1)
        out["detail"] = (f"non-square frame; median r {r_med:.2f} over {n} cells")
        return out
    rt_med = float(np.median(finite_t))
    out["r_transposed_median"] = rt_med
    out["ok"] = bool(r_med > 0.1 and r_med - rt_med >= margin)
    out["detail"] = (f"median r {r_med:.2f} on the footprint vs {rt_med:.2f} on its "
                     f"transpose, {n} cells")
    return out
