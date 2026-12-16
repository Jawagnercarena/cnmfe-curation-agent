"""
movie.py -- lazy frame access and the per-session display statistics.

The window never holds the movie.  Frames come from the session .tif by memory
map when it is there (central machine), else from the movie .mat through h5py
(a review bundle carries only that).  Both are opened read-only and returned as
(d1, d2) images in the package convention (see orient.py).

movie_mat.ensure / rebuild are deliberately NOT used here: a missing movie is
reported, never rebuilt, because the viewer writes nothing.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi

from . import _AGENT  # noqa: F401
import movie_mat as _mm
from . import orient
from .display import RAW_PCT

SMOOTH_SIGMA = 1.0      # px, the fixed smoothing of the dF view
DS = 8                  # downsampling of the whole-field disturbance measure


class Movie:
    """Read-only frame source, shape (T, d1, d2)."""

    def __init__(self, session_dir):
        session_dir = Path(session_dir)
        self._lock = threading.Lock()
        self._tif = None
        self._h5 = None
        self._Y = None
        tif = _mm.movie_tif(session_dir)
        mat = _mm.movie_mat(session_dir)
        if tif is not None:
            reader = _mm._TifFrames(tif)
            if len(reader.shape) != 3:
                reader.close()
                raise ValueError(f"{tif.name}: not a single-channel stack {reader.shape}")
            self._tif = reader
            self.source = "tif"
            self.path = tif
            self.T, self.d1, self.d2 = (int(v) for v in reader.shape)
            self.dtype = np.dtype(reader.dtype)
        elif mat.is_file():
            import h5py
            self._h5 = h5py.File(str(mat), "r")
            if "Y" not in self._h5:
                self._h5.close()
                raise ValueError(f"{mat.name}: no variable Y")
            self._Y = self._h5["Y"]
            self.source = "mat"
            self.path = mat
            self.T, self.d2, self.d1 = (int(v) for v in self._Y.shape)
            self.dtype = np.dtype(self._Y.dtype)
        else:
            raise FileNotFoundError(
                f"{session_dir.name}: neither {session_dir.name}.tif nor "
                f"{session_dir.name}.mat is in the folder (a finished session's movie "
                f".mat is pruned; the viewer does not rebuild it)")

    def frames(self, start: int, stop: int) -> np.ndarray:
        """Frames [start, stop) as a copy, shape (n, d1, d2)."""
        start = max(0, int(start))
        stop = min(self.T, int(stop))
        if stop <= start:
            return np.zeros((0, self.d1, self.d2), self.dtype)
        with self._lock:
            if self._tif is not None:
                return orient.tif_page_to_image(self._tif.frames(start, stop))
            return orient.h5_frames_to_images(self._Y[start:stop])

    def close(self):
        with self._lock:
            if self._tif is not None:
                self._tif.close()
                self._tif = None
            if self._h5 is not None:
                self._h5.close()
                self._h5 = None
                self._Y = None


class ClipCache:
    """Small LRU of loaded clips so stepping back and forth does not re-read."""

    def __init__(self, movie: Movie, max_items: int = 12):
        self.movie = movie
        self.max_items = max_items
        self._d: OrderedDict = OrderedDict()

    def get(self, start: int, stop: int) -> np.ndarray:
        key = (int(start), int(stop))
        if key in self._d:
            self._d.move_to_end(key)
            return self._d[key]
        fr = self.movie.frames(*key)
        self._d[key] = fr
        while len(self._d) > self.max_items:
            self._d.popitem(last=False)
        return fr


@dataclass
class MovieStats:
    lo: float                   # raw-view limits for the whole field
    hi: float
    baseline: np.ndarray        # (d1, d2) float32: smoothed per-pixel median
    noise: np.ndarray           # (d1, d2) float32: per-pixel noise of a smoothed frame
    mean_img: np.ndarray        # (d1, d2) float32
    max_img: np.ndarray         # (d1, d2) float32, over the sampled frames
    sample_idx: np.ndarray      # (n,) frame numbers of the sample
    sample: np.ndarray          # (n, d1, d2) native dtype
    std_img: np.ndarray = None  # (d1, d2) float32: standard deviation over the sampled frames


def compute_movie_stats(movie: Movie, n_pairs: int = 300, progress=None) -> MovieStats:
    """
    Sample n_pairs pairs of consecutive frames spread over the session.

    baseline  per-pixel median of the sample, smoothed like a displayed frame
    noise     SD of the smoothed difference of consecutive frames / sqrt(2).
              The SD, not the median absolute difference: on 8-bit movies that
              median comes in whole grey levels and is often zero.  The noise
              is of a SMOOTHED frame, so the dF view is in true noise units of
              what is drawn.  Floored at half the field median so dark borders
              cannot blow up.
    """
    T = movie.T
    if T < 2:
        raise ValueError("movie has fewer than 2 frames")
    starts = np.unique(np.linspace(0, T - 2, min(n_pairs, T - 1)).round().astype(np.int64))
    n = len(starts)
    sample = np.empty((2 * n, movie.d1, movie.d2), movie.dtype)
    idx = np.empty(2 * n, np.int64)
    acc = np.zeros((movie.d1, movie.d2), np.float64)
    s1 = np.zeros((movie.d1, movie.d2), np.float64)     # sum and sum of squares of the sample,
    s2 = np.zeros((movie.d1, movie.d2), np.float64)     # for the standard-deviation image
    for i, s in enumerate(starts):
        fr = movie.frames(int(s), int(s) + 2)
        sample[2 * i] = fr[0]
        sample[2 * i + 1] = fr[1]
        f64 = fr[:2].astype(np.float64)
        s1 += f64[0] + f64[1]
        s2 += f64[0] ** 2 + f64[1] ** 2
        idx[2 * i] = s
        idx[2 * i + 1] = s + 1
        d = ndi.gaussian_filter(fr[1].astype(np.float32) - fr[0].astype(np.float32),
                                SMOOTH_SIGMA, mode="nearest")
        acc += d.astype(np.float64) ** 2
        if progress is not None and (i % 50 == 0 or i == n - 1):
            progress(i + 1, n)
    noise = np.sqrt(acc / n / 2.0).astype(np.float32)
    med = float(np.median(noise))
    noise = np.maximum(noise, max(0.5 * med, 1e-3)).astype(np.float32)
    baseline = ndi.gaussian_filter(np.median(sample, axis=0).astype(np.float32),
                                   SMOOTH_SIGMA, mode="nearest")
    sub = sample[:, ::4, ::4]
    lo, hi = (float(v) for v in np.percentile(sub, RAW_PCT))
    if hi <= lo:
        hi = lo + 1.0
    mean = s1 / (2 * n)
    std_img = np.sqrt(np.clip(s2 / (2 * n) - mean ** 2, 0.0, None)).astype(np.float32)
    return MovieStats(lo=lo, hi=hi, baseline=baseline, noise=noise,
                      mean_img=sample.mean(axis=0, dtype=np.float64).astype(np.float32),
                      max_img=sample.max(axis=0).astype(np.float32),
                      sample_idx=idx, sample=sample, std_img=std_img)


def to_noise_units(frames: np.ndarray, baseline: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """(frame - baseline) / noise after the fixed smoothing.  frames (n, h, w) or
    (h, w); baseline / noise are the matching crops of MovieStats."""
    f = np.asarray(frames, np.float32)
    if f.ndim == 2:
        return (ndi.gaussian_filter(f, SMOOTH_SIGMA, mode="nearest") - baseline) / noise
    out = ndi.gaussian_filter(f, (0, SMOOTH_SIGMA, SMOOTH_SIGMA), mode="nearest")
    return (out - baseline[None]) / noise[None]


def box_limits(sample: np.ndarray, box, pct=RAW_PCT):
    """Fixed raw limits for one window (r0, r1, c0, c1) from the sampled frames."""
    r0, r1, c0, c1 = box
    lo, hi = (float(v) for v in np.percentile(sample[:, r0:r1, c0:c1], pct))
    if hi <= lo:
        hi = lo + 1.0
    return lo, hi


def whole_field_disturbance(movie: Movie, mean_img: np.ndarray, chunk: int = 256,
                            progress=None, stop=None) -> np.ndarray | None:
    """
    Per frame: 1 - Pearson r between the frame and the session mean image, both
    block-averaged DS x DS.  A frame in which the whole field shifts or blurs
    scores high.  Reads the whole movie once, in order.  Returns None if `stop`
    (a threading.Event) is set part way.
    """
    d1 = (movie.d1 // DS) * DS
    d2 = (movie.d2 // DS) * DS

    def ds(a):
        a = a[..., :d1, :d2]
        return a.reshape(a.shape[:-2] + (d1 // DS, DS, d2 // DS, DS)).mean(axis=(-3, -1))

    ref = ds(mean_img.astype(np.float32)).ravel()
    ref = ref - ref.mean()
    ref_n = float(np.sqrt((ref * ref).sum())) or 1.0
    out = np.zeros(movie.T, np.float32)
    for s in range(0, movie.T, chunk):
        if stop is not None and stop.is_set():
            return None
        e = min(s + chunk, movie.T)
        fr = ds(movie.frames(s, e).astype(np.float32)).reshape(e - s, -1)
        fr = fr - fr.mean(axis=1, keepdims=True)
        den = np.sqrt((fr * fr).sum(axis=1)) * ref_n
        den[den == 0] = 1.0
        out[s:e] = 1.0 - (fr @ ref) / den
        if progress is not None:
            progress(e, movie.T)
    return out
