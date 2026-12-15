"""
synth.py -- a small synthetic session, written the way the headless run writes one.

For tests and for working on the window without real data.  It only ever writes
into the folder it is given (a temp directory in the tests).

The movie is   background + sum_k footprint_k * c_k(t) + pixel noise   as uint8,
with calcium-like events at known frames, so the right answers are known:
where each cell is, when it fires, and what its baseline fluorescence is.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.io as sio


def gaussian_footprint(d1, d2, r, c, sr=3.0, sc=4.0, peak=8.0):
    rr, cc = np.mgrid[0:d1, 0:d2]
    g = peak * np.exp(-(((rr - r) / sr) ** 2 + ((cc - c) / sc) ** 2) / 2.0)
    g[g < 0.02 * peak] = 0.0
    return g


def calcium_trace(T, onsets, amp=5.0, rise=2, decay=12.0):
    """Sum of events: linear rise over `rise` frames, exponential decay."""
    c = np.zeros(T)
    for o in onsets:
        for i in range(rise):
            if o + i < T:
                c[o + i] += amp * (i + 1) / rise
        t = np.arange(T - (o + rise))
        if t.size:
            c[o + rise:] += amp * np.exp(-(t + 1) / decay)
    return c


def make_session(root, name="AVG5x-TSeries-010126-syn1-100um-3z-000", d1=48, d2=72, T=600,
                 cells=None, auto_rejected=(), seed=0, write_tif=True, write_mat=False,
                 transpose_movie=False, trace_noise=0.3, pixel_noise=2.0, write_pnr=True):
    """
    Write a pending-layout session folder and return (session_dir, truth).

    cells: list of dicts {r, c, onsets, amp} plus optional footprint shape
    {sr, sc, peak} (default: four cells, two of them overlapping).
    transpose_movie=True writes every frame transposed (square
    frames only) -- the bug the orientation guard has to catch.
    truth: footprints (N, d1, d2), c (N, T) noise-free traces, C_raw (N, T),
    background (d1, d2), onsets (list), movie (T, d1, d2) uint8 as it should be read.
    """
    rng = np.random.default_rng(seed)
    if cells is None:
        cells = [
            {"r": 12, "c": 16, "onsets": [60, 180, 300, 420, 540], "amp": 5.0},
            {"r": 14, "c": 22, "onsets": [100, 250, 400], "amp": 4.0},      # overlaps cell 0
            {"r": 34, "c": 52, "onsets": [40, 45, 50, 330], "amp": 6.0},    # burst early
            {"r": 30, "c": 12, "onsets": [], "amp": 0.0},                   # silent
        ]
    if transpose_movie and d1 != d2:
        raise ValueError("transpose_movie needs a square frame")
    N = len(cells)
    fps = np.stack([gaussian_footprint(d1, d2, c["r"], c["c"], c.get("sr", 3.0),
                                       c.get("sc", 4.0), c.get("peak", 8.0)) for c in cells])
    c_true = np.stack([calcium_trace(T, c["onsets"], c["amp"]) for c in cells])
    C_raw = c_true + rng.normal(0, trace_noise, c_true.shape)
    rr, cc = np.mgrid[0:d1, 0:d2]
    background = 60.0 + 0.2 * rr + 0.1 * cc
    movie = background[None] + np.einsum("nij,nt->tij", fps, c_true)
    movie = movie + rng.normal(0, pixel_noise, movie.shape)
    movie = np.clip(np.round(movie), 0, 255).astype(np.uint8)

    sd = Path(root) / name
    sd.mkdir(parents=True, exist_ok=True)
    sio.savemat(str(sd / "spatial_footprints.mat"), {"spatial_footprints": fps})
    np.savetxt(sd / "C_raw.txt", C_raw, fmt="%.6g")
    np.savetxt(sd / "C.txt", c_true, fmt="%.6g")
    S = np.maximum(np.diff(c_true, axis=1, prepend=0.0), 0.0)
    np.savetxt(sd / "S.txt", S, fmt="%.6g")
    Cn = np.clip(0.3 + 0.6 * fps.sum(axis=0) / fps.max(), 0, 1)
    sio.savemat(str(sd / "Cn.mat"), {"Cn": Cn})
    pnr = None
    if write_pnr and d1 % 2 == 0 and d2 % 2 == 0:
        # as the headless run leaves it: half the frame in each direction.  The
        # row gradient makes a transposed or shifted read detectable.
        full = 2.0 + 20.0 * fps.sum(axis=0) / fps.max() + 0.01 * rr
        pnr = full.reshape(d1 // 2, 2, d2 // 2, 2).mean(axis=(1, 3))
        sio.savemat(str(sd / "pnr.mat"), {"pnr": pnr})
    np.savez(sd / "candidate_features.npz", feature_matrix=np.zeros((N, 13)),
             feature_names=np.array([f"f{i}" for i in range(13)]),
             auto_rejected=np.array(sorted(auto_rejected), dtype=np.int64),
             n_candidates=np.array([N], dtype=np.int64))

    on_disk = movie.transpose(0, 2, 1) if transpose_movie else movie
    if write_tif:
        import tifffile
        tifffile.imwrite(str(sd / f"{name}.tif"), np.ascontiguousarray(on_disk),
                         photometric="minisblack")
    if write_mat:
        import h5py
        with h5py.File(str(sd / f"{name}.mat"), "w") as h:
            # MATLAB writes Y as (d1, d2, T); h5py sees (T, d2, d1)
            h.create_dataset("Y", data=np.ascontiguousarray(on_disk.transpose(0, 2, 1)))
            h.create_dataset("Ysiz", data=np.array([[d1], [d2], [T]], dtype=np.float64))
    truth = {"footprints": fps, "c": c_true, "C_raw": C_raw, "background": background,
             "onsets": [c["onsets"] for c in cells], "movie": movie, "pnr": pnr}
    return sd, truth
