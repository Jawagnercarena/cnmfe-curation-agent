"""
session_files.py -- load a session folder for the viewer without MATLAB.

Read-only: nothing here writes, and nothing here opens the server.

Two layouts exist on disk:
  pending  the headless outputs.  spatial_footprints.mat, C_raw.txt, C.txt and
           S.txt hold ALL N candidates; candidate_features.npz says which were
           auto-rejected.  The review set is the rest, in ascending order --
           the same order as the columns of review_neuron.mat and the rows of
           labels.mat.
  final    a reviewed session.  The same files hold the kept cells only.

review_neuron.mat itself holds a MATLAB class object that Python cannot read,
which is why the pending layout is rebuilt from the plain files.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.io as sio
import scipy.sparse as sp

from . import _AGENT  # noqa: F401
import features


@dataclass
class SessionData:
    session_dir: Path
    name: str
    layout: str                 # 'pending' or 'final'
    d1: int
    d2: int
    T: int
    footprints: np.ndarray      # (K, d1, d2) float32, the set being viewed
    C_raw: np.ndarray           # (K, T) float32
    C: np.ndarray               # (K, T) float32
    S: np.ndarray               # (K, T) float32
    Cn: np.ndarray | None       # (d1, d2)
    cand_no: np.ndarray         # (K,) number shown on screen
    rows: np.ndarray            # (K,) row of each viewed cell in the files
    n_files: int                # rows in the files (N for pending)
    n_auto: int                 # auto-rejected candidates (pending layout)
    A_all: sp.csr_matrix        # (n_files, d1*d2) every component in the files
    C_raw_all: np.ndarray       # (n_files, T) float32
    notes: list = field(default_factory=list)
    pnr: np.ndarray | None = None   # (d1, d2) peak-to-noise image, see _load_pnr
    pnr_factor: int = 1             # the file holds 1/pnr_factor of the frame's resolution
    # set only for a neuron set that comes from the MATLAB engine (protocol.py)
    ids: np.ndarray | None = None       # (K,) engine id of each neuron
    sim: np.ndarray | None = None       # (K,) footprint similarity to the neuron the id came from
    is_new: np.ndarray | None = None    # (K,) True = not traceable to a review candidate

    @property
    def K(self) -> int:
        return int(self.footprints.shape[0])


def _load_pnr(session_dir: Path, d1: int, d2: int, notes: list):
    """pnr.mat as a (d1, d2) image, or (None, 1).

    The headless run computes Cn and pnr on the spatially downsampled movie
    (ssub = 2), resizes Cn to the full frame before saving it and saves pnr as
    it is (CNMFe_Biane_headless.m:238, 296-297).  So pnr.mat is usually half the
    frame in each direction.  Each of its pixels is repeated here to fill the
    frame: no interpolation, nothing invented between the measured values."""
    f = session_dir / "pnr.mat"
    if not f.is_file():
        return None, 1
    try:
        pnr = np.asarray(sio.loadmat(str(f))["pnr"], dtype=np.float32)
    except Exception as exc:
        notes.append(f"pnr.mat could not be read ({type(exc).__name__}); peak-to-noise not shown")
        return None, 1
    if pnr.ndim != 2 or 0 in pnr.shape:
        notes.append(f"pnr.mat holds a {pnr.shape} array; peak-to-noise not shown")
        return None, 1
    p1, p2 = pnr.shape
    if d1 % p1 or d2 % p2 or d1 // p1 != d2 // p2:
        notes.append(f"pnr.mat is {pnr.shape}, not a whole fraction of the {(d1, d2)} "
                     f"frame; peak-to-noise not shown")
        return None, 1
    k = d1 // p1
    if k > 1:
        pnr = np.repeat(np.repeat(pnr, k, axis=0), k, axis=1)
    return np.ascontiguousarray(pnr), int(k)


def load_cn_pnr(session_dir, d1: int, d2: int):
    """(Cn, pnr, pnr_factor, notes) for a frame of d1 x d2: the two images the
    window shows beside the footprint, each None when missing or of another size."""
    session_dir = Path(session_dir)
    notes: list = []
    Cn = features.load_cn(session_dir)
    if Cn is not None and Cn.shape != (d1, d2):
        notes.append(f"Cn.mat is {Cn.shape}, the frame is {(d1, d2)}; Cn not shown")
        Cn = None
    pnr, factor = _load_pnr(session_dir, d1, d2, notes)
    return (None if Cn is None else np.asarray(Cn, np.float32)), pnr, factor, notes


def _load_txt(path: Path) -> np.ndarray:
    return np.loadtxt(str(path), ndmin=2, dtype=np.float32)


def review_rows(n_candidates: int, auto_rejected) -> np.ndarray:
    """Rows of the review set among all candidates: everything not
    auto-rejected, ascending.  Same reconstruction as
    train_classifier.load_prospective_session and rereview.review_rows."""
    auto = set(int(i) for i in np.asarray(auto_rejected).ravel())
    return np.array([i for i in range(int(n_candidates)) if i not in auto], dtype=np.int64)


def load_session(session_dir) -> SessionData:
    session_dir = Path(session_dir)
    if not session_dir.is_dir():
        raise FileNotFoundError(f"not a folder: {session_dir}")
    notes: list[str] = []
    for needed in ("C_raw.txt", "C.txt", "S.txt"):
        if not (session_dir / needed).is_file():
            raise FileNotFoundError(f"{session_dir.name}: {needed} is missing")

    fp_all = np.asarray(features.load_spatial(session_dir), dtype=np.float32)
    if fp_all.ndim != 3:
        raise ValueError(f"{session_dir.name}: footprints are {fp_all.ndim}-D, expected (N, d1, d2)")
    n_files, d1, d2 = (int(v) for v in fp_all.shape)

    C_raw_all = _load_txt(session_dir / "C_raw.txt")
    C_all = _load_txt(session_dir / "C.txt")
    S_all = _load_txt(session_dir / "S.txt")
    for nm, arr in (("C_raw.txt", C_raw_all), ("C.txt", C_all), ("S.txt", S_all)):
        if arr.shape[0] != n_files:
            raise ValueError(f"{session_dir.name}: {nm} has {arr.shape[0]} rows but the "
                             f"footprints have {n_files}")
    T = int(C_raw_all.shape[1])
    if C_all.shape[1] != T or S_all.shape[1] != T:
        raise ValueError(f"{session_dir.name}: C_raw / C / S disagree on the frame count")

    Cn = features.load_cn(session_dir)
    if Cn is not None and Cn.shape != (d1, d2):
        notes.append(f"Cn.mat is {Cn.shape}, footprints are {(d1, d2)}; Cn not shown")
        Cn = None

    pnr, pnr_factor = _load_pnr(session_dir, d1, d2, notes)

    n_auto = 0
    layout = "final"
    rows = np.arange(n_files, dtype=np.int64)
    npz_path = session_dir / "candidate_features.npz"
    if npz_path.is_file():
        with np.load(str(npz_path), allow_pickle=False) as z:
            n_cand = (int(np.asarray(z["n_candidates"]).ravel()[0])
                      if "n_candidates" in z.files else int(len(z["feature_matrix"])))
            auto = (np.asarray(z["auto_rejected"]).ravel()
                    if "auto_rejected" in z.files else np.zeros(0, np.int64))
        if n_cand == n_files:
            layout = "pending"
            rows = review_rows(n_cand, auto)
            n_auto = n_files - len(rows)
        else:
            notes.append(f"files hold {n_files} cells, candidate_features.npz lists "
                         f"{n_cand} candidates: reading this as a reviewed session "
                         f"(kept cells only)")
    else:
        notes.append("no candidate_features.npz: showing every cell in the files")
    reviewed = (session_dir / "labels.mat").is_file() or (session_dir / "ROIs.jpg").is_file()
    if layout == "pending" and reviewed:
        notes.append("labels.mat / ROIs.jpg exist but the files still hold every "
                     "candidate; shown as pending")

    # number shown on screen: the all-candidate number (npz row + 1), which is
    # what review_report.pdf and review_summary.txt use
    cand_no = rows + 1

    flat = fp_all.reshape(n_files, d1 * d2)
    A_all = sp.csr_matrix(flat)
    footprints = np.ascontiguousarray(fp_all[rows])
    del fp_all, flat

    return SessionData(
        session_dir=session_dir, name=session_dir.name, layout=layout,
        d1=d1, d2=d2, T=T,
        footprints=footprints,
        C_raw=np.ascontiguousarray(C_raw_all[rows]),
        C=np.ascontiguousarray(C_all[rows]),
        S=np.ascontiguousarray(S_all[rows]),
        Cn=None if Cn is None else np.asarray(Cn, dtype=np.float32),
        cand_no=cand_no, rows=rows, n_files=n_files, n_auto=n_auto,
        A_all=A_all, C_raw_all=C_raw_all, notes=notes, pnr=pnr, pnr_factor=pnr_factor)
