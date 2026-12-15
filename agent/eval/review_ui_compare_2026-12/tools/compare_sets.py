"""Compare neuron sets stage by stage, column against column.

Usage: compare_sets.py <out_txt> <title> [<label> <file A> <file B>] ...

A file is either a state file of the window path (state_NNNN.mat: A sparse
double, C / C_raw / S single, ids) or a snapshot the doubles saved on the
MATLAB path (pass_seqNNNN.mat, merge_seqNNNN.mat, merge_seqNNNN_after.mat: A
sparse double, C / C_raw / S double), or an export of a saved result
(export_run.m: A, C, C_raw, S double).  Read-only; the output file must not
exist.

Per pair: the two set sizes; and when they are equal, column against column,
  A      exact equality, largest absolute difference, footprint cosine
         (lowest, and how many columns are below 0.999 / below 0.60)
  C_raw  largest absolute difference, Pearson correlation of the two rows
         (lowest, and how many rows are below 0.999)
  C, S   largest absolute difference
Traces are compared in single precision when either side stores single (a
state file does), in double otherwise; the line says which.
"""
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
import scipy.sparse as sp


def load_set(path) -> dict:
    m = sio.loadmat(str(path))
    A = sp.csc_matrix(m["A"]).astype(np.float64)
    K = A.shape[1]
    out = {"A": A, "K": K, "single": False, "path": str(path)}
    for name in ("C", "C_raw", "S"):
        v = np.asarray(m[name])
        if v.dtype == np.float32:
            out["single"] = True
        if v.ndim != 2 or v.shape[0] != K:
            v = v.reshape(K, -1)
        out[name] = v
    out["ids"] = np.asarray(m["ids"]).ravel().astype(int) if "ids" in m else None
    return out


def cosines(A, B) -> np.ndarray:
    """Cosine of column j of A with column j of B (sparse, same shape)."""
    num = np.asarray(A.multiply(B).sum(axis=0)).ravel()
    na = np.sqrt(np.asarray(A.multiply(A).sum(axis=0)).ravel())
    nb = np.sqrt(np.asarray(B.multiply(B).sum(axis=0)).ravel())
    den = na * nb
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def row_corr(X, Y) -> np.ndarray:
    """Pearson correlation of row i of X with row i of Y."""
    X = np.asarray(X, np.float64)
    Y = np.asarray(Y, np.float64)
    X = X - X.mean(axis=1, keepdims=True)
    Y = Y - Y.mean(axis=1, keepdims=True)
    den = np.sqrt((X * X).sum(axis=1) * (Y * Y).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (X * Y).sum(axis=1) / den, np.nan)


def compare(a: dict, b: dict) -> dict:
    r = {"Ka": a["K"], "Kb": b["K"]}
    if a["K"] != b["K"] or a["A"].shape != b["A"].shape:
        return r
    single = a["single"] or b["single"]
    r["precision"] = "single" if single else "double"
    d = (a["A"] - b["A"])
    r["A_equal"] = d.nnz == 0 or float(abs(d).max()) == 0.0
    r["A_maxdiff"] = float(abs(d).max()) if d.nnz else 0.0
    r["A_maxval"] = float(abs(a["A"]).max())
    cos = cosines(a["A"], b["A"])
    r["cos"] = cos
    for name in ("C", "C_raw", "S"):
        x, y = a[name], b[name]
        if x.shape != y.shape:
            r[name + "_maxdiff"] = float("nan")
            continue
        if single:
            x, y = x.astype(np.float32), y.astype(np.float32)
        r[name + "_maxdiff"] = float(np.max(np.abs(x.astype(np.float64) - y.astype(np.float64)))) \
            if x.size else 0.0
        r[name + "_maxval"] = float(np.max(np.abs(x))) if x.size else 0.0
    r["r_raw"] = row_corr(a["C_raw"], b["C_raw"]) if a["C_raw"].shape == b["C_raw"].shape else None
    return r


def main(argv) -> int:
    if len(argv) < 5 or (len(argv) - 2) % 3:
        print(__doc__)
        return 2
    out = Path(argv[0]).resolve()
    if out.exists():
        print(f"REFUSED: {out} exists already")
        return 2
    lines = []

    def say(text=""):
        lines.append(text)
        print(text)

    say(argv[1])
    trip = argv[2:]
    for k in range(0, len(trip), 3):
        label, fa, fb = trip[k], Path(trip[k + 1]), Path(trip[k + 2])
        say("")
        say(f"== {label}")
        say(f"   A: {fa}")
        say(f"   B: {fb}")
        if not fa.is_file() or not fb.is_file():
            say(f"   MISSING: A exists {fa.is_file()}, B exists {fb.is_file()}")
            continue
        a, b = load_set(fa), load_set(fb)
        r = compare(a, b)
        if "cos" not in r:
            say(f"   set size {r['Ka']} vs {r['Kb']}: DIFFERENT SIZES, no column comparison")
            continue
        cos, rr = r["cos"], r["r_raw"]
        say(f"   set size {r['Ka']} vs {r['Kb']}; traces compared in {r['precision']} precision")
        say(f"   A: exactly equal {r['A_equal']}; max |diff| {r['A_maxdiff']:.3g} (max |value| "
            f"{r['A_maxval']:.3g}); footprint cosine lowest {np.nanmin(cos):.6f}; columns below "
            f"0.999: {int(np.sum(cos < 0.999))}, below 0.60: {int(np.sum(cos < 0.60))} of {cos.size}")
        say(f"   C_raw: max |diff| {r['C_raw_maxdiff']:.3g} (max |value| {r['C_raw_maxval']:.3g}); "
            f"trace correlation lowest {np.nanmin(rr):.6f}; rows below 0.999: "
            f"{int(np.sum(rr < 0.999))} of {rr.size}")
        say(f"   C: max |diff| {r['C_maxdiff']:.3g}; S: max |diff| {r['S_maxdiff']:.3g}")
        ids = a["ids"] if a["ids"] is not None else b["ids"]
        both = (a["ids"] is not None and b["ids"] is not None)
        if both:
            say(f"   ids of the two files equal: {bool(np.array_equal(a['ids'], b['ids']))}")
        low = [j for j in range(cos.size) if not (cos[j] >= 0.999) or not (rr[j] >= 0.999)]
        for j in low:
            who = f" (id {int(ids[j])})" if ids is not None else ""
            say(f"      column {j + 1}{who}: footprint cosine {cos[j]:.6f}, trace correlation {rr[j]:.6f}")
        ident = (r["A_equal"] and r["C_raw_maxdiff"] == 0 and r["C_maxdiff"] == 0
                 and r["S_maxdiff"] == 0)
        say(f"   IDENTICAL at this stage ({r['precision']} precision for the traces): {ident}")
    with open(out, "x", encoding="ascii", errors="replace", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
