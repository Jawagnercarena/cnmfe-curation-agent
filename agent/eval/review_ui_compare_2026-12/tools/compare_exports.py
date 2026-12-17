"""Compare the saved results of two review runs, neuron by neuron.

Usage: compare_exports.py <label> <export A.mat> <export B.mat> <dir A> <dir B>
                          <W0 session folder> <out_txt>

  export A / B   plain-array exports of the two results (export_run.m)
  dir A / B      the two result folders (for the six text files and the
                 review_meta.txt)
  W0 session     the folder that holds W0's record; only used to name columns
                 and candidates as the window did (ids of the last checkpoint,
                 candidate numbers)

Read-only; the output file must not exist.

Prints, column against column of the saved set: footprint cosine and C_raw
correlation (lowest of each, and every neuron below 0.999); the largest
absolute difference of A, C, C_raw, S, C_df; whether labels and motion_delete
are equal and, if not, at which candidates; whether the six text files are
byte-identical; the merge logs (the set before each merge and which columns
were merged away).  The last lines give the facts the grade is made from.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
AGENT = HERE.parents[2]
sys.path.insert(0, str(AGENT))
sys.path.insert(0, str(HERE))
from compare_sets import cosines, row_corr  # noqa: E402
from review_ui.protocol import candidate_numbers  # noqa: E402

TXT = ["A.txt", "C.txt", "C_raw.txt", "S.txt", "C_df.txt", "Cnn.txt"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(8 * 1024 * 1024)
            if not block:
                break
            h.update(block)
    return h.hexdigest().upper()


def load_export(path) -> dict:
    m = sio.loadmat(str(path))
    out = {"A": sp.csc_matrix(m["A"]).astype(np.float64)}
    K = out["A"].shape[1]
    for name in ("C", "C_raw", "S", "C_df"):
        v = np.asarray(m[name], np.float64)
        out[name] = v.reshape(K, -1) if (v.ndim != 2 or v.shape[0] != K) else v
    out["labels"] = np.asarray(m["labels"]).ravel().astype(int)
    out["motion"] = np.asarray(m["motion_delete"]).ravel().astype(int)
    out["K"] = K
    n = int(np.asarray(m["n_merge_logs"]).ravel()[0])
    out["merges"] = []
    for i in range(1, n + 1):
        out["merges"].append({"A": sp.csc_matrix(m[f"merge{i}_A"]).astype(np.float64),
                              "C_raw": np.asarray(m[f"merge{i}_C_raw"], np.float64),
                              "ind_del": np.asarray(m[f"merge{i}_ind_del"]).ravel().astype(int),
                              "name": str(np.asarray(m[f"merge{i}_name"]).ravel()[0])})
    return out


def maxdiff(x, y) -> float:
    if sp.issparse(x):
        d = abs(x - y)
        return float(d.max()) if d.nnz else 0.0
    return float(np.max(np.abs(x - y))) if x.size else 0.0


def main(argv) -> int:
    if len(argv) != 7:
        print(__doc__)
        return 2
    label = argv[0]
    ea, eb, da, db, w0, out = (Path(a).resolve() for a in argv[1:])
    if out.exists():
        print(f"REFUSED: {out} exists already")
        return 2
    lines = []

    def say(text=""):
        lines.append(text)
        print(text)

    a, b = load_export(ea), load_export(eb)
    say(f"=== {label} ===")
    say(f"  A: {da}")
    say(f"  B: {db}")

    # names of columns and candidates, from W0's record
    ui = w0 / ".review_ui"
    last = sio.loadmat(str(ui / "ids_stage_7.mat"))
    final_ids = np.asarray(last["ids"]).ravel().astype(int).tolist()
    number_of_id, n_cand, _ = candidate_numbers(w0, a["labels"].size)
    number_of_id = np.asarray(number_of_id).astype(int)

    def num(i):
        i = int(i)
        return int(number_of_id[i - 1]) if i <= number_of_id.size else n_cand + (i - number_of_id.size)

    def col_name(j):
        if j < len(final_ids):
            return f"column {j + 1} (W0: id {final_ids[j]}, #{num(final_ids[j])})"
        return f"column {j + 1}"

    say(f"final neurons: {a['K']} vs {b['K']}")
    same_k = a["K"] == b["K"]
    facts = {"same_K": same_k}
    if same_k:
        say("largest absolute difference (largest absolute value in A's result):")
        all_zero = True
        for name in ("A", "C", "C_raw", "S", "C_df"):
            x, y = a[name], b[name]
            if x.shape != y.shape:
                say(f"  {name:6s} shapes differ: {x.shape} vs {y.shape}")
                all_zero = False
                continue
            dmax = maxdiff(x, y)
            vmax = float(abs(x).max())
            all_zero = all_zero and dmax == 0.0
            say(f"  {name:6s} max |diff| {dmax:.3g} (max |value| {vmax:.3g})")
        facts["arrays_zero"] = all_zero
        cos = cosines(a["A"], b["A"])
        rr = row_corr(a["C_raw"], b["C_raw"])
        rc = row_corr(a["C"], b["C"])
        say(f"per saved neuron, column against column (N = {cos.size}):")
        say(f"  footprint cosine: lowest {np.nanmin(cos):.6f} at {col_name(int(np.nanargmin(cos)))}; "
            f"below 0.999: {int(np.sum(cos < 0.999))}")
        say(f"  C_raw correlation: lowest {np.nanmin(rr):.6f} at {col_name(int(np.nanargmin(rr)))}; "
            f"below 0.999: {int(np.sum(rr < 0.999))}")
        say(f"  C (denoised) correlation: lowest {np.nanmin(rc):.6f}; below 0.999: "
            f"{int(np.sum(rc < 0.999))}")
        low = [j for j in range(cos.size) if not (cos[j] >= 0.999) or not (rr[j] >= 0.999)]
        say(f"  neurons with footprint cosine or C_raw correlation below 0.999: {len(low)}")
        for j in low:
            say(f"    {col_name(j)}: footprint cosine {cos[j]:.6f}, C_raw correlation {rr[j]:.6f}, "
                f"pixels {int(a['A'][:, j].count_nonzero())} vs {int(b['A'][:, j].count_nonzero())}")
        say("  all neurons:")
        for j in range(cos.size):
            say(f"    {col_name(j):38s} cosine {cos[j]:.6f}  C_raw r {rr[j]:.6f}  "
                f"px {int(a['A'][:, j].count_nonzero()):5d} / {int(b['A'][:, j].count_nonzero()):5d}")
        facts["min_cos"] = float(np.nanmin(cos))
        facts["min_r"] = float(np.nanmin(rr))
        facts["n_low"] = len(low)
    else:
        na = np.sqrt(np.asarray(a["A"].multiply(a["A"]).sum(axis=0)).ravel()) + 1e-12
        nb = np.sqrt(np.asarray(b["A"].multiply(b["A"]).sum(axis=0)).ravel()) + 1e-12
        S = np.asarray((a["A"].T @ b["A"]).todense()) / na[:, None] / nb[None, :]
        say("different set sizes: best footprint match of each neuron of A in B")
        for j in range(a["K"]):
            k = int(np.argmax(S[j]))
            say(f"    A column {j + 1} -> B column {k + 1}, cosine {S[j, k]:.4f}")

    # labels
    lab_eq = bool(np.array_equal(a["labels"], b["labels"]))
    mot_eq = bool(np.array_equal(a["motion"], b["motion"]))
    say(f"labels: equal {lab_eq} (keep {int(a['labels'].sum())} vs {int(b['labels'].sum())} of "
        f"{a['labels'].size}); motion_delete: equal {mot_eq} ({int(a['motion'].sum())} vs "
        f"{int(b['motion'].sum())})")
    if a["labels"].size == b["labels"].size:
        for i in np.flatnonzero(a["labels"] != b["labels"]):
            say(f"    label differs at candidate id {i + 1} (#{num(i + 1)}): {a['labels'][i]} vs "
                f"{b['labels'][i]}")
        for i in np.flatnonzero(a["motion"] != b["motion"]):
            say(f"    motion_delete differs at candidate id {i + 1} (#{num(i + 1)}): "
                f"{a['motion'][i]} vs {b['motion'][i]}")
    facts["labels_equal"] = lab_eq
    facts["motion_equal"] = mot_eq

    # text files
    txt_same = 0
    for name in TXT:
        fa, fb = da / name, db / name
        same = fa.is_file() and fb.is_file() and fa.stat().st_size == fb.stat().st_size \
            and sha256(fa) == sha256(fb)
        txt_same += int(same)
        say(f"{name}: byte-identical {same} ({fa.stat().st_size if fa.is_file() else 'missing'} vs "
            f"{fb.stat().st_size if fb.is_file() else 'missing'} bytes)")
    facts["txt_identical"] = txt_same

    # merge logs
    say(f"merge logs: {len(a['merges'])} vs {len(b['merges'])}")
    merges_equal = len(a["merges"]) == len(b["merges"])
    for i, (ma, mb) in enumerate(zip(a["merges"], b["merges"]), 1):
        same_shape = ma["A"].shape == mb["A"].shape
        if not same_shape:
            say(f"  log {i} ({ma['name']} | {mb['name']}): set sizes before the merge differ: "
                f"{ma['A'].shape[1]} vs {mb['A'].shape[1]}")
            merges_equal = False
            continue
        dA = maxdiff(ma["A"], mb["A"])
        dC = maxdiff(ma["C_raw"], mb["C_raw"])
        ind_eq = bool(np.array_equal(ma["ind_del"], mb["ind_del"]))
        cos = cosines(ma["A"], mb["A"])
        rr = row_corr(ma["C_raw"], mb["C_raw"])
        merges_equal = merges_equal and ind_eq and dA == 0 and dC == 0
        say(f"  log {i} ({ma['name']} | {mb['name']}): ind_del equal {ind_eq} "
            f"({int(ma['ind_del'].sum())} merged away of {ma['ind_del'].size}); set before the "
            f"merge: A max |diff| {dA:.3g}, lowest cosine {np.nanmin(cos):.6f}; C_raw max |diff| "
            f"{dC:.3g}, lowest correlation {np.nanmin(rr):.6f}")
    facts["merge_logs_equal"] = merges_equal

    for d, tag in ((da, "A"), (db, "B")):
        try:
            meta = (d / "review_meta.txt").read_text(encoding="utf-8", errors="replace").strip()
            # without the machine field: this log is kept as a record in a public repository
            say(f"review_meta.txt {tag}: " + " | ".join(
                ln for ln in meta.splitlines() if ln.split(":", 1)[0].strip() != "machine"))
        except OSError:
            say(f"review_meta.txt {tag}: not readable")

    identical = bool(same_k and facts.get("arrays_zero") and lab_eq and mot_eq and txt_same == len(TXT))
    say("")
    say(f"FACTS for the grade: same final set size {same_k}; A, C, C_raw, S, C_df max |diff| all 0: "
        f"{facts.get('arrays_zero')}; labels equal {lab_eq}; motion_delete equal {mot_eq}; text "
        f"files byte-identical {txt_same} of {len(TXT)}; merge logs equal {merges_equal}")
    if same_k:
        say(f"                     lowest footprint cosine {facts['min_cos']:.6f}; lowest C_raw "
            f"correlation {facts['min_r']:.6f}; neurons below 0.999: {facts['n_low']} of {a['K']}")
    say(f"IDENTICAL by the brief's definition: {identical}")
    with open(out, "x", encoding="ascii", errors="replace", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
