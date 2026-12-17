"""The replayed review with one added motion delete (replay_plus_one.py) against
the recorded review it replays.  Read-only on both session folders.

    compare_plus_one.py <agent dir> <recorded session folder> <replayed session folder> <id>

<id> is the engine id of the neuron the replay deleted.

1. The set the recorded review saved (its last Final Check) against the set
   the replay saved (its last Final Check): which ids are in one only, and
   for every id in both the footprint (cosine) and the traces (Pearson r of
   C_raw and of C) before and after the one update the added delete caused.
2. Where the deleted neuron's signal went: every neuron of the replay's set
   against the deleted neuron as it was shown when deleted (footprint cosine,
   r of C_raw), next to the same neuron's match in the recorded set.
3. labels.mat of the two: every candidate whose keep label or motion tag
   differs.
4. review_meta.txt of the two, side by side.
"""
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio

sys.path.insert(0, sys.argv[1])
from review_ui import protocol  # noqa: E402

old, new, target = Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
uo, un = old / ".review_ui", new / ".review_ui"
N = int(protocol.read_request(uo, 1)["n_review"])
num, _n, _note = protocol.candidate_numbers(old, N)
num = [int(v) for v in num]


def name(ident):
    return f"#{num[ident - 1]}" if 1 <= ident <= N else f"new neuron {ident}"


def last_final(ui):
    seqs = [s for s in protocol.list_requests(ui)
            if (protocol.read_request(ui, s) or {}).get("key") == "final_check"]
    return max(seqs)


def cos(a, b):
    den = np.sqrt(a.multiply(a).sum()) * np.sqrt(b.multiply(b).sum())
    return float(a.multiply(b).sum() / den) if den > 0 else float("nan")


def corr(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


so, sn = last_final(uo), last_final(un)
O, Nw = protocol.load_state(uo, so), protocol.load_state(un, sn)
io, inw = [int(i) for i in O["ids"]], [int(i) for i in Nw["ids"]]
print(f"recorded review: request {so}, {len(io)} neurons saved; replay: request {sn}, "
      f"{len(inw)} neurons saved")
print(f"ids only in the recorded set: {[name(i) + f' (id {i})' for i in io if i not in inw]}")
print(f"ids only in the replay's set: {[name(i) + f' (id {i})' for i in inw if i not in io]}")
print(f"order of the common ids unchanged: {[i for i in io if i in inw] == [i for i in inw if i in io]}")

print("\n1. every neuron in both sets, before and after the added delete's update")
rows = []
for k, ident in enumerate(inw):
    if ident not in io:
        continue
    j = io.index(ident)
    rows.append((ident, cos(Nw["A"][:, k], O["A"][:, j]), corr(Nw["C_raw"][k], O["C_raw"][j]),
                 corr(Nw["C"][k], O["C"][j]), float(Nw["sim"][k])))
fp = np.array([r[1] for r in rows])
tr = np.array([r[2] for r in rows])
tc = np.array([r[3] for r in rows])
print(f"   N = {len(rows)}")
for label, v in (("footprint cosine", fp), ("C_raw r", tr), ("C r", tc)):
    print(f"   {label:17s} min {np.nanmin(v):.4f}  5th pct {np.nanpercentile(v, 5):.4f}  "
          f"median {np.nanmedian(v):.4f}  NaN {int(np.isnan(v).sum())}")
print("   neurons with footprint cosine < 0.99 or C_raw r < 0.99 (id, number, footprint, C_raw r, "
      "C r, the engine's sim):")
low = [r for r in rows if not (r[1] >= 0.99 and r[2] >= 0.99)]
for r in sorted(low, key=lambda r: r[1]):
    print(f"     id {r[0]:4d} {name(r[0]):>6s}  {r[1]:.4f}  {r[2]:.4f}  {r[3]:.4f}  sim {r[4]:.3f}")
print(f"   ({len(low)} of {len(rows)})")

print(f"\n2. where the signal of the deleted {name(target)} (id {target}) went")
gone = {g["id"]: g for g in protocol.deleted_before(un, sn + 1)}
if target not in gone:
    print("   the replay's record does not list it as deleted")
else:
    g = gone[target]
    st = protocol.load_state(un, g["seq"])
    ids_then = [int(i) for i in st["ids"]]
    c_del = st["C_raw"][ids_then.index(target)]
    print(f"   deleted in request {g['seq']} ({g['view']} pass), as motion: {g['motion']}")
    best = []
    for k, ident in enumerate(inw):
        f_new = cos(Nw["A"][:, k], g["A"])
        t_new = corr(Nw["C_raw"][k], c_del)
        f_old = t_old = float("nan")
        if ident in io:
            j = io.index(ident)
            f_old, t_old = cos(O["A"][:, j], g["A"]), corr(O["C_raw"][j], c_del)
        best.append((f_new, ident, t_new, f_old, t_old))
    best.sort(reverse=True)
    print("   the five neurons of the replay's set closest to it (footprint cosine now / in the "
          "recorded set; C_raw r now / in the recorded set):")
    for f_new, ident, t_new, f_old, t_old in best[:5]:
        print(f"     id {ident:4d} {name(ident):>6s}  footprint {f_new:.3f} / {f_old:.3f}   "
              f"trace {t_new:.3f} / {t_old:.3f}")
    print(f"   neurons with a footprint match of 0.60 or more to it: "
          f"{sum(1 for b in best if b[0] >= 0.60)}")

print("\n3. labels.mat")
lo, ln = sio.loadmat(str(old / "labels.mat")), sio.loadmat(str(new / "labels.mat"))
ko, kn = lo["labels"].ravel().astype(int), ln["labels"].ravel().astype(int)
mo, mn = lo["motion_delete"].ravel().astype(int), ln["motion_delete"].ravel().astype(int)
print(f"   recorded: {ko.sum()} keep of {ko.size}, {mo.sum()} motion tags; replay: {kn.sum()} keep "
      f"of {kn.size}, {mn.sum()} motion tags")
changed = [i for i in range(min(ko.size, kn.size)) if ko[i] != kn[i] or mo[i] != mn[i]]
for i in changed:
    print(f"     id {i + 1:4d} {name(i + 1):>6s}  keep {ko[i]} -> {kn[i]}   motion {mo[i]} -> {mn[i]}")
print(f"   ({len(changed)} candidate(s) differ)")

print("\n4. review_meta.txt (recorded | replay)")


def meta(folder):
    out = {}
    for line in (folder / "review_meta.txt").read_text(encoding="utf-8", errors="replace").splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    return out


ma, mb = meta(old), meta(new)
for k in ma:
    if k == "machine":      # not printed: this output is kept as a record in a public repository
        continue
    flag = "" if ma[k] == mb.get(k) else "   <- differs"
    print(f"   {k:20s} {ma[k]:>22s} | {mb.get(k, '-'):>22s}{flag}")
