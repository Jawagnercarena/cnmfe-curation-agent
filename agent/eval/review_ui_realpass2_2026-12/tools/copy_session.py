"""Copy a session folder into a scratch root for a review-window pass.  COPY-ONLY:
nothing is moved, renamed or deleted, and the source is only read.

    copy_session.py <source session folder> <scratch root>

Writes
    <root>/session/<name>/          every file of the source except the ones below
    <root>/matlab_halfway/          the source's review_checkpoint.mat and
                                    merge_log_*.mat: the record of a MATLAB review in
                                    progress, kept as it is now, for the comparison
    <root>/setup/listing_before.tsv, listing_after.tsv, copy_manifest.tsv

The session copy leaves the checkpoint and the merge logs out, so the window
review starts from the beginning.  Refuses to run when <root>/session/<name> or
<root>/matlab_halfway exists, or when the source holds the files of a finished
or window review (labels.mat, .review_ui).  Every copied file is read back and
compared by size and SHA-256 with the source; the source listing is taken
before and after and must not change.
"""
import hashlib
import os
import shutil
import sys
from pathlib import Path

src, root = Path(sys.argv[1]), Path(sys.argv[2])
name = src.name
dst = root / "session" / name
half = root / "matlab_halfway"
setup = root / "setup"
for p in (dst, half):
    if p.exists():
        raise SystemExit(f"{p} exists; nothing copied")
for bad in ("labels.mat", ".review_ui"):
    if (src / bad).exists():
        raise SystemExit(f"the source holds {bad}; nothing copied")


def listing(folder):
    rows = []
    for dirpath, dirnames, filenames in os.walk(folder):
        dirnames.sort()
        rel_dir = Path(dirpath).relative_to(folder)
        for d in dirnames:
            st = (Path(dirpath) / d).stat()
            rows.append((str(rel_dir / d), "dir", 0, st.st_mtime_ns))
        for f in sorted(filenames):
            st = (Path(dirpath) / f).stat()
            rows.append((str(rel_dir / f), "file", st.st_size, st.st_mtime_ns))
    return rows


def write_rows(path, rows, head):
    path.write_text(head + "\n" + "\n".join("\t".join(str(v) for v in r) for r in rows) + "\n",
                    encoding="ascii", errors="replace")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def is_halfway(rel):
    n = Path(rel).name
    return len(Path(rel).parts) == 1 and (n == "review_checkpoint.mat"
                                          or (n.startswith("merge_log_") and n.endswith(".mat")))


setup.mkdir(parents=True, exist_ok=True)
before = listing(src)
write_rows(setup / "listing_before.tsv", before, "path\tkind\tsize\tmtime_ns")
if any(Path(r[0]).name == "review_checkpoint.mat.tmp" for r in before):
    raise SystemExit("a checkpoint is being written in the source right now; nothing copied")
dst.mkdir(parents=True)
half.mkdir()
manifest = []
for rel, kind, size, _mt in before:
    if kind == "dir":
        (dst / rel).mkdir(parents=True, exist_ok=True)
        continue
    target = (half if is_halfway(rel) else dst) / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / rel, target)
    h_src, h_dst = sha256(src / rel), sha256(target)
    ok = h_src == h_dst and target.stat().st_size == size
    manifest.append((rel, str(target.relative_to(root)), size, h_src, h_dst, "ok" if ok else "DIFFERENT"))
    print(f"  {'ok  ' if ok else 'DIFF'} {size:>14,d}  {rel} -> {target.relative_to(root)}", flush=True)
write_rows(setup / "copy_manifest.tsv", manifest, "source\tcopy\tsize\tsha256_source\tsha256_copy\tresult")
after = listing(src)
write_rows(setup / "listing_after.tsv", after, "path\tkind\tsize\tmtime_ns")
n_bad = sum(1 for m in manifest if m[-1] != "ok")
print(f"files copied {len(manifest)}, different {n_bad}; source listing unchanged: {before == after}")
sys.exit(0 if n_bad == 0 and before == after else 1)
