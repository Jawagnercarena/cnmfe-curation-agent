"""A second fresh copy of a session's inputs, for a replay of a recorded window
review.  COPY-ONLY: nothing is moved, renamed or deleted, and the source is
only read.

    copy_inputs_again.py <source session folder> <scratch root> <copy_manifest.tsv>

<copy_manifest.tsv> is the manifest copy_session.py wrote for the FIRST copy
(the one the recorded review ran on).  Every file copied now must have the
SHA-256 that manifest gives for it, so the replay starts from the same bytes.

Writes
    <root>/session/<name>/      every file of the source, except anything under
                                a folder whose name starts with a dot (the
                                source's own side folders: .stale_..., and
                                .pre_ingest / .rereview if they ever exist)
    <root>/setup/listing_before.tsv, listing_after.tsv, copy_manifest.tsv

Refuses to run when <root>/session/<name> exists, or when the source holds the
files of a finished or running review (labels.mat, .review_ui,
review_checkpoint.mat, review_checkpoint.mat.tmp).  Every copied file is read
back and compared by size and SHA-256 with the source; the source listing is
taken before and after and must not change.

Exit code 0 only if every copy equals its source AND the first copy's
manifest, no file of that manifest is missing (the checkpoint and merge log it
lists as kept aside do not count), and the source listing did not change.
"""
import hashlib
import os
import shutil
import sys
from pathlib import Path

src, root, old_manifest = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
name = src.name
dst = root / "session" / name
setup = root / "setup"
if dst.exists():
    raise SystemExit(f"{dst} exists; nothing copied")
low = str(root.resolve()).lower()
if low.startswith("d:\\julian_cnmfe") or low.startswith("\\\\") or low.startswith("x:"):
    raise SystemExit("the scratch root is in a protected place; nothing copied")
for bad in ("labels.mat", ".review_ui", "review_checkpoint.mat", "review_checkpoint.mat.tmp"):
    if (src / bad).exists():
        raise SystemExit(f"the source holds {bad}; nothing copied")

# the first copy's manifest: source path -> (sha256, where it went)
first = {}
for ln in old_manifest.read_text(encoding="ascii", errors="replace").splitlines()[1:]:
    c = ln.split("\t")
    if len(c) >= 6:
        first[c[0]] = (c[3], c[1])


def hidden(rel):
    return any(part.startswith(".") for part in Path(rel).parts)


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


setup.mkdir(parents=True, exist_ok=True)
before = listing(src)
write_rows(setup / "listing_before.tsv", before, "path\tkind\tsize\tmtime_ns")
dst.mkdir(parents=True)
manifest = []
left_out = []
for rel, kind, size, _mt in before:
    if hidden(rel):
        left_out.append(rel)
        continue
    if kind == "dir":
        (dst / rel).mkdir(parents=True, exist_ok=True)
        continue
    target = dst / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / rel, target)
    h_src, h_dst = sha256(src / rel), sha256(target)
    ok = h_src == h_dst and target.stat().st_size == size
    as_first = "not in the first manifest" if rel not in first else \
        ("as the first copy" if first[rel][0] == h_src else "NOT AS THE FIRST COPY")
    manifest.append((rel, str(target.relative_to(root)), size, h_src, h_dst,
                     "ok" if ok else "DIFFERENT", as_first))
    print(f"  {'ok  ' if ok else 'DIFF'} {size:>14,d}  {rel}  [{as_first}]", flush=True)
write_rows(setup / "copy_manifest.tsv", manifest,
           "source\tcopy\tsize\tsha256_source\tsha256_copy\tresult\tagainst_first_manifest")
after = listing(src)
write_rows(setup / "listing_after.tsv", after, "path\tkind\tsize\tmtime_ns")
copied = {m[0] for m in manifest}
n_bad = sum(1 for m in manifest if m[5] != "ok")
n_not_first = sum(1 for m in manifest if m[6] != "as the first copy")
aside = sorted(r for r, (_h, where) in first.items() if where.startswith("matlab_halfway"))
missing = sorted(r for r in first if r not in copied and r not in aside)
print(f"files copied {len(manifest)}; different from the source {n_bad}; not as the first copy's "
      f"manifest {n_not_first}; in the first manifest but not copied now {len(missing)} {missing}")
print(f"kept aside in the first copy and not expected now: {aside}")
print(f"left out (under a dot folder of the source): {len(left_out)} {left_out}")
print(f"source listing unchanged: {before == after}")
sys.exit(0 if n_bad == 0 and n_not_first == 0 and not missing and before == after else 1)
