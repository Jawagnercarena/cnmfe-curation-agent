"""Copy a folder (or one file) to a NEW place and compare every file by SHA-256.

Usage: copy_verified.py <src> <dst> <manifest_tsv> [--dry-run]

Copy only.  The source is opened for reading.  The destination must not exist
and must lie under one of ALLOWED_ROOTS (the scratch folder of this job, or a
temp folder for the trial run); it is never a network path and never under the
data root.  Nothing is moved, renamed or removed anywhere.  After the copy
every file of the source and of the copy is read again and hashed; the
manifest gets one row per file (relative path, both sizes, both hashes, OK or
DIFF).  Exit code 0 only when the two sides hold the same names, sizes and
hashes.
"""
import hashlib
import os
import shutil
import sys
import time
from pathlib import Path

ALLOWED_ROOTS = [
    Path(r"C:\acorn_scratch\realpass_pnb106"),
    Path(os.environ.get("TEMP", r"C:\nonexistent_temp")) / "claude",
]
FORBIDDEN_ROOTS = [Path(r"D:\Julian_CNMFe"), Path(r"E:\D_Backup"), Path(r"X:\\")]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(8 * 1024 * 1024)
            if not block:
                break
            h.update(block)
    return h.hexdigest().upper()


def inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def files_of(root: Path) -> dict:
    """relative path -> absolute path, for every file under root (or root itself)."""
    if root.is_file():
        return {root.name: root}
    return {str(p.relative_to(root)): p for p in root.rglob("*") if p.is_file()}


def main(argv) -> int:
    args = [a for a in argv if not a.startswith("--")]
    dry = "--dry-run" in argv
    if len(args) != 3:
        print(__doc__)
        return 2
    src, dst, manifest = Path(args[0]), Path(args[1]), Path(args[2])
    if not src.exists():
        print(f"SOURCE MISSING: {src}")
        return 2
    if str(dst).startswith("\\\\"):
        print("REFUSED: the destination is a network path")
        return 2
    if any(inside(dst, r) for r in FORBIDDEN_ROOTS):
        print("REFUSED: the destination is under a protected root")
        return 2
    if not any(inside(dst, r) for r in ALLOWED_ROOTS):
        print(f"REFUSED: the destination is not under {[str(r) for r in ALLOWED_ROOTS]}")
        return 2
    if dst.exists():
        print(f"REFUSED: the destination exists already: {dst}")
        return 2
    if manifest.exists():
        print(f"REFUSED: the manifest exists already: {manifest}")
        return 2
    if inside(manifest, src) or inside(dst, src):
        print("REFUSED: destination or manifest inside the source")
        return 2

    src_files = files_of(src)
    total = sum(p.stat().st_size for p in src_files.values())
    print(f"source {src}: {len(src_files)} files, {total} bytes")
    if dry:
        print(f"DRY RUN: would copy to {dst} and write {manifest}; nothing written")
        return 0

    t0 = time.time()
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(src, "rb") as fin, open(dst, "xb") as fout:
            shutil.copyfileobj(fin, fout, 8 * 1024 * 1024)
        shutil.copystat(src, dst)
        dst_files = {src.name: dst}
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst, copy_function=shutil.copy2)   # fails if dst exists
        dst_files = files_of(dst)
    t_copy = time.time() - t0
    print(f"copied in {t_copy:.1f} s; hashing both sides ...")

    names = sorted(set(src_files) | set(dst_files), key=str.lower)
    n_bad = 0
    rows = []
    for name in names:
        a, b = src_files.get(name), dst_files.get(name)
        sa = a.stat().st_size if a else -1
        sb = b.stat().st_size if b else -1
        ha = sha256(a) if a else "MISSING"
        hb = sha256(b) if b else "MISSING"
        ok = (a is not None and b is not None and sa == sb and ha == hb)
        n_bad += 0 if ok else 1
        rows.append([name, str(sa), str(sb), ha, hb, "OK" if ok else "DIFF"])
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest, "x", encoding="utf-8", newline="\n") as fh:
        fh.write(f"# source: {src}\n# copy:   {dst}\n")
        fh.write(f"# made: {time.strftime('%Y-%m-%d %H:%M:%S')}  copy {t_copy:.1f} s  "
                 f"total {time.time() - t0:.1f} s\n")
        fh.write(f"# files: {len(names)}  bytes(source): {total}  differing: {n_bad}\n")
        fh.write("path\tsize_source\tsize_copy\tsha256_source\tsha256_copy\tresult\n")
        for row in rows:
            fh.write("\t".join(row) + "\n")
    print(f"{len(names)} files compared, {n_bad} differ; manifest {manifest}; "
          f"{time.time() - t0:.1f} s in all")
    return 0 if n_bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
