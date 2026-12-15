"""List every file and folder under FOLDER (name, size, modification time).

Usage: list_folder.py <folder> <out_tsv> [--sha256]

Read-only on <folder>: files are opened only with --sha256, and then for
reading.  The output file must not lie inside <folder> and must not exist.
Columns: type (F / D), relative path, size in bytes, mtime in ns, mtime as
local ISO time, and with --sha256 the SHA-256 of each file.
"""
import hashlib
import sys
import time
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(8 * 1024 * 1024)
            if not block:
                break
            h.update(block)
    return h.hexdigest().upper()


def main(argv) -> int:
    args = [a for a in argv if not a.startswith("--")]
    with_hash = "--sha256" in argv
    if len(args) != 2:
        print(__doc__)
        return 2
    folder = Path(args[0]).resolve()
    out = Path(args[1]).resolve()
    if not folder.is_dir():
        print(f"NOT A FOLDER: {folder}")
        return 2
    if out == folder or folder in out.parents:
        print("REFUSED: the output file must not be inside the listed folder")
        return 2
    if out.exists():
        print(f"REFUSED: {out} exists already")
        return 2
    rows = []
    n_files = n_dirs = total = 0
    for p in sorted(folder.rglob("*"), key=lambda q: str(q.relative_to(folder)).lower()):
        rel = str(p.relative_to(folder))
        st = p.stat()
        iso = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))
        if p.is_dir():
            n_dirs += 1
            rows.append(["D", rel, "", str(st.st_mtime_ns), iso] + ([""] if with_hash else []))
        else:
            n_files += 1
            total += st.st_size
            row = ["F", rel, str(st.st_size), str(st.st_mtime_ns), iso]
            if with_hash:
                row.append(sha256(p))
            rows.append(row)
    head = ["type", "path", "size", "mtime_ns", "mtime_local"] + (["sha256"] if with_hash else [])
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="utf-8", newline="\n") as fh:
        fh.write(f"# folder: {folder}\n")
        fh.write(f"# listed: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        fh.write(f"# files: {n_files}  folders: {n_dirs}  bytes: {total}\n")
        fh.write("\t".join(head) + "\n")
        for row in rows:
            fh.write("\t".join(row) + "\n")
    print(f"{folder}: {n_files} files, {n_dirs} folders, {total} bytes -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
