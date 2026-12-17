"""Compare two manifests of the same folder, taken at two times.

Usage: compare_manifests.py <before_tsv> <after_tsv> <out_txt> [--skip PREFIX ...]

Reads tab-separated files with a header row that has the columns "path" (or
"rel") and "sha256" (in the copy manifest: "sha256_copy"); lines starting
with # are skipped.  Prints which files are unchanged, changed, gone and new.
Paths starting with a --skip prefix are counted but not listed one by one.
The output file must not exist.  Read-only on both inputs.
"""
import sys
from pathlib import Path


def load(path):
    rows = {}
    head = None
    for ln in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln or ln.startswith("#"):
            continue
        cells = ln.split("\t")
        if head is None:
            head = cells
            continue
        row = dict(zip(head, cells))
        if row.get("type", "F") != "F":
            continue
        name = row.get("path") or row.get("rel") or row.get("file")
        sha = row.get("sha256") or row.get("sha256_copy") or row.get("sha256_source") or ""
        rows[name] = (sha.upper(), row.get("size") or row.get("size_copy") or "")
    return rows, head


def main(argv) -> int:
    skips = []
    args = []
    it = iter(argv)
    for a in it:
        if a == "--skip":
            skips.append(next(it))
        else:
            args.append(a)
    if len(args) != 3:
        print(__doc__)
        return 2
    before, hb = load(args[0])
    after, ha = load(args[1])
    out = Path(args[2])
    if out.exists():
        print(f"REFUSED: {out} exists already")
        return 2
    lines = []

    def say(text=""):
        lines.append(text)
        print(text)

    say(f"before: {args[0]}  ({len(before)} files; columns {hb})")
    say(f"after:  {args[1]}  ({len(after)} files; columns {ha})")
    same = sorted(n for n in before if n in after and before[n][0] == after[n][0] and before[n][0])
    changed = sorted(n for n in before if n in after and before[n][0] != after[n][0])
    gone = sorted(n for n in before if n not in after)
    new = sorted(n for n in after if n not in before)
    nohash = sorted(n for n in before if n in after and not before[n][0])
    say(f"unchanged {len(same)}, changed {len(changed)}, gone {len(gone)}, new {len(new)}"
        + (f", no hash to compare {len(nohash)}" if nohash else ""))

    def listed(title, names, show):
        quiet = [n for n in names if any(n.startswith(s) for s in skips)]
        loud = [n for n in names if n not in quiet]
        say("")
        say(f"== {title}: {len(names)}" + (f" ({len(quiet)} under {skips}, not listed)" if quiet else ""))
        for n in loud:
            say("  " + show(n))

    listed("unchanged", same, lambda n: f"{n}  {before[n][1]} bytes")
    listed("changed", changed, lambda n: f"{n}  {before[n][1]} -> {after[n][1]} bytes")
    listed("gone", gone, lambda n: f"{n}  {before[n][1]} bytes")
    listed("new", new, lambda n: f"{n}  {after[n][1]} bytes")
    with open(out, "x", encoding="ascii", errors="replace", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
