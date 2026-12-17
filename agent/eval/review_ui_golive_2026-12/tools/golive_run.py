"""Go-live check of the script edit: ONE scripted review with the MATLAB front
end (REVIEW_UI unset), from one of the two roots golive_setup.py built, on a
copy of the mini session in scratch.  One MATLAB at a time; waits until its
worker is gone.

    golive_run.py <scratch> <run name> <orig|edit> <spec name> <mini session folder>
                  [--from <earlier run name>]

Without --from the run starts on a fresh copy of the mini session's inputs;
with it, on a copy of the session folder an earlier run left (a stopped
review with its checkpoint, or a finished one).  The run folder is
<scratch>/runs/<run name>/<session name>/ and must not exist.

Prints what the run left: the outputs, the checkpoint, whether a .review_ui
folder or a 'ui:' line appeared (neither may, on this path), and a digest of
the session folder before and after (for the runs that must change nothing).
The review itself is run by review_engine/dev_tools/run_frontend.py.
"""
import hashlib
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
AGENT = REPO / "agent"
RUN_FRONTEND = REPO / "review_engine" / "dev_tools" / "run_frontend.py"


def matlab_pids():
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq MATLAB.exe", "/FO", "CSV", "/NH"],
                         capture_output=True, text=True).stdout
    return sorted(int(ln.split('","')[1]) for ln in out.splitlines() if ln.startswith('"MATLAB'))


def digest(folder: Path):
    """(number of files, one SHA-256 over every file's relative path, size and bytes)."""
    h = hashlib.sha256()
    n = 0
    for p in sorted(folder.rglob("*")):
        if p.is_file():
            n += 1
            h.update(str(p.relative_to(folder)).encode("utf-8"))
            h.update(str(p.stat().st_size).encode("ascii"))
            h.update(p.read_bytes())
    return n, h.hexdigest().upper()[:16]


def main(argv) -> int:
    args = [a for a in argv if a != "--from"]
    src_run = None
    if "--from" in argv:
        src_run = argv[argv.index("--from") + 1]
        args.remove(src_run)
    if len(args) != 5 or args[2] not in ("orig", "edit"):
        print(__doc__)
        return 2
    scratch, name, which, spec_name, mini = (Path(args[0]).resolve(), args[1], args[2], args[3],
                                             Path(args[4]).resolve())
    root = scratch / f"root_{which}"
    spec = scratch / "specs" / f"{spec_name}.json"
    doubles = scratch / "doubles"
    run_dir = scratch / "runs" / name
    sd = run_dir / mini.name
    for p in (root / "CNMFe_final_save.m", spec, doubles / "questdlg.m"):
        if not p.is_file():
            print(f"missing: {p}")
            return 2
    if run_dir.exists():
        print(f"{run_dir} exists; use a new run name")
        return 2
    if src_run:
        src = scratch / "runs" / src_run / mini.name
        if not src.is_dir():
            print(f"no such run folder: {src}")
            return 2
        shutil.copytree(src, sd)
        print(f"run {name}: root_{which}, spec {spec_name}, on a copy of what run {src_run} left")
    else:
        sd.mkdir(parents=True)
        for f in mini.iterdir():
            if f.is_file() and f.name != "mini_truth.mat":
                shutil.copy2(f, sd / f.name)
        print(f"run {name}: root_{which}, spec {spec_name}, on a fresh copy of {mini.name}")
    n0, h0 = digest(sd)
    before = matlab_pids()
    t0 = time.time()
    p = subprocess.run([sys.executable, str(RUN_FRONTEND), str(AGENT), str(sd), str(root),
                        str(doubles), str(spec), "4"], capture_output=True, text=True,
                       stdin=subprocess.DEVNULL, timeout=3300)
    print(p.stdout.rstrip())
    if p.stderr.strip():
        print("---- stderr ----")
        print(p.stderr[-2000:])
    left = []
    for _ in range(120):
        left = [q for q in matlab_pids() if q not in before]
        if not left:
            break
        time.sleep(1)
    n1, h1 = digest(sd)
    log = run_dir / "frontend.log"
    text = log.read_text(errors="replace").splitlines() if log.is_file() else []
    odd = [ln for ln in text if any(k in ln.lower() for k in
                                    ("was not split", "was not trimmed", "[warning]", "testdouble"))]
    meta = sd / "review_meta.txt"
    meta_text = meta.read_text(encoding="utf-8", errors="replace") if meta.is_file() else ""
    print("---- what the run left ----")
    print(f"run_frontend exit code {p.returncode}; {time.time() - t0:.0f} s; MATLAB left over: {left}")
    print(f"session folder: {n0} files, digest {h0} before; {n1} files, digest {h1} after; "
          f"unchanged: {(n0, h0) == (n1, h1)}")
    print(f"labels.mat: {(sd / 'labels.mat').is_file()}; neuron.mat: {(sd / 'neuron.mat').is_file()}; "
          f"review_checkpoint.mat: {(sd / 'review_checkpoint.mat').is_file()}; merge logs: "
          f"{len(list(sd.glob('merge_log_*.mat')))}")
    print(f".review_ui folder: {(sd / '.review_ui').exists()}; 'ui:' line in review_meta.txt: "
          f"{any(ln.startswith('ui:') for ln in meta_text.splitlines())}")
    print(f"log lines with 'was not split' / 'was not trimmed' / [WARNING] / TESTDOUBLE: {len(odd)}")
    for ln in odd[:12]:
        print("   " + ln.strip()[:200])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
