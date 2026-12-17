"""Pre-flight of the full-size comparison (handoff step 4), items 1, 2, 4, 5.

Usage: preflight.py <out_txt> [git] [w0] [real] [movie] [memory]

With no part named, all five run.  Read-only everywhere; the output file must
not exist.

  git     `git status --short` shows exactly the four modified tracked files;
          `git diff --stat` on the MATLAB sources is empty; branch and HEAD;
          the SHA-256 of the eight code files and of the live script
  w0      every file of W0's session folder equals
          scratch_session_manifest_after_probe.tsv (name, size, SHA-256), and
          W0's engine root still holds the edited script and class it ran
  real    the real folder on D: equals real_session_listing_after_probe.tsv
          (name, size, modification time) and holds no labels.mat,
          review_checkpoint.mat, .review_ui or review_assigned.txt
  movie   the SHA-256 of the movie .mat on D: (the file the MATLAB video
          viewer loads) equals the one in copy_manifest_session.tsv
  memory  free physical memory (gate 170 GB), other MATLAB processes, the two
          watcher logs' last lines
"""
import hashlib
import subprocess
import sys
import time
from pathlib import Path

import psutil

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
REAL_LOGS = REPO / "agent" / "eval" / "review_ui_realpass_2026-12" / "logs"
SESSION = "AVG5x-TSeries-091526-pnb106-235um-4z-000"
W0 = Path(r"C:\acorn_scratch\realpass_pnb106\session") / SESSION
W0_ROOT = Path(r"C:\acorn_scratch\realpass_pnb106\engine_root")
REAL = Path(r"D:\Julian_CNMFe\vCA1\Block_Valence") / SESSION
GB = 1024.0 ** 3
MODIFIED = ["agent/config/animal_params.json", "agent/config/param_overrides.json",
            "agent/eval/cohort5_2026-09/LOG.md", "docs/HANDOFF_2026-11-20_3ODOR_STAGING.md"]
HASHES = {"agent/review_ui/review_app.py": "F6DFC71AAED33443",
          "agent/review_ui/protocol.py": "9067478BCFB230FC",
          "agent/review_ui/scripted.py": "A8C1E0252D3F8017",
          "agent/review_ui/model.py": "7A6B0D91FCDF321E",
          "agent/review_ui/app.py": "8006FE1E65F93DC5",
          "agent/review_ui/fake_engine.py": "6E6DA8823208ECD4",
          "review_engine/AcornReviewUI.m": "9236B383E8FDA055",
          "review_engine/CNMFe_final_save_review_ui.diff": "D920CB934236C898",
          "CNMFe_final_save.m": "DB2039FD8BC2816E"}
W0_ROOT_HASHES = {"CNMFe_final_save.m": "2A028EF6DBEE59E7",
                  "review_engine/AcornReviewUI.m": "9236B383E8FDA055"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(8 * 1024 * 1024)
            if not block:
                break
            h.update(block)
    return h.hexdigest().upper()


def load_tsv(path: Path) -> list:
    rows, head = [], None
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln or ln.startswith("#"):
            continue
        cells = ln.split("\t")
        if head is None:
            head = cells
            continue
        rows.append(dict(zip(head, cells)))
    return rows


def main(argv) -> int:
    if not argv:
        print(__doc__)
        return 2
    out = Path(argv[0]).resolve()
    parts = argv[1:] or ["git", "w0", "real", "movie", "memory"]
    if out.exists():
        print(f"REFUSED: {out} exists already")
        return 2
    lines = []
    fails = []

    def say(text=""):
        lines.append(text)
        print(text, flush=True)

    def verdict(name, ok):
        say(f"RESULT {name}: {'PASS' if ok else 'FAIL'}")
        if not ok:
            fails.append(name)

    say(f"pre-flight {time.strftime('%Y-%m-%d %H:%M:%S')}; parts {parts}")

    if "git" in parts:
        say("")
        say("== 1. repo")

        def git(*a):
            return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True,
                                  encoding="utf-8", errors="replace").stdout
        status = git("status", "--short").splitlines()
        mod = sorted(ln[3:].strip() for ln in status if not ln.startswith("??"))
        branch = git("branch", "--show-current").strip()
        head = git("rev-parse", "--short", "HEAD").strip()
        say(f"branch {branch}, HEAD {head}")
        say(f"tracked files changed: {mod}")
        stat = git("diff", "--stat", "--", "CNMFe_final_save.m", "ca_source_extraction",
                   "cnmfe_scripts", "deconvolveCa").strip()
        say(f"git diff --stat on the MATLAB sources: {'empty' if not stat else stat}")
        ok = mod == sorted(MODIFIED) and not stat and head == "5519583" \
            and branch == "valence-pnb99-mincorr060-2026-12-08"
        for rel, want in HASHES.items():
            got = sha256(REPO / rel)
            same = got.startswith(want)
            ok = ok and same
            say(f"  {rel}: {got[:16]} {'=' if same else '!= required ' + want}")
        verdict("1 repo", ok)

    if "w0" in parts:
        say("")
        say("== 2a. W0 untouched")
        ref = {r["path"]: r for r in load_tsv(REAL_LOGS / "scratch_session_manifest_after_probe.tsv")
               if r.get("type") == "F"}
        now_files = {str(p.relative_to(W0)): p for p in W0.rglob("*") if p.is_file()}
        gone = sorted(set(ref) - set(now_files))
        new = sorted(set(now_files) - set(ref))
        changed = []
        t0 = time.time()
        for name in sorted(set(ref) & set(now_files)):
            p = now_files[name]
            if str(p.stat().st_size) != ref[name]["size"] or sha256(p) != ref[name]["sha256"].upper():
                changed.append(name)
        say(f"W0 session folder {W0}")
        say(f"files in the manifest {len(ref)}, now {len(now_files)}; gone {gone}; new {new}; "
            f"changed (size or SHA-256) {changed}; hashed in {time.time() - t0:.0f} s")
        ok = not gone and not new and not changed
        for rel, want in W0_ROOT_HASHES.items():
            got = sha256(W0_ROOT / rel)
            same = got.startswith(want)
            ok = ok and same
            say(f"  W0 engine root {rel}: {got[:16]} {'=' if same else '!= required ' + want}")
        verdict("2a W0", ok)

    if "real" in parts:
        say("")
        say("== 2b. the real session folder on D:")
        ref_rows = load_tsv(REAL_LOGS / "real_session_listing_after_probe.tsv")
        ref = {r["path"]: r for r in ref_rows if r.get("type") == "F"}
        ref_dirs = sorted(r["path"] for r in ref_rows if r.get("type") == "D")
        now_files = {str(p.relative_to(REAL)): p for p in REAL.rglob("*") if p.is_file()}
        now_dirs = sorted(str(p.relative_to(REAL)) for p in REAL.rglob("*") if p.is_dir())
        gone = sorted(set(ref) - set(now_files))
        new = sorted(set(now_files) - set(ref))
        changed = [n for n in sorted(set(ref) & set(now_files))
                   if str(now_files[n].stat().st_size) != ref[n]["size"]
                   or str(now_files[n].stat().st_mtime_ns) != ref[n]["mtime_ns"]]
        total = sum(p.stat().st_size for p in now_files.values())
        say(f"{REAL}")
        say(f"files in the listing {len(ref)}, now {len(now_files)} ({total} bytes); gone {gone}; "
            f"new {new}; size or modification time changed {changed}; folders {now_dirs} "
            f"(listing {ref_dirs})")
        marks = [n for n in ("labels.mat", "review_checkpoint.mat", ".review_ui",
                             "review_assigned.txt", "review_meta.txt") if (REAL / n).exists()]
        say(f"review marks present in the real folder: {marks or 'none'}")
        verdict("2b real folder", not gone and not new and not changed and not marks
                and now_dirs == ref_dirs)

    if "movie" in parts:
        say("")
        say("== 4. the movie the MATLAB video viewer loads")
        ref = {r["path"]: r for r in load_tsv(REAL_LOGS / "copy_manifest_session.tsv")}
        name = SESSION + ".mat"
        t0 = time.time()
        got = sha256(REAL / name)
        want = ref[name]["sha256_source"].upper()
        say(f"{REAL / name}: SHA-256 {got[:16]}..., manifest {want[:16]}...; "
            f"{(REAL / name).stat().st_size} bytes; read in {time.time() - t0:.0f} s")
        verdict("4 movie", got == want)

    if "memory" in parts:
        say("")
        say("== 5. memory and other jobs")
        vm = psutil.virtual_memory()
        free = vm.available / GB
        say(f"free physical memory {free:.1f} GB of {vm.total / GB:.1f} GB (gate 170 GB)")
        heavy = 0
        for p in psutil.process_iter(["pid", "name", "create_time", "memory_info"]):
            nm = (p.info["name"] or "").lower()
            if nm.startswith("matlab") or nm in ("python.exe", "pythonw.exe"):
                mi = p.info["memory_info"]
                ws = mi.rss / GB if mi else float("nan")
                pr = getattr(mi, "private", 0) / GB if mi else float("nan")
                if nm.startswith("matlab") or ws > 1.0:
                    started = time.strftime("%m-%d %H:%M", time.localtime(p.info["create_time"]))
                    say(f"  pid {p.info['pid']} {p.info['name']} started {started}: working set "
                        f"{ws:.1f} GB, private {pr:.1f} GB")
                    if nm.startswith("matlab") and pr > 10:
                        heavy += 1
        say(f"MATLAB processes above 10 GB private bytes: {heavy} (allowed: at most 1)")
        for name in ("watcher.log", "watcher_vCA1.log"):
            p = REPO / "agent" / "logs" / name
            try:
                tail = p.read_text(encoding="utf-8", errors="replace").splitlines()[-3:]
                age = (time.time() - p.stat().st_mtime) / 60
                say(f"  {name} (last written {age:.0f} min ago):")
                for ln in tail:
                    say(f"      {ln[:160]}")
            except OSError as exc:
                say(f"  {name}: not readable ({exc})")
        verdict("5 memory", free >= 170 and heavy <= 1)

    say("")
    say("ALL PASS" if not fails else f"FAILED: {fails}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="ascii", errors="replace", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
