"""Build the code side of the scratch folder of the full-size comparison.

Usage: build_scratch.py <scratch root> <logs folder>

  <scratch root>\\engine_orig\\   CNMFe_final_save.m, ca_source_extraction,
                                cnmfe_scripts, cvx, deconvolveCa: copied from
                                this checkout and compared file by file
                                (SHA-256, copy_verified.py); then exactly ONE
                                file of the copy is replaced,
                                cnmfe_scripts\\cnmfe_manual_merge.m, by the
                                merge double
  <scratch root>\\doubles\\       input.m, imfreehand.m, questdlg.m,
                                acorn_double_stop.m, written from the .m.txt
                                files kept in the repo (questdlg from
                                review_engine/dev_tools, unchanged)
  <scratch root>\\mtools\\        compare_runs.m, compare_merge_logs.m (copies
                                of review_engine/dev_tools) and this job's own
                                MATLAB helpers (tools/*.m.txt that are not
                                doubles)

Nothing in the repo is written except the manifests in <logs folder>.  The
scratch root must lie under C:\\acorn_scratch\\compare_pnb106 (or a temp folder
for a trial); engine_orig, doubles and mtools must not exist yet.
"""
import hashlib
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE))
import copy_verified  # noqa: E402

SCRIPT_SHA_PREFIX = "DB2039FD8BC2816E"
FOLDERS = ["ca_source_extraction", "cnmfe_scripts", "cvx", "deconvolveCa"]
DOUBLES = {"input.m": HERE / "double_input.m.txt",
           "imfreehand.m": HERE / "double_imfreehand.m.txt",
           "acorn_double_stop.m": HERE / "double_acorn_double_stop.m.txt",
           "questdlg.m": REPO / "review_engine" / "dev_tools" / "double_questdlg.m.txt"}
MERGE_DOUBLE = HERE / "double_cnmfe_manual_merge.m.txt"
MTOOLS = {"compare_runs.m": REPO / "review_engine" / "dev_tools" / "compare_runs.m",
          "compare_merge_logs.m": REPO / "review_engine" / "dev_tools" / "compare_merge_logs.m",
          "export_run.m": HERE / "export_run.m.txt"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def main(argv) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    root = Path(argv[0]).resolve()
    logs = Path(argv[1]).resolve()
    if not any(copy_verified.inside(root, r) for r in copy_verified.ALLOWED_ROOTS):
        print(f"REFUSED: {root} is not under {[str(r) for r in copy_verified.ALLOWED_ROOTS]}")
        return 2
    eng, dbl, mt = root / "engine_orig", root / "doubles", root / "mtools"
    for p in (eng, dbl, mt):
        if p.exists():
            print(f"REFUSED: {p} exists already")
            return 2
    live = REPO / "CNMFe_final_save.m"
    h = sha(live)
    print(f"live CNMFe_final_save.m SHA-256 {h}")
    if not h.startswith(SCRIPT_SHA_PREFIX):
        print(f"REFUSED: the live script does not hash {SCRIPT_SHA_PREFIX}...")
        return 1
    for name, src in list(DOUBLES.items()) + [("merge double", MERGE_DOUBLE)] + list(MTOOLS.items()):
        if not src.is_file():
            print(f"REFUSED: {src} missing")
            return 2

    bad = 0
    bad += copy_verified.main([str(live), str(eng / "CNMFe_final_save.m"),
                               str(logs / "copy_manifest_engine_script.tsv")])
    for f in FOLDERS:
        bad += copy_verified.main([str(REPO / f), str(eng / f),
                                   str(logs / f"copy_manifest_engine_{f}.tsv")])
    if bad:
        print("a copy did not verify; stopping before the merge double is put in")
        return 1
    if not sha(eng / "CNMFe_final_save.m").startswith(SCRIPT_SHA_PREFIX):
        print("the copied script does not hash as required")
        return 1

    target = eng / "cnmfe_scripts" / "cnmfe_manual_merge.m"
    before = sha(target)
    shutil.copyfile(MERGE_DOUBLE, target)          # the one file of the COPY that is replaced
    print(f"replaced in the copy: {target}")
    print(f"   SHA-256 before {before[:16]} (= the repo's: {before == sha(REPO / 'cnmfe_scripts' / 'cnmfe_manual_merge.m')}), "
          f"after {sha(target)[:16]} (= the merge double: {sha(target) == sha(MERGE_DOUBLE)})")

    dbl.mkdir(parents=True)
    for name, src in DOUBLES.items():
        shutil.copyfile(src, dbl / name)
        print(f"double {name}: from {src.relative_to(REPO)}  SHA-256 {sha(dbl / name)[:16]}")
    mt.mkdir(parents=True)
    for name, src in MTOOLS.items():
        shutil.copyfile(src, mt / name)
        print(f"mtool {name}: from {src.relative_to(REPO)}  SHA-256 {sha(mt / name)[:16]}")

    # the copy against the repo once more, file by file: exactly one difference
    n = diff = 0
    differing = []
    for f in FOLDERS:
        for p in (REPO / f).rglob("*"):
            if p.is_file():
                n += 1
                c = eng / f / p.relative_to(REPO / f)
                if not c.is_file() or sha(c) != sha(p):
                    diff += 1
                    differing.append(str(c.relative_to(eng)))
    extra = [str(p.relative_to(eng)) for f in FOLDERS for p in (eng / f).rglob("*")
             if p.is_file() and not (REPO / f / p.relative_to(eng / f)).is_file()]
    print(f"engine_orig against the repo: {n} files, {diff} differ: {differing}; "
          f"files only in the copy: {extra}")
    ok = diff == 1 and differing == [str(Path("cnmfe_scripts") / "cnmfe_manual_merge.m")] and not extra
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
