"""Build the engine copy for a review-window pass, from this checkout, and check it.
COPY-ONLY: the repo is only read; nothing is moved or deleted.

    build_engine_root.py <repo> <engine_root>

engine_root must not exist.  Copies ca_source_extraction, cnmfe_scripts, cvx,
deconvolveCa and review_engine/AcornReviewUI.m, builds the edited
CNMFe_final_save.m with review_engine/dev_tools/make_edited_script.py (its diff
goes to <engine_root>/script_edit.diff), then compares every copied file with
the repo byte for byte and prints the SHA-256 of the edited script, the class
and the diff next to the repo's diff.
"""
import filecmp
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

repo, root = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
if root.exists():
    raise SystemExit(f"{root} exists; nothing built")
LIBS = ("ca_source_extraction", "cnmfe_scripts", "cvx", "deconvolveCa")
root.mkdir(parents=True)
for lib in LIBS:
    shutil.copytree(repo / lib, root / lib, ignore=shutil.ignore_patterns("__pycache__"))
(root / "review_engine").mkdir()
shutil.copy2(repo / "review_engine" / "AcornReviewUI.m", root / "review_engine" / "AcornReviewUI.m")
r = subprocess.run([sys.executable, str(repo / "review_engine" / "dev_tools" / "make_edited_script.py"),
                    str(repo), str(root), str(root / "script_edit.diff")],
                   capture_output=True, text=True)
print(r.stdout.strip(), r.stderr.strip())
if r.returncode != 0:
    raise SystemExit(f"make_edited_script.py failed (exit {r.returncode})")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest().upper()[:16]


n_files = n_diff = 0
for lib in LIBS:
    for f in sorted((repo / lib).rglob("*")):
        if f.is_file() and "__pycache__" not in f.parts:
            n_files += 1
            if not filecmp.cmp(f, root / f.relative_to(repo), shallow=False):
                n_diff += 1
                print("DIFFERENT:", f.relative_to(repo))
cls_same = filecmp.cmp(repo / "review_engine" / "AcornReviewUI.m",
                       root / "review_engine" / "AcornReviewUI.m", shallow=False)
diff_same = (root / "script_edit.diff").read_bytes() == \
    (repo / "review_engine" / "CNMFe_final_save_review_ui.diff").read_bytes()
print(f"library files compared {n_files}, different {n_diff}; class identical {cls_same}")
print(f"live script      {sha(repo / 'CNMFe_final_save.m')}")
print(f"edited script    {sha(root / 'CNMFe_final_save.m')}")
print(f"class            {sha(root / 'review_engine' / 'AcornReviewUI.m')}")
print(f"diff written     {sha(root / 'script_edit.diff')}  equal to the repo's diff: {diff_same}")
sys.exit(0 if n_diff == 0 and cls_same and diff_same else 1)
