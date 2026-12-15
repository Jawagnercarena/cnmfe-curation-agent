"""Pre-flight 3: where does MATLAB find the engine's functions?

Usage: matlab_which_check.py <engine_root> <out_txt>

One short `matlab -batch` call.  It puts the engine root's folders on the path
with the same statements as CNMFe_final_save.m (lines 48-57 of the script plus
the review_engine folder the edited script adds), changes into the engine root
as run() does, and prints `which -all` for the names below.  The first hit of
each name is the one MATLAB would run.  The statement holds no percent sign.

Afterwards the script checks by pid that the MATLAB it started is gone and
that the set of MATLAB processes is the one from before.  It ends no process:
if MATLAB has not finished after WAIT_S seconds it says so and returns 3.
"""
import subprocess
import sys
import time
from pathlib import Path

import psutil

AGENT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(AGENT))
from local_config import MATLAB_EXE  # noqa: E402

NAMES = ["AcornReviewUI", "updateTemporal_endoscope", "updateSpatial_endoscope",
         "viewNeurons", "viewNeuronsVideo", "rebuild_movie_mat", "extract_DF_F",
         "Sources2D", "cnmfe_update_BG", "cnmfe_manual_merge", "CNMFe_final_save",
         "deconvolveCa", "cvx_begin"]
REQUIRED = ["AcornReviewUI", "updateTemporal_endoscope", "updateSpatial_endoscope",
            "viewNeurons", "rebuild_movie_mat", "extract_DF_F"]
WAIT_S = 600


def matlab_pids() -> dict:
    out = {}
    for p in psutil.process_iter(["pid", "name", "create_time"]):
        if (p.info["name"] or "").lower() in ("matlab.exe", "matlab"):
            out[p.info["pid"]] = p.info["create_time"]
    return out


def main(argv) -> int:
    root = Path(argv[0]).resolve()
    out = Path(argv[1]).resolve()
    q = str(root).replace("\\", "/")
    names = "{" + ",".join("'" + n + "'" for n in NAMES) + "}"
    stmt = " ".join([
        f"repo_root = '{q}';",
        "cd(repo_root);",
        "addpath(genpath(fullfile(repo_root, 'ca_source_extraction')));",
        "addpath(genpath(fullfile(repo_root, 'cnmfe_scripts')));",
        "cvx_dirs = strsplit(genpath(fullfile(repo_root, 'cvx')), pathsep);",
        "cvx_dirs = cvx_dirs(~cellfun(@isempty, cvx_dirs));",
        "addpath(strjoin(cvx_dirs(~endsWith(cvx_dirs, [filesep 'narginchk_'])), pathsep));",
        "clear cvx_dirs;",
        "addpath(genpath(fullfile(repo_root, 'deconvolveCa')));",
        "addpath(fullfile(repo_root, 'review_engine'));",
        "disp(['MATLABPID ' num2str(feature('getpid'))]);",
        "disp(['RELEASE ' version]);",
        f"names = {names};",
        "for i = 1:numel(names);",
        "w = which(names{i}, '-all');",
        "if isempty(w); disp(['WHICH ' names{i} ' 0 NOT_FOUND']); end;",
        "for j = 1:numel(w); disp(['WHICH ' names{i} ' ' num2str(j) ' ' w{j}]); end;",
        "end;",
        "disp('WHICH_DONE');",
        "exit(0);",
    ])
    if "%" in stmt:
        print("a percent sign in the -batch statement")
        return 2
    before = matlab_pids()
    t0 = time.time()
    proc = subprocess.Popen([MATLAB_EXE, "-batch", stmt], stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace")
    try:
        text, _ = proc.communicate(timeout=WAIT_S)
    except subprocess.TimeoutExpired:
        print(f"MATLAB (launcher pid {proc.pid}) has not finished after {WAIT_S} s; "
              f"nothing was ended. Look at it before doing anything else.")
        return 3
    took = time.time() - t0
    lines = text.splitlines()
    pid = None
    first = {}
    for ln in lines:
        parts = ln.split(" ", 3)
        if parts[0] == "MATLABPID":
            pid = int(parts[1])
        if parts[0] == "WHICH" and len(parts) == 4 and parts[1] not in first:
            first[parts[1]] = parts[3]
    time.sleep(3)
    after = matlab_pids()
    gone = pid is not None and not psutil.pid_exists(pid)
    new = sorted(set(after) - set(before))
    lost = sorted(set(before) - set(after))
    root_l = str(root).lower()
    report = [f"pre-flight 3, {time.strftime('%Y-%m-%d %H:%M:%S')}",
              f"engine root: {root}",
              f"MATLAB: {MATLAB_EXE}",
              f"launcher exit code {proc.returncode}, {took:.1f} s",
              "--- the statement given to -batch",
              stmt,
              "--- MATLAB output",
              text.rstrip(),
              "--- verdict (first hit of each name)"]
    n_bad = 0
    for n in NAMES:
        w = first.get(n, "NOT_FOUND")
        ok = w.lower().startswith(root_l)
        need = n in REQUIRED
        n_bad += 1 if (need and not ok) else 0
        report.append(f"{'required' if need else 'extra   '}  {n:28s} "
                      f"{'INSIDE ' if ok else 'OUTSIDE'}  {w}")
    report += ["--- MATLAB processes",
               f"before: {sorted(before)}",
               f"after:  {sorted(after)}",
               f"the MATLAB of this check was pid {pid}; gone: {gone}",
               f"new MATLAB pids after the check: {new}; pids that ended meanwhile: {lost}",
               f"RESULT: {'PASS' if (n_bad == 0 and gone and not new and proc.returncode == 0 and 'WHICH_DONE' in text) else 'FAIL'}"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(report) + "\n")
    print("\n".join(report[8:]))
    return 0 if report[-1].endswith("PASS") else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
