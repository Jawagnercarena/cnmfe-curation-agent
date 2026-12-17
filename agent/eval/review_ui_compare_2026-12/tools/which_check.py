"""Pre-flight 3: where does MATLAB find the doubles and the engine's functions?

Usage: which_check.py <engine_orig> <doubles dir> <out_txt>

One short `matlab -batch` call that builds the path as a MATLAB-path run does:
addpath(<doubles>) first (the launch statement), then the script's own path
statements (CNMFe_final_save.m lines 48-57) from inside the engine root, where
run() puts the working folder.  It prints `which -all` for the names below; the
first hit of a name is the one MATLAB runs.  The statement holds no percent
sign.

Required: input, questdlg, imfreehand and acorn_double_stop first in the
doubles folder; cnmfe_manual_merge first in the engine root and that file the
merge double; the other names first inside the engine root.

Afterwards it checks by pid that the MATLAB it started is gone.  It ends no
process: if MATLAB has not finished after WAIT_S seconds it says so.
"""
import subprocess
import sys
import time
from pathlib import Path

import psutil

HERE = Path(__file__).resolve().parent
AGENT = HERE.parents[2]
sys.path.insert(0, str(AGENT))
from local_config import MATLAB_EXE  # noqa: E402

IN_DOUBLES = ["input", "questdlg", "imfreehand", "acorn_double_stop"]
IN_ROOT = ["cnmfe_manual_merge", "viewNeurons", "viewNeuronsVideo", "updateTemporal_endoscope",
           "updateSpatial_endoscope", "cnmfe_manual_merge_merge_neurons", "rebuild_movie_mat",
           "extract_DF_F", "Sources2D", "cnmfe_load_data", "cnmfe_quick_merge",
           "cnmfe_merge_neighbors", "find_trace_transients", "deconvolveCa", "GetSn",
           "estimate_time_constant", "CNMFe_final_save"]
WAIT_S = 600


def main(argv) -> int:
    root = Path(argv[0]).resolve()
    doubles = Path(argv[1]).resolve()
    out = Path(argv[2]).resolve()
    if out.exists():
        print(f"REFUSED: {out} exists already")
        return 2
    q = str(root).replace("\\", "/")
    qd = str(doubles).replace("\\", "/")
    names = IN_DOUBLES + IN_ROOT
    cell = "{" + ",".join("'" + n + "'" for n in names) + "}"
    stmt = " ".join([
        f"addpath('{qd}');",
        f"repo_root = '{q}';",
        "cd(repo_root);",
        "addpath(genpath(fullfile(repo_root, 'ca_source_extraction')));",
        "addpath(genpath(fullfile(repo_root, 'cnmfe_scripts')));",
        "cvx_dirs = strsplit(genpath(fullfile(repo_root, 'cvx')), pathsep);",
        "cvx_dirs = cvx_dirs(~cellfun(@isempty, cvx_dirs));",
        "addpath(strjoin(cvx_dirs(~endsWith(cvx_dirs, [filesep 'narginchk_'])), pathsep));",
        "clear cvx_dirs;",
        "addpath(genpath(fullfile(repo_root, 'deconvolveCa')));",
        "disp(['MATLABPID ' num2str(feature('getpid'))]);",
        "disp(['RELEASE ' version]);",
        f"names = {cell};",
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
    t0 = time.time()
    proc = subprocess.Popen([MATLAB_EXE, "-batch", stmt], stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace")
    try:
        text, _ = proc.communicate(timeout=WAIT_S)
    except subprocess.TimeoutExpired:
        print(f"MATLAB (launcher pid {proc.pid}) has not finished after {WAIT_S} s; nothing was "
              f"ended. Look at it before doing anything else.")
        return 3
    took = time.time() - t0
    pid = None
    first = {}
    for ln in text.splitlines():
        parts = ln.split(" ", 3)
        if parts[0] == "MATLABPID":
            pid = int(parts[1])
        if parts[0] == "WHICH" and len(parts) == 4 and parts[1] not in first:
            first[parts[1]] = parts[3]
    time.sleep(3)
    gone = pid is not None and not psutil.pid_exists(pid)
    report = [f"pre-flight 3, {time.strftime('%Y-%m-%d %H:%M:%S')}",
              f"engine root: {root}", f"doubles: {doubles}", f"MATLAB: {MATLAB_EXE}",
              f"launcher exit code {proc.returncode}, {took:.1f} s",
              "--- the statement given to -batch", stmt,
              "--- MATLAB output", text.rstrip(),
              "--- verdict (first hit of each name)"]
    n_bad = 0
    for n in names:
        w = first.get(n, "NOT_FOUND")
        want = doubles if n in IN_DOUBLES else root
        ok = w.lower().startswith(str(want).lower())
        n_bad += 0 if ok else 1
        report.append(f"{'doubles' if n in IN_DOUBLES else 'engine '}  {n:34s} "
                      f"{'OK     ' if ok else 'OUTSIDE'}  {w}")
    merge = root / "cnmfe_scripts" / "cnmfe_manual_merge.m"
    is_double = "TEST DOUBLE" in merge.read_text(encoding="utf-8", errors="replace")
    merge_first = first.get("cnmfe_manual_merge", "").lower().startswith(str(merge).lower())
    report += [f"cnmfe_manual_merge resolves to {merge}: {merge_first}; that file is the merge "
               f"double: {is_double}",
               f"the MATLAB of this check was pid {pid}; gone: {gone}",
               f"RESULT: {'PASS' if (n_bad == 0 and gone and is_double and merge_first and proc.returncode == 0 and 'WHICH_DONE' in text) else 'FAIL'}"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(report) + "\n")
    print("\n".join(report[9:]))
    return 0 if report[-1].endswith("PASS") else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
