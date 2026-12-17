"""compare_runs.m and compare_merge_logs.m on pairs of result folders, and
export_run.m on single result folders, in ONE short `matlab -batch` call.

Usage:
  run_compare.py <mtools dir> <engine root> <out_log>
                 [--pair <label> <dir A> <dir B>] ...
                 [--export <dir> <out .mat>] ...

  mtools dir    scratch copies of compare_runs.m, compare_merge_logs.m,
                export_run.m (build_scratch.py)
  engine root   whose ca_source_extraction holds the Sources2D class needed to
                load neuron.mat (the scratch copy of the original sources)

Read-only on every result folder.  The log (MATLAB's output) must not exist;
an export file must not exist and must not lie in a result folder.  The
statement holds no percent sign.  The MATLAB started here is checked gone by
pid afterwards; nothing is ended.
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


def q(p) -> str:
    return str(p).replace("\\", "/").replace("'", "''")


def main(argv) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    mtools, root, out = Path(argv[0]).resolve(), Path(argv[1]).resolve(), Path(argv[2]).resolve()
    if out.exists():
        print(f"REFUSED: {out} exists already")
        return 2
    pairs, exports = [], []
    rest = argv[3:]
    i = 0
    while i < len(rest):
        if rest[i] == "--pair":
            pairs.append((rest[i + 1], Path(rest[i + 2]).resolve(), Path(rest[i + 3]).resolve()))
            i += 4
        elif rest[i] == "--export":
            exports.append((Path(rest[i + 1]).resolve(), Path(rest[i + 2]).resolve()))
            i += 3
        else:
            print(f"unknown argument {rest[i]}")
            return 2
    result_dirs = [a for _, a, b in pairs] + [b for _, a, b in pairs] + [d for d, _ in exports]
    for d in result_dirs:
        if not (d / "neuron.mat").is_file():
            print(f"no neuron.mat in {d}")
            return 2
    for _, f in exports:
        if f.exists() or any(f.parent == d or d in f.parents for d in result_dirs):
            print(f"REFUSED: export file {f} exists or lies in a result folder")
            return 2
        f.parent.mkdir(parents=True, exist_ok=True)
    parts = [f"addpath('{q(mtools)}');", "disp(['MATLABPID ' num2str(feature('getpid'))]);", "try;"]
    for label, a, b in pairs:
        lab = label.replace("'", "")
        parts.append(f"compare_runs('{q(a)}', '{q(b)}', '{q(root)}', '{lab}');")
        parts.append(f"compare_merge_logs('{q(a)}', '{q(b)}', '{q(root)}');")
    for d, f in exports:
        parts.append(f"export_run('{q(d)}', '{q(root)}', '{q(f)}');")
    parts += ["catch acorn_err;", "disp(getReport(acorn_err, 'extended', 'hyperlinks', 'off'));",
              "exit(1);", "end;", "disp('COMPARE_DONE');", "exit(0);"]
    stmt = " ".join(parts)
    if "%" in stmt:
        print("a percent sign in the -batch statement")
        return 2
    t0 = time.time()
    proc = subprocess.Popen([MATLAB_EXE, "-batch", stmt], stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace")
    try:
        text, _ = proc.communicate(timeout=1500)
    except subprocess.TimeoutExpired:
        print(f"MATLAB (launcher pid {proc.pid}) has not finished after 1500 s; nothing was ended")
        return 3
    pid = None
    for ln in text.splitlines():
        if ln.startswith("MATLABPID "):
            pid = int(ln.split()[1])
    time.sleep(2)
    gone = pid is not None and not psutil.pid_exists(pid)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="ascii", errors="replace", newline="\n") as fh:
        fh.write(f"run_compare.py {time.strftime('%Y-%m-%d %H:%M:%S')}; launcher exit code "
                 f"{proc.returncode}; {time.time() - t0:.0f} s; MATLAB pid {pid} gone: {gone}\n")
        fh.write(text.rstrip() + "\n")
    print(text.rstrip())
    print(f"launcher exit code {proc.returncode}; MATLAB pid {pid} gone: {gone}; -> {out}")
    return 0 if (proc.returncode == 0 and "COMPARE_DONE" in text and gone) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
