"""Read-only sampler for the real review pass (handoff 2026-12-14, step 4).

Usage: sampler.py <scratch session folder> <out folder> [interval seconds]

Every <interval> seconds (default 10) one line goes to a CSV in <out folder>:
time; working set, private bytes, CPU seconds and process count summed over the
ENGINE'S PROCESS TREE (the pid in <session>/.review_ui/engine.json plus its
descendants -- never chosen by process name); the same for the window's own
Python process (window_pid in lock.json); free physical memory and the commit
charge of the machine; the sizes of the engine log and of the window log; the
highest request and reply numbers present.

It also keeps, in <out folder>:
  engine_log_stamped_*.txt   new lines of the engine log, each with the time
                             of the sample that first saw it (the log itself
                             has no time stamps)
  events_*.txt               when each request / reply file appeared, when the
                             engine pid changed, and the exit codes of the
                             engine and of its launcher
  sampler_*.log              this program's own messages and errors

It only reads: files are opened for reading, processes are only queried
(memory, CPU, parent, exit code).  It sends no signal and ends no process.
It writes only into <out folder>, which must not be inside the session folder.
It stops when a file named STOP appears in <out folder>.
"""
import csv
import ctypes
import json
import re
import sys
import threading
import time
from pathlib import Path

import psutil

GB = 1024.0 ** 3


class PerfInfo(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("CommitTotal", ctypes.c_size_t),
                ("CommitLimit", ctypes.c_size_t), ("CommitPeak", ctypes.c_size_t),
                ("PhysicalTotal", ctypes.c_size_t), ("PhysicalAvailable", ctypes.c_size_t),
                ("SystemCache", ctypes.c_size_t), ("KernelTotal", ctypes.c_size_t),
                ("KernelPaged", ctypes.c_size_t), ("KernelNonpaged", ctypes.c_size_t),
                ("PageSize", ctypes.c_size_t), ("HandleCount", ctypes.c_ulong),
                ("ProcessCount", ctypes.c_ulong), ("ThreadCount", ctypes.c_ulong)]


def commit_gb():
    """(commit total, commit limit) of the machine in GB, or ('', '')."""
    try:
        pi = PerfInfo()
        pi.cb = ctypes.sizeof(PerfInfo)
        if not ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(pi), pi.cb):
            return "", ""
        return (round(pi.CommitTotal * pi.PageSize / GB, 2),
                round(pi.CommitLimit * pi.PageSize / GB, 2))
    except Exception:
        return "", ""


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return None


def proc_numbers(procs):
    """Sum over processes: (count, working set GB, private GB, cpu seconds, threads)."""
    n = 0
    ws = priv = cpu = 0.0
    thr = 0
    for p in procs:
        try:
            with p.oneshot():
                mi = p.memory_info()
                ct = p.cpu_times()
                nt = p.num_threads()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        n += 1
        ws += mi.rss
        priv += getattr(mi, "private", 0)
        cpu += ct.user + ct.system
        thr += nt
    return n, ws / GB, priv / GB, cpu, thr


def main(argv) -> int:
    session = Path(argv[0]).resolve()
    out = Path(argv[1]).resolve()
    interval = float(argv[2]) if len(argv) > 2 else 10.0
    # the image name the engine pid must have; only the trial run on a temp
    # folder passes another one (a Python stand-in process)
    engine_name = (argv[3] if len(argv) > 3 else "matlab").lower()
    if out == session or session in out.parents:
        return 2
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    ui = session / ".review_ui"
    stop_file = out / "STOP"
    own_log = open(out / f"sampler_{stamp}.log", "x", encoding="utf-8", newline="\n")
    events = open(out / f"events_{stamp}.txt", "x", encoding="utf-8", newline="\n")
    stamped = open(out / f"engine_log_stamped_{stamp}.txt", "x", encoding="utf-8", newline="\n")
    csv_fh = open(out / f"sampler_{stamp}.csv", "x", encoding="utf-8", newline="")
    lock = threading.Lock()

    def now():
        return time.strftime("%Y-%m-%d %H:%M:%S")

    def note(fh, text):
        with lock:
            fh.write(f"{now()}  {text}\n")
            fh.flush()

    note(own_log, f"sampler started; session {session}; interval {interval} s; "
                  f"own pid {psutil.Process().pid}")
    if stop_file.exists():
        note(own_log, "a STOP file is already there; not starting")
        return 3
    head = ["time", "epoch", "engine_pid", "engine_alive", "tree_n", "tree_ws_gb",
            "tree_private_gb", "tree_cpu_s", "tree_cores_busy", "tree_threads",
            "window_pid", "window_alive", "window_ws_gb", "window_private_gb",
            "window_cpu_s", "free_phys_gb", "commit_gb", "commit_limit_gb",
            "engine_log", "engine_log_bytes", "window_log", "window_log_bytes",
            "last_req", "last_rep"]
    w = csv.writer(csv_fh)
    w.writerow(head)
    csv_fh.flush()

    watched = set()            # pids whose exit code a thread is waiting for

    def wait_exit(pid, label, created):
        try:
            p = psutil.Process(pid)
            if abs(p.create_time() - created) > 1.0:
                return
            code = p.wait()
            note(events, f"EXIT {label} pid {pid} exit code {code}")
        except psutil.NoSuchProcess:
            note(events, f"EXIT {label} pid {pid} gone before its exit code could be read")
        except Exception as exc:
            note(events, f"EXIT {label} pid {pid}: could not wait ({type(exc).__name__}: {exc})")

    def watch(pid, label):
        try:
            created = psutil.Process(pid).create_time()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return
        key = (pid, round(created))
        if key in watched:
            return
        watched.add(key)
        threading.Thread(target=wait_exit, args=(pid, label, created), daemon=True).start()

    log_pos = {}               # engine log name -> bytes already copied
    log_buf = {}
    seen_files = set()
    last_engine = None
    last_cpu = None
    req_re = re.compile(r"^(req|rep)_(\d+)\.(json|mat)$")

    while not stop_file.exists():
        t0 = time.time()
        try:
            eng = read_json(ui / "engine.json") if ui.is_dir() else None
            lck = read_json(ui / "lock.json") if ui.is_dir() else None
            row = {"time": now(), "epoch": round(t0, 1)}

            # ---- the engine's process tree, from the pid in engine.json
            tree = []
            eng_pid = None
            alive = 0
            if eng and lck and eng.get("token") == lck.get("token"):
                try:
                    eng_pid = int(eng.get("pid"))
                    root = psutil.Process(eng_pid)
                    lock_time = (ui / "lock.json").stat().st_mtime
                    if (root.name().lower().startswith(engine_name)
                            and root.create_time() >= lock_time - 5):
                        alive = 1
                        tree = [root] + root.children(recursive=True)
                        watch(eng_pid, "engine MATLAB")
                        par = root.parent()
                        if par is not None and par.name().lower().startswith("matlab"):
                            watch(par.pid, "engine launcher")
                except (psutil.NoSuchProcess, psutil.AccessDenied, TypeError, ValueError, OSError):
                    pass
            if (eng_pid, alive) != last_engine:
                note(events, f"ENGINE pid {eng_pid} alive {alive} "
                             f"token-match {bool(eng and lck and eng.get('token') == lck.get('token'))}")
                last_engine = (eng_pid, alive)
                last_cpu = None
            n, ws, priv, cpu, thr = proc_numbers(tree)
            busy = ""
            if alive and last_cpu is not None and t0 > last_cpu[0]:
                busy = round((cpu - last_cpu[1]) / (t0 - last_cpu[0]), 2)
            last_cpu = (t0, cpu) if alive else None
            row.update(engine_pid=eng_pid if eng_pid else "", engine_alive=alive, tree_n=n,
                       tree_ws_gb=round(ws, 3), tree_private_gb=round(priv, 3),
                       tree_cpu_s=round(cpu, 1), tree_cores_busy=busy, tree_threads=thr)

            # ---- the window's own Python process
            wpid = lck.get("window_pid") if lck else None
            walive = 0
            wn = (0, 0.0, 0.0, 0.0, 0)
            if wpid:
                try:
                    wp = psutil.Process(int(wpid))
                    if wp.name().lower().startswith("python"):
                        walive = 1
                        wn = proc_numbers([wp])
                except (psutil.NoSuchProcess, psutil.AccessDenied, TypeError, ValueError):
                    pass
            row.update(window_pid=wpid or "", window_alive=walive, window_ws_gb=round(wn[1], 3),
                       window_private_gb=round(wn[2], 3), window_cpu_s=round(wn[3], 1))

            # ---- the machine
            row["free_phys_gb"] = round(psutil.virtual_memory().available / GB, 2)
            row["commit_gb"], row["commit_limit_gb"] = commit_gb()

            # ---- logs and protocol files
            elog = wlog = None
            last_req = last_rep = 0
            if ui.is_dir():
                names = sorted(p.name for p in ui.iterdir())
                elogs = [x for x in names if x.startswith("engine_") and x.endswith(".log")]
                wlogs = [x for x in names if x.startswith("window_") and x.endswith(".log")]
                if lck and lck.get("log") in names:
                    elog = lck.get("log")
                elif elogs:
                    elog = elogs[-1]
                wlog = wlogs[-1] if wlogs else None
                for x in names:
                    m = req_re.match(x)
                    if not m:
                        continue
                    seq = int(m.group(2))
                    if m.group(1) == "req":
                        last_req = max(last_req, seq)
                    else:
                        last_rep = max(last_rep, seq)
                    if x not in seen_files:
                        seen_files.add(x)
                        extra = ""
                        try:
                            mt = time.strftime("%H:%M:%S", time.localtime((ui / x).stat().st_mtime))
                        except OSError:
                            mt = "?"
                        if m.group(1) == "req":
                            rq = read_json(ui / x) or {}
                            extra = " ".join(f"{k}={rq.get(k)}" for k in
                                             ("kind", "key", "view", "n", "n_final")
                                             if rq.get(k) is not None)
                        note(events, f"FILE {x} (written {mt}) {extra}".rstrip())
                # every engine log: copy its new complete lines, stamped
                for x in elogs:
                    try:
                        with open(ui / x, "rb") as fh:
                            fh.seek(log_pos.get(x, 0))
                            data = fh.read()
                            log_pos[x] = fh.tell()
                    except OSError:
                        continue
                    if data:
                        text = log_buf.get(x, "") + data.decode("utf-8", errors="replace")
                        lines = text.split("\n")
                        log_buf[x] = lines.pop()
                        with lock:
                            for ln in lines:
                                stamped.write(f"{row['time']}  {x}  {ln.rstrip()}\n")
                            stamped.flush()
            row["engine_log"] = elog or ""
            row["window_log"] = wlog or ""
            for key, name in (("engine_log_bytes", elog), ("window_log_bytes", wlog)):
                try:
                    row[key] = (ui / name).stat().st_size if name else ""
                except OSError:
                    row[key] = ""
            row["last_req"], row["last_rep"] = last_req, last_rep
            w.writerow([row.get(h, "") for h in head])
            csv_fh.flush()
        except Exception as exc:                      # never let one bad sample end the run
            note(own_log, f"sample failed: {type(exc).__name__}: {exc}")
        rest = interval - (time.time() - t0)
        while rest > 0 and not stop_file.exists():
            time.sleep(min(1.0, rest))
            rest -= 1.0
    note(own_log, "STOP file seen; sampler ends")
    for fh in (csv_fh, events, stamped, own_log):
        fh.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
