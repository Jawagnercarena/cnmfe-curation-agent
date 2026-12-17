"""Read-only sampler of ONE process tree, followed by pid (never by name).

Used by the two run drivers of this job (replay_w1.py, run_frontend_m.py).
The tree is the launcher process the driver itself started plus every
descendant of it: `matlab.exe -batch` is a thin launcher, the real MATLAB.exe
is its child and pool workers are children of that.  A process once seen stays
in the tree for as long as it lives (pid and creation time), even when its
parent has gone.

Per sample, one CSV row: time; processes, working set, private bytes, CPU
seconds and threads summed over the tree; the largest single process; free
physical memory and commit charge of the machine; the size of the run's log.
New complete lines of the log are copied to a second file, each with the time
it was first seen (the MATLAB log has no time stamps).

It only reads: processes are queried (memory, CPU, parent), files are opened
for reading.  It sends no signal and ends no process.  It writes only into its
own output folder.

For comparison with the sampler of the real pass (review_ui_realpass_2026-12/
tools/sampler.py): that one summed the MATLAB.exe named in engine.json and its
descendants.  This one also counts the launcher above it (about 0.01 GB).
"""
import csv
import ctypes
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


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def warm_up() -> float:
    """List the machine's processes once.  psutil builds its process cache on
    the first listing, which took about 11 s here; a driver calls this BEFORE
    it launches MATLAB so that the first samples of the run are not lost.
    Returns the seconds it took."""
    t0 = time.time()
    for _ in psutil.process_iter(["pid", "ppid", "create_time"]):
        pass
    return time.time() - t0


class TreeSampler:
    HEAD = ["time", "epoch", "tree_n", "tree_ws_gb", "tree_private_gb", "tree_cpu_s",
            "tree_cores_busy", "tree_threads", "top_pid", "top_name", "top_private_gb",
            "free_phys_gb", "commit_gb", "commit_limit_gb", "log_bytes", "note"]

    def __init__(self, root_pid: int, out_dir, log_path=None, label="run"):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.csv_path = self.out / f"sampler_{label}_{stamp}.csv"
        self.stamped_path = self.out / f"log_stamped_{label}_{stamp}.txt"
        self.events_path = self.out / f"events_{label}_{stamp}.txt"
        self._csv_fh = open(self.csv_path, "x", encoding="utf-8", newline="")
        self._w = csv.writer(self._csv_fh)
        self._w.writerow(self.HEAD)
        self._csv_fh.flush()
        self._stamped = open(self.stamped_path, "x", encoding="utf-8", newline="\n")
        self._events = open(self.events_path, "x", encoding="utf-8", newline="\n")
        self.log_path = Path(log_path) if log_path else None
        self._log_pos = 0
        self._log_buf = ""
        self.root_pid = int(root_pid)
        self.seen = {}                # (pid, round(create_time)) -> {"name":, "first":, "last":}
        self._procs = {}              # same key -> psutil.Process
        self._last_cpu = None
        self.n_rows = 0
        try:
            root = psutil.Process(self.root_pid)
            self._add(root)
            self.event(f"ROOT pid {self.root_pid} name {root.name()} created "
                       f"{time.strftime('%H:%M:%S', time.localtime(root.create_time()))}")
        except psutil.NoSuchProcess:
            self.event(f"ROOT pid {self.root_pid} was gone before the first sample")

    def event(self, text: str) -> None:
        self._events.write(f"{now()}  {text}\n")
        self._events.flush()

    def _add(self, p) -> None:
        try:
            key = (p.pid, round(p.create_time()))
            if key not in self._procs:
                self._procs[key] = p
                self.seen[key] = {"name": p.name(), "first": now(), "last": now()}
                if len(self.seen) > 1:
                    self.event(f"NEW pid {p.pid} name {self.seen[key]['name']} parent {p.ppid()}")
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    def _refresh_tree(self) -> list:
        """Every live process of the tree; new descendants are added.  One
        listing of the machine's processes per call: a child belongs to the
        tree when its parent pid is a live member that was created before it."""
        by_parent = {}
        for p in psutil.process_iter(["pid", "ppid", "create_time"]):
            info = p.info
            if info.get("ppid") is not None and info.get("create_time") is not None:
                by_parent.setdefault(info["ppid"], []).append(p)
        frontier = []
        for key, p in list(self._procs.items()):
            try:
                if p.is_running():
                    frontier.append((key[0], p.create_time()))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        done = set()
        while frontier:
            pid, created = frontier.pop()
            if pid in done:
                continue
            done.add(pid)
            for c in by_parent.get(pid, []):
                c_created = c.info["create_time"]
                if c_created + 1.0 < created:       # an older process: the pid was reused
                    continue
                self._add(c)
                frontier.append((c.pid, c_created))
        live = []
        for key, p in self._procs.items():
            try:
                if p.is_running() and p.status() != psutil.STATUS_ZOMBIE:
                    live.append((key, p))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return live

    def alive_pids(self) -> list:
        """(pid, name) of every process of the tree that is still running."""
        return [(key[0], self.seen[key]["name"]) for key, _ in self._refresh_tree()]

    def read_log(self) -> list:
        """Copy the new complete lines of the log, stamped; returns them."""
        if not self.log_path:
            return []
        try:
            with open(self.log_path, "rb") as fh:
                fh.seek(self._log_pos)
                data = fh.read()
                self._log_pos = fh.tell()
        except OSError:
            return []
        if not data:
            return []
        text = self._log_buf + data.decode("utf-8", errors="replace")
        lines = text.split("\n")
        self._log_buf = lines.pop()
        t = now()
        ms = f"{time.time() % 1:.1f}"[1:]
        out = [ln.rstrip("\r") for ln in lines]
        for ln in out:
            self._stamped.write(f"{t}{ms}  {ln}\n")
        self._stamped.flush()
        return out

    def sample(self, note: str = "") -> dict:
        t0 = time.time()
        live = self._refresh_tree()
        n = thr = 0
        ws = priv = cpu = 0.0
        top = (0.0, "", "")
        for key, p in live:
            try:
                with p.oneshot():
                    mi = p.memory_info()
                    ct = p.cpu_times()
                    nt = p.num_threads()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
            n += 1
            ws += mi.rss
            pr = getattr(mi, "private", 0)
            priv += pr
            cpu += ct.user + ct.system
            thr += nt
            self.seen[key]["last"] = now()
            if pr >= top[0]:
                top = (pr, key[0], self.seen[key]["name"])
        busy = ""
        if self._last_cpu is not None and t0 > self._last_cpu[0] and n:
            busy = round((cpu - self._last_cpu[1]) / (t0 - self._last_cpu[0]), 2)
        self._last_cpu = (t0, cpu) if n else None
        cg, cl = commit_gb()
        try:
            log_bytes = self.log_path.stat().st_size if self.log_path else ""
        except OSError:
            log_bytes = ""
        row = {"time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)),
               "epoch": round(t0, 2), "tree_n": n, "tree_ws_gb": round(ws / GB, 3),
               "tree_private_gb": round(priv / GB, 3), "tree_cpu_s": round(cpu, 1),
               "tree_cores_busy": busy, "tree_threads": thr, "top_pid": top[1], "top_name": top[2],
               "top_private_gb": round(top[0] / GB, 3),
               "free_phys_gb": round(psutil.virtual_memory().available / GB, 2),
               "commit_gb": cg, "commit_limit_gb": cl, "log_bytes": log_bytes, "note": note}
        self._w.writerow([row[h] for h in self.HEAD])
        self._csv_fh.flush()
        self.n_rows += 1
        return row

    def close(self) -> None:
        self.read_log()
        if self._log_buf:
            self._stamped.write(f"{now()}    {self._log_buf}\n")
            self._log_buf = ""
        self.event("PROCESSES of the tree, as seen: "
                   + "; ".join(f"pid {k[0]} {v['name']} first {v['first'][11:]} last {v['last'][11:]}"
                               for k, v in sorted(self.seen.items(), key=lambda kv: kv[1]["first"])))
        for fh in (self._csv_fh, self._stamped, self._events):
            fh.close()
