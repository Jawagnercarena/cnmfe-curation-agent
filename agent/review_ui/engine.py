"""
engine.py -- start, find and stop the MATLAB engine of a review.

The engine is CNMFe_final_save.m itself, run under `matlab -batch` with the base
variable REVIEW_UI set, so that its dialogs and viewers go through
review_engine/AcornReviewUI.m to the review window (protocol.py) instead of
opening in MATLAB.  One engine per session; a lock in <session>/.review_ui/
carries a token the engine has to present.

Nothing here deletes anything.  The only process this module ever ends is one it
launched itself, and only through stop() (ask the engine to stop at its next
request) or kill_launched() (the launcher process tree this window started).
"""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

from . import _AGENT  # noqa: F401
from local_config import MATLAB_EXE, REPO_ROOT

from . import protocol

SCRIPT = "CNMFe_final_save.m"
HOOK_MARKER = "review_ask(ui,"         # present once the script has the window hooks
EXIT_ABORTED = 3                        # the window asked the engine to stop


def engine_root_default() -> Path:
    """Where the engine's CNMFe_final_save.m lives: ACORN_REVIEW_ENGINE_ROOT if
    set (a test copy), else this checkout."""
    return Path(os.environ.get("ACORN_REVIEW_ENGINE_ROOT") or REPO_ROOT)


def script_has_hooks(engine_root) -> bool:
    try:
        text = (Path(engine_root) / SCRIPT).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return HOOK_MARKER in text


def _q(path) -> str:
    """A path as a MATLAB char literal body: forward slashes, quotes doubled."""
    return str(path).replace("\\", "/").replace("'", "''")


def batch_statement(session_dir, engine_root, token: str, pool: int | None = None) -> str:
    """The one statement given to `matlab -batch`.  No percent sign anywhere:
    the statement is a single line and a percent sign would comment out the
    rest of it."""
    parts = []
    if pool:
        parts.append(f"parpool('Processes', {int(pool)});")
    parts += [
        "REVIEW_UI = true;",
        f"REVIEW_UI_TOKEN = '{token}';",
        f"session_dir = '{_q(session_dir)}';",
        "try;",
        f"run('{_q(Path(engine_root) / SCRIPT)}');",
        "catch acorn_err;",
        "disp(getReport(acorn_err, 'extended', 'hyperlinks', 'off'));",
        f"if strcmp(acorn_err.identifier, 'ACORN:reviewAborted'); exit({EXIT_ABORTED}); end;",
        "exit(1);",
        "end;",
        "exit(0);",
    ]
    stmt = " ".join(parts)
    if "%" in stmt:
        raise ValueError("a percent sign in the -batch statement would cut it short")
    return stmt


def pid_is_matlab(pid) -> bool:
    """True when a process with this pid exists and is MATLAB."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                         capture_output=True, text=True).stdout
    return "matlab" in out.lower()


def status(session_dir) -> dict:
    """What is known about this session's engine, without touching it."""
    d = protocol.ui_dir(session_dir)
    lock = protocol.read_lock(d) if d.is_dir() else None
    eng = protocol.read_engine(d) if d.is_dir() else None
    ours = bool(lock and eng and eng.get("token") == lock.get("token"))
    alive = bool(ours and pid_is_matlab(eng.get("pid")))
    req = None
    if d.is_dir():
        try:
            req = protocol.pending_request(d, token=lock.get("token") if lock else None)
        except ValueError:
            req = None
    return {"folder": d, "lock": lock, "engine": eng if ours else None, "alive": alive,
            "heartbeat_age": protocol.engine_alive_age(d) if d.is_dir() else float("inf"),
            "pending": req, "requests": protocol.list_requests(d) if d.is_dir() else []}


class EngineError(RuntimeError):
    pass


def launch(session_dir, engine_root=None, pool: int | None = None, grace: float | None = None,
           extra_env: dict | None = None) -> dict:
    """Start the engine for a session.  Returns {proc, token, log, folder}.
    Refuses when the script has no window hooks, or when an engine of this
    session is still alive."""
    session_dir = Path(session_dir)
    root = Path(engine_root) if engine_root else engine_root_default()
    if not (root / SCRIPT).is_file():
        raise EngineError(f"{SCRIPT} not found in {root}")
    if not script_has_hooks(root):
        raise EngineError(
            f"{root / SCRIPT} has no review-window hooks yet; the window cannot drive it. "
            f"(Set ACORN_REVIEW_ENGINE_ROOT, or pass --engine-root, to a checkout that has them.)")
    if not (root / "review_engine" / "AcornReviewUI.m").is_file():
        raise EngineError(f"review_engine/AcornReviewUI.m not found in {root}")
    if not (session_dir / "review_neuron.mat").is_file():
        raise EngineError(f"review_neuron.mat not found in {session_dir}")
    st = status(session_dir)
    if st["alive"]:
        raise EngineError(f"an engine is already running for this session (MATLAB pid "
                          f"{st['engine']['pid']}). Stop it first (review_gui.py stop "
                          f"<session>) or wait for it to end; it gives up by itself after "
                          f"10 minutes without a window.")
    d = protocol.ui_dir(session_dir)
    d.mkdir(exist_ok=True)
    flag = d / "abort.flag"
    if flag.is_file():                       # left by an earlier stop(): not for this engine
        os.replace(flag, d / f"abort_{time.strftime('%Y%m%d_%H%M%S')}.old")
    token = protocol.new_token()
    log = d / f"engine_{time.strftime('%Y%m%d_%H%M%S')}.log"
    protocol.write_lock(d, token, session=str(session_dir), engine_root=str(root),
                        log=log.name)
    protocol.touch_window_alive(d)
    env = os.environ.copy()
    if grace:
        env["ACORN_REVIEW_GRACE"] = str(grace)
    if extra_env:
        env.update(extra_env)
    stmt = batch_statement(session_dir, root, token, pool=pool)
    proc = subprocess.Popen([MATLAB_EXE, "-logfile", str(log), "-batch", stmt],
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, env=env)
    return {"proc": proc, "token": token, "log": log, "folder": d, "root": root}


def stop(session_dir=None, folder=None) -> str:
    """Ask the engine to stop.  It stops at its next look at the folder (at
    once when it is waiting for a reply; after the running computation
    otherwise) and leaves its last checkpoint on disk.  Returns what was done.
    Give the session folder, or the protocol folder itself."""
    d = Path(folder) if folder is not None else protocol.ui_dir(session_dir)
    if not d.is_dir():
        return "no .review_ui folder: nothing to stop"
    protocol.atomic_write_text(d / "abort.flag", time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
    return "stop requested (abort.flag written)"


def kill_launched(proc) -> None:
    """End the launcher process tree THIS window started (never anything else).
    On Windows MATLAB_EXE is a thin launcher; taskkill /T walks to the real
    MATLAB.exe and its workers (same reason as run_cnmfe._kill_matlab_tree)."""
    if proc is None or proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                       capture_output=True, text=True)
    else:
        proc.kill()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        pass


class LogTail:
    """New complete lines of a growing text file since the last call."""

    def __init__(self, path):
        self.path = Path(path)
        self.pos = 0
        self.buf = ""

    def read(self) -> list:
        try:
            with open(self.path, "rb") as fh:
                fh.seek(self.pos)
                data = fh.read()
                self.pos = fh.tell()
        except OSError:
            return []
        if not data:
            return []
        self.buf += data.decode("utf-8", errors="replace")
        lines = self.buf.split("\n")
        self.buf = lines.pop()
        return [ln.rstrip("\r") for ln in lines]
