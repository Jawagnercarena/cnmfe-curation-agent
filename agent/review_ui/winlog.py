"""
winlog.py -- the window's own log file.

Everything the window says in its text output, the launcher's start-up lines
and every error (a Tk callback, a worker thread, an uncaught exception, a hard
crash of the interpreter) goes to one text file as it happens, flushed line by
line, so a window that dies leaves a trace of what it was doing.

Where (review_gui.py decides, see log_directory below):
    review, MATLAB engine   <session>/.review_ui/window_<time>.log, next to the
                            engine's own log
    view                    DATA_PARENT/.review_logs/view_<session>_<time>.log
                            (a dot folder: skipped by ingest and every scanner)
    --selfcheck OUT         OUT
    --log-dir DIR           DIR, whatever the mode
    review --fake           no log (the stand-in saves nothing), unless --log-dir

A log that cannot be opened never stops the window: it is said once and the
window runs without one.  Nothing here deletes, moves or rotates a log, and
nothing is ever written to a network path.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path


class WindowLog:
    def __init__(self, path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._fh = open(self.path, "a", encoding="ascii", errors="replace", buffering=1)
        self.line(f"window log opened; python {sys.version.split()[0]}, pid "
                  f"{__import__('os').getpid()}")

    def line(self, text) -> None:
        """One time-stamped line (a text with line breaks becomes several)."""
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        with self._lock:
            if self._fh is None:
                return
            try:
                for part in str(text).splitlines() or [""]:
                    self._fh.write(f"{stamp}  {part}\n")
                self._fh.flush()
            except (OSError, ValueError):
                pass                         # a full disk must not take the window down

    def block(self, title: str, text: str) -> None:
        self.line(title)
        self.line("\n".join("    " + ln for ln in str(text).rstrip().splitlines()))

    def fileno(self) -> int:
        return self._fh.fileno()

    def close(self) -> None:
        self.line("window log closed")
        with self._lock:
            fh, self._fh = self._fh, None
        try:
            fh.close()
        except OSError:
            pass


def is_network_path(path) -> bool:
    p = str(path)
    try:
        r = str(Path(path).resolve())
    except OSError:
        r = p
    return p.startswith("\\\\") or p.startswith("//") or r.startswith("\\\\")


def log_directory(mode: str, session_dir, data_parent, log_dir=None, selfcheck=None,
                  ui_folder=None, fake: bool = False):
    """(directory or None, reason).  mode: 'view' | 'review'."""
    if log_dir:
        return Path(log_dir), "--log-dir"
    if selfcheck:
        return Path(selfcheck), "the --selfcheck folder"
    if mode == "review":
        if fake or ui_folder is None:
            return None, "stand-in engine: nothing is saved, so no window log (use --log-dir)"
        return Path(ui_folder), "the session's .review_ui folder"
    data_parent = Path(data_parent)
    if not data_parent.is_dir():
        return None, f"{data_parent} does not exist: no window log (use --log-dir)"
    return data_parent / ".review_logs", "DATA_PARENT/.review_logs"


def open_log(directory, stem: str, say=print):
    """A WindowLog in `directory` (created if missing), or None with the
    reason said.  Never on a network path."""
    if directory is None:
        return None
    directory = Path(directory)
    if is_network_path(directory):
        say(f"  window log: {directory} is a network path -- not writing a log there")
        return None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{stem}_{time.strftime('%Y%m%d_%H%M%S')}.log"
        log = WindowLog(path)
    except OSError as exc:
        say(f"  window log: could not be opened in {directory} ({exc}); running without one")
        return None
    say(f"  window log: {log.path}")
    return log


def install_hooks(log: WindowLog) -> None:
    """Send uncaught exceptions (main thread and worker threads) and hard
    crashes of the interpreter to the log as well as to the console."""
    import faulthandler
    import traceback

    prev = sys.excepthook

    def hook(exc, val, tb):
        log.block("UNCAUGHT ERROR", "".join(traceback.format_exception(exc, val, tb)))
        prev(exc, val, tb)

    sys.excepthook = hook
    prev_thread = threading.excepthook

    def thread_hook(args):
        log.block(f"ERROR in thread {getattr(args.thread, 'name', '?')}",
                  "".join(traceback.format_exception(args.exc_type, args.exc_value,
                                                     args.exc_traceback)))
        prev_thread(args)

    threading.excepthook = thread_hook
    try:
        faulthandler.enable(file=log, all_threads=True)
    except (OSError, ValueError, RuntimeError):
        pass


def tee(log, also=print):
    """say(msg) that prints and logs."""
    def say(msg):
        also(msg)
        if log is not None:
            log.line(msg)
    return say
