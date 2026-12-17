"""
app.py -- the Tk window.  ViewerApp is the read-only viewer; review_app.ReviewApp
builds the engine-driven review on top of it.

One matplotlib figure (panels.py) on the left, a text panel on the right.
Keys act on the window, not on a command line.  In the viewer, marks live in
memory only: nothing is written to the session folder, to DATA_PARENT or
anywhere else.

Background work (never on the GUI thread):
  - the event-triggered image of the current and the next candidate
  - one pass over the movie for the whole-field disturbance measure
Results come back through a queue that the GUI thread polls.
"""
from __future__ import annotations

import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import sys

import numpy as np

from . import display as D
from .movie import ClipCache, whole_field_disturbance

HELP = """\
k d m      keep / delete / motion
Enter ->   next candidate    b <-  back
12 Enter   jump to candidate 12
u          undo the last mark
n  N       next / previous transient (all of them)
p Space    play / pause    , .  one frame
v          raw view <-> dF view
y  Y       trace units: SD / dF/F / MATLAB
f  F       colour map
z  Z       zoom the clip (or mouse wheel)
r          under footprint: Cn <-> PNR
=  -       brighter / darker (raw view)
h  H       explain numbers / kept ranges
i  a       field: Cn/mean/max/SD; all (wheel zooms)
o          outlines on / off
click      image: cells there;  trace: clip
q          quit"""
HELP_FONT = ("Consolas", 11)
WIN_W, WIN_H, SIDE_W = 1800, 980, 438
# text output under the figure (the window's "command window")
LOG_FONT = ("Consolas", 11)
LOG_LINES = 3          # visible; the mouse wheel scrolls back through LOG_KEEP
LOG_KEEP = 300

STAT_WARN = "#E69F00"   # a value marked LOW / HIGH against the reference
STAT_REF = "#7fb2d0"    # what was measured on labelled sessions

NOT_IN_VIEWER = {
    "c": "classifier score: hidden; the reveal key arrives with the review engine",
    "e": "end of pass belongs to the review engine, not the read-only viewer",
    "s": "split is part of the review (review_gui.py review), not of the read-only viewer",
    "t": "trim is part of the review (review_gui.py review), not of the read-only viewer",
    "T": "trim cancel is part of the review, not of the read-only viewer",
    "w": "before / after an update arrives with the review engine",
    "g": "the merge step is part of the review, not of the read-only viewer",
    "D": "delete-all-from-here arrives with the review engine",
}


class ViewerApp:
    BANNER = "VIEW ONLY - marks are not saved anywhere"
    TITLE = "ACORN review viewer (read-only)"
    HELP_TEXT = HELP

    def __init__(self, sess, movie, mstats, model, orientation=None, field_scan=True,
                 selfcheck=None, start=0, name=None, hidden=False, ref=None, winlog=None):
        """sess / model may be None: the window then opens without a neuron set
        and one is given later with load_set (the engine-driven review).
        ref: reference.Reference of the session's area (kept-cell ranges in the
        statistics panel), or None.
        winlog: winlog.WindowLog that gets every line of text output and every
        error of the window, or None."""
        import tkinter as tk
        import matplotlib
        matplotlib.use("TkAgg")
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure
        from .panels import Panels

        self.tk = tk
        self._Panels = Panels
        self.sess, self.movie, self.ms, self.m = None, movie, mstats, None
        self.name = name or (sess.name if sess is not None else "")
        self.selfcheck = selfcheck
        self.ref = ref               # measured kept-cell ranges, or None
        self.winlog = winlog
        self.show_ref = True         # H: ranges and LOW / HIGH marks on / off
        self.explain = False         # h: what each number means, under it
        self.video_ok = not (orientation is not None and orientation.get("ok") is False)
        self.clips = ClipCache(movie)
        self.pos = 0
        self.gen = 0                 # counts neuron sets; late background results are dropped
        self.dist = None             # whole-field disturbance of the movie, once scanned
        self.field_scan = field_scan
        self.ti = 0
        self.fi = 0
        self.playing = True
        self.hold = 0
        self.digits = ""
        self.free_clip = None
        self.bg = None
        self.closing = False
        self.interval = int(round(1000 / D.PLAY_FPS))
        self.q: queue.Queue = queue.Queue()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.eta_pending: set = set()
        self.stop = threading.Event()

        root = self.root = tk.Tk()
        root.title(f"{self.TITLE} - {self.name}")
        root.configure(bg=D.FIG_BG)
        root.geometry(f"{WIN_W}x{WIN_H}+40+5")   # fits a 1920 x 1080 screen with a taskbar
        if selfcheck or hidden:
            root.withdraw()

        side = self.side = tk.Frame(root, bg=D.FIG_BG, width=SIDE_W)
        side.pack(side="right", fill="y")
        side.pack_propagate(False)
        left = self.left = tk.Frame(root, bg=D.FIG_BG)
        left.pack(side="left", fill="both", expand=True)

        self.fig = Figure(figsize=(13.5, 9.9), dpi=100)
        self.fig.set_facecolor(D.FIG_BG)
        self.panels = None
        self.canvas = FigureCanvasTkAgg(self.fig, master=left)
        self._log_lines: list = []
        self._log_kind = None
        self.last_msg = ""
        self.log = tk.Text(left, height=LOG_LINES, bg=D.AX_BG, fg=D.FG, font=LOG_FONT,
                           relief="flat", wrap="word", takefocus=0, cursor="arrow")
        self.log.configure(state="disabled")
        self.log.pack(side="bottom", fill="x", padx=(8, 0), pady=(2, 8))
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.mpl_connect("draw_event", self._on_draw)
        self.canvas.mpl_connect("button_press_event", self._on_click)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_release_event", self._on_release)
        self.canvas.mpl_connect("scroll_event", self._on_scroll)

        mono = ("Consolas", 9)
        tk.Label(side, text=self.name, bg=D.FIG_BG, fg=D.FG, font=("Segoe UI", 9, "bold"),
                 wraplength=420, justify="left", anchor="w").pack(fill="x", padx=8, pady=(8, 0))
        self.var_banner = tk.StringVar(value=self.BANNER)
        tk.Label(side, textvariable=self.var_banner, bg=D.FIG_BG, fg="#E69F00",
                 font=("Segoe UI", 9, "bold"), anchor="w", justify="left",
                 wraplength=420).pack(fill="x", padx=8)
        if not self.video_ok:
            tk.Label(side, text="ORIENTATION CHECK FAILED - video disabled\n"
                     + str(orientation.get("detail", "")), bg=D.FIG_BG, fg=D.COL_DELETE,
                     font=("Segoe UI", 9, "bold"), anchor="w", justify="left",
                     wraplength=420).pack(fill="x", padx=8)
        self.var_pos = tk.StringVar()
        self.var_counts = tk.StringVar()
        self.lbl_pos = tk.Label(side, textvariable=self.var_pos, bg=D.FIG_BG, fg=D.COL_CURRENT,
                                font=("Consolas", 12, "bold"), anchor="w", justify="left")
        self.lbl_pos.pack(fill="x", padx=8, pady=(6, 0))
        tk.Label(side, textvariable=self.var_counts, bg=D.FIG_BG, fg=D.FG, font=mono,
                 anchor="w", justify="left").pack(fill="x", padx=8)

        # the buttons sit in a holder so that another row can take their place
        # (the merge step's, in review_app)
        holder = self.btn_holder = tk.Frame(side, bg=D.FIG_BG)
        holder.pack(fill="x", padx=8, pady=6)
        row = self.row_marks = tk.Frame(holder, bg=D.FIG_BG)
        row.pack(fill="x")
        for text, col, fn in (("keep (k)", D.COL_KEEP, lambda: self.mark(D.KEEP)),
                              ("delete (d)", D.COL_DELETE, lambda: self.mark(D.DELETE)),
                              ("motion (m)", D.COL_MOTION, lambda: self.mark(D.MOTION)),
                              ("< back", D.FG, self.back), ("next >", D.FG, self.next)):
            tk.Button(row, text=text, command=fn, bg="#2a2a2a", fg=col, relief="flat",
                      activebackground="#3a3a3a", activeforeground=col, font=("Segoe UI", 9),
                      takefocus=0).pack(side="left", padx=2)

        # the key list is packed from the bottom BEFORE the statistics, so it
        # always gets its full height; the statistics take what is left
        # (and scroll with the mouse wheel if that is less than they need)
        self.lbl_help = tk.Label(side, text=self.HELP_TEXT, bg=D.FIG_BG, fg=D.FG_DIM, font=HELP_FONT,
                                 justify="left", anchor="w")
        self.lbl_help.pack(side="bottom", fill="x", padx=8, pady=(4, 8))
        self.txt = tk.Text(side, bg=D.AX_BG, fg=D.FG, font=mono, height=36, width=58,
                           relief="flat", wrap="none", takefocus=0, cursor="arrow")
        self.txt.pack(fill="both", expand=True, padx=8)
        self.txt.tag_configure("head", foreground="#ffffff")
        self.txt.tag_configure("warn", foreground=STAT_WARN)
        self.txt.tag_configure("note", foreground=D.FG_DIM)
        self.txt.tag_configure("ref", foreground=STAT_REF)
        self.txt.configure(state="disabled")

        root.bind("<Key>", self._on_key)
        root.protocol("WM_DELETE_WINDOW", self.quit)
        root.report_callback_exception = self._tk_error
        if winlog is not None:
            self.say(f"window log: {winlog.path}")

        if field_scan:
            threading.Thread(target=self._scan_field, daemon=True).start()
        else:
            self.say("whole-field scan skipped (--no-field-scan)")
        if sess is not None:
            self.load_set(sess, model, start=start)
        root.after(self.interval, self._tick)
        root.after(60, self._poll)
        if selfcheck:
            root.after(400, self._run_selfcheck)

    # ------------------------------------------------------------ neuron set
    def load_set(self, sess, model, start: int = 0, announce: bool = True, panels_cls=None):
        """Show a neuron set: the viewer's one set, or the set of the pass the
        engine has just asked for.  The figure is rebuilt; the display choices
        (view, colour map, zoom, units ...) carry over from the set before.
        panels_cls: another screen for this set than the review panels (the
        merge step's)."""
        old = self.panels
        self.gen += 1
        self.eta_pending.clear()
        self.sess, self.m = sess, model
        self.bg = None
        self.fig.clear()
        self.panels = (panels_cls or self._Panels)(self.fig, model, self.ms)
        if old is not None:
            self.panels.adopt(old)
        if self.dist is not None:
            model.set_disturbance(self.dist)
            self.panels.set_field_z(model.field_z)
        elif not self.field_scan:
            model.field_state = "skipped"
        if announce:
            n_st = sum(1 for lst in model.stacked if lst)
            self.say(f"{sess.K} candidates to view; {n_st} of them have an outline lying on "
                     f"another one. Click an outline to list every candidate at that point.")
        self.goto(int(np.clip(start, 0, sess.K - 1)))

    def has_set(self) -> bool:
        return self.panels is not None and self.sess is not None and self.sess.K > 0

    # hooks for the engine-driven review (review_app.ReviewApp)
    def can_mark(self) -> bool:
        return True

    def on_mark(self, k: int, code: int) -> None:
        pass

    def handle_key(self, ks: str, ch: str) -> bool:
        """Return True when the key was dealt with (a card, end of pass ...)."""
        return False

    def handle_press(self, event) -> bool:
        """Return True when the mouse press was dealt with (drawing an outline,
        picking a cell in the merge step)."""
        return False

    def handle_motion(self, event) -> None:
        pass

    def handle_scroll(self, event) -> bool:
        """Return True when the mouse wheel was dealt with."""
        return False

    def handle_release(self, event) -> None:
        pass

    def on_show(self, k: int) -> None:
        """Called when cell k has been put on the panels, before the draw."""

    def mark_note(self, k: int, code: int) -> str:
        """Text added to the line that reports a mark ('' for none)."""
        return ""

    def on_edit_undone(self, k: int) -> None:
        pass

    def _tk_error(self, exc, val, tb):
        """An exception in a Tk callback: Tk would print it and carry on with
        the window in an unknown state.  It goes to the window log and is said
        in the text output as well."""
        import traceback
        text = "".join(traceback.format_exception(exc, val, tb))
        sys.stderr.write(text)
        if self.winlog is not None:
            self.winlog.block("ERROR in the window", text)
        try:
            where = " (details in the window log)" if self.winlog is not None else ""
            self.say(f"WINDOW ERROR: {exc.__name__}: {val}{where}")
        except Exception:
            pass

    # ------------------------------------------------------------- navigation
    def goto(self, pos: int):
        self.pos = int(np.clip(pos, 0, self.sess.K - 1))
        self.ti = 0
        self.free_clip = None
        k = self.pos
        self.m.ensure_box_lim(k, self.ms)
        self.panels.show_neuron(k)
        self.panels.fov_follow(k)
        self._load_clip()
        self._want_eta(k)
        if k + 1 < self.sess.K:
            self._want_eta(k + 1)
        self.on_show(k)
        self._side()
        line = self.m.stacked_line(k)
        if line:
            self.say(line)
        self.playing = True
        self._redraw()

    # ------------------------------------------------------------ text output
    def say(self, msg: str, kind: str | None = None):
        """One line of text output under the figure.  A message of the same
        `kind` as the one before replaces it, so a key pressed repeatedly or a
        progress counter does not push everything else out of view."""
        self.last_msg = msg
        if self.winlog is not None:
            self.winlog.line(msg)
        if kind is not None and kind == self._log_kind and self._log_lines:
            self._log_lines[-1] = msg
        else:
            self._log_lines.append(msg)
        self._log_kind = kind
        del self._log_lines[:-LOG_KEEP]
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.insert("1.0", "\n".join(self._log_lines))
        self.log.configure(state="disabled")
        self.log.see("end")

    def next(self):
        if self.pos + 1 >= self.sess.K:
            self.say("last candidate")
            return
        self.goto(self.pos + 1)

    def back(self):
        if self.pos == 0:
            self.say("first candidate")
            return
        self.goto(self.pos - 1)

    def jump(self, cand_no: int):
        hit = np.flatnonzero(self.sess.cand_no == cand_no)
        if hit.size == 0:
            self.say(f"there is no candidate {cand_no} in this review set "
                     f"({int(self.sess.cand_no.min())}-{int(self.sess.cand_no.max())}) -- "
                     f"staying on #{int(self.sess.cand_no[self.pos])}")
            return
        self.say(f"jump to candidate #{cand_no} ({int(hit[0]) + 1} of {self.sess.K})")
        self.goto(int(hit[0]))

    LAST_MSG = "that was the last candidate"

    def mark(self, code: int):
        if not self.has_set() or not self.can_mark():
            return
        k = self.pos
        self.m.mark(k, code)
        self.on_mark(k, code)
        self.say(f"#{int(self.sess.cand_no[k])}: {D.DECISION_NAMES[code]}"
                 + self.mark_note(k, code))
        self.panels.update_marks()
        if self.pos + 1 < self.sess.K:
            self.goto(self.pos + 1)
        else:
            self._side()
            self._redraw()
            self.say(self.LAST_MSG)

    def undo(self):
        if not self.has_set() or not self.can_mark():
            return
        k = self.m.undo()
        if k is None:
            self.say("nothing to undo")
            return
        if self.m.undone == "edit":
            self.panels.refresh_edits(k)
            self.on_edit_undone(k)
            left = self.m.edit_text(k)
            self.say(f"undo: the last split / trim of #{int(self.sess.cand_no[k])} is taken back"
                     + (f" (still: {left})" if left else ""))
        else:
            self.on_mark(k, int(self.m.marks[k]))
            self.say(f"undo: {self.m.name_mark(k)}")
            self.panels.update_marks()
        self.goto(k)

    # ------------------------------------------------------------------ clips
    def _load_clip(self):
        k = self.pos
        if self.free_clip is not None:
            clip = self.free_clip
            label = f"clicked frame {clip[2]}"
            ref = "click"
        else:
            n_tr = len(self.m.transients[k][0])
            self.ti %= n_tr
            clip = self.m.clip_window(k, self.ti)
            label = f"transient {self.ti + 1} of {n_tr}: onset {clip[3]}, peak {clip[2]}"
            ref = "peak"
        start, stop = clip[0], clip[1]
        if self.video_ok:
            frames = self.clips.get(start, stop)
        else:
            frames = np.zeros((stop - start, self.sess.d1, self.sess.d2), self.movie.dtype)
        self.panels.set_clip(clip, frames, label, ref)
        self.fi = 0
        self.hold = 0

    def transient(self, step: int):
        self.free_clip = None
        self.ti = (self.ti + step) % len(self.m.transients[self.pos][0])
        self._load_clip()
        self.playing = True
        self._redraw()

    def clip_at(self, frame: int):
        T = self.sess.T
        frame = int(np.clip(frame, 0, T - 1))
        self.free_clip = (max(0, frame - D.CLIP_PRE), min(T, frame + D.CLIP_POST + 1),
                          frame, frame)
        self._load_clip()
        self.playing = True
        self._redraw()

    def step(self, d: int):
        self.playing = False
        n = len(self.panels.clip_disp)
        self.fi = int(np.clip(self.fi + d, 0, n - 1))
        self._blit()

    # ---------------------------------------------------------------- drawing
    def _redraw(self):
        """Full draw of the static artists; _on_draw then adds the frame."""
        self.canvas.draw()

    def _on_draw(self, _event=None):
        self.bg = self.canvas.copy_from_bbox(self.fig.bbox)
        self._blit(restore=False)

    def _blit(self, restore=True):
        if self.bg is None or self.closing or self.panels is None:
            return
        if restore:
            self.canvas.restore_region(self.bg)
        self.panels.show_frame(self.fi)
        self.panels.draw_animated()
        self.canvas.blit(self.fig.bbox)

    def _tick(self):
        if self.closing:
            return
        if self.playing and self.panels is not None and self.panels.clip_disp is not None:
            n = len(self.panels.clip_disp)
            if self.fi >= n - 1:
                self.hold += 1
                if self.hold > 5:            # short pause, then loop
                    self.hold = 0
                    self.fi = 0
                    self._blit()
            else:
                self.fi += 1
                self._blit()
        self.root.after(self.interval, self._tick)

    # ----------------------------------------------------------- side panel
    def _side(self):
        k, sess, m = self.pos, self.sess, self.m
        code = int(m.marks[k])
        edit = m.edit_text(k)
        self.var_pos.set(f"candidate #{int(sess.cand_no[k])}    {k + 1} of {sess.K}\n"
                         f"mark: {D.DECISION_NAMES[code]}" + (f"   [{edit}]" if edit else ""))
        self.lbl_pos.configure(fg=D.COL_CURRENT if code == D.UNDECIDED
                               else D.DECISION_COLOURS[code])
        c = m.counts()
        self.var_counts.set(f"keep {c['keep']}  delete {c['delete']}  motion {c['motion']}  "
                            f"undecided {c['undecided']}")
        # the scroll position is kept, so with the explanations open the same
        # statistic stays in view from one candidate to the next
        top = self.txt.yview()[0]
        self.txt.configure(state="normal")
        self.txt.delete("1.0", "end")
        for text, tag in m.stats_rows(k, ref=self.ref if self.show_ref else None,
                                      explain=self.explain):
            self.txt.insert("end", text + "\n", (tag,) if tag else ())
        self.txt.configure(state="disabled")
        self.txt.yview_moveto(top)

    # ------------------------------------------------------ background work
    def _want_eta(self, k: int):
        if not self.video_ok or k in self.m.eta or k in self.eta_pending:
            return
        self.eta_pending.add(k)
        gen, model, number = self.gen, self.m, int(self.sess.cand_no[k])

        def job():
            try:
                res = model.compute_eta(k, self.movie, self.ms)
            except Exception as exc:                 # a closed movie at shutdown
                res = None
                self.q.put(("error", f"event image of #{number}: {exc}"))
            self.q.put(("eta", k, res, gen))

        self.pool.submit(job)

    def _scan_field(self):
        # no progress lines: they would push the text output out of view, and the
        # side text already says "scanning movie" until the result is in
        try:
            dist = whole_field_disturbance(self.movie, self.ms.mean_img, stop=self.stop)
        except Exception as exc:
            if not self.closing:
                self.q.put(("field_failed", f"whole-field scan failed: {exc}"))
            return
        if dist is not None:
            self.q.put(("field", dist))

    def _poll(self):
        if self.closing:
            return
        redraw = False
        try:
            while True:
                item = self.q.get_nowait()
                kind = item[0]
                if kind == "eta":
                    _, k, res, gen = item
                    if gen != self.gen:              # for a neuron set no longer shown
                        continue
                    self.eta_pending.discard(k)
                    self.m.store_eta(res)
                    if k == self.pos:
                        self.panels.show_eta(k, failed=res is None)
                        self._side()
                        redraw = True
                elif kind == "field":
                    self.dist = item[1]
                    self.say("whole-field scan done")
                    if self.has_set():
                        self.m.set_disturbance(self.dist)
                        self.panels.set_field_z(self.m.field_z)
                        self._side()
                        redraw = True
                elif kind == "field_failed":
                    if self.m is not None:
                        self.m.field_state = "failed"
                    self.say(item[1])
                elif kind == "error":
                    self.say(item[1])
        except queue.Empty:
            pass
        if redraw:
            self._redraw()
        self.root.after(60, self._poll)

    # ------------------------------------------------------------------ input
    def _on_motion(self, event):
        self.handle_motion(event)

    def _on_release(self, event):
        self.handle_release(event)

    def _on_click(self, event):
        if self.handle_press(event):
            return
        if event.inaxes is None or event.xdata is None or not self.has_set():
            return
        p = self.panels
        if event.inaxes is p.ax_fov or event.inaxes is p.ax_ctx:
            self.click_image(float(event.ydata), float(event.xdata))
        elif event.inaxes in (p.ax_trace, p.ax_trace_f, p.ax_strip, p.ax_zoom, p.ax_zoom_f):
            self.clip_at(int(round(event.xdata)))

    def click_image(self, row: float, col: float):
        """A click on the field of view or the context panel: say which
        candidates have their outline around that point (all of them, as the
        MATLAB viewer does), and go to one.  Clicking the same spot again steps
        through the others."""
        m = self.m
        where = f"click at x {col:.0f}, y {row:.0f}"
        hits = m.cells_at(row, col)
        if hits:
            if self.pos in hits:
                target = hits[(hits.index(self.pos) + 1) % len(hits)]
            else:
                target = hits[0]
            names = ", ".join(m.name_mark(k) for k in hits)
            if len(hits) == 1:
                msg = f"{where}: 1 outline here: {names}"
            else:
                msg = (f"{where}: {len(hits)} outlines here: {names} -> showing "
                       f"#{int(self.sess.cand_no[target])}; click again for the next")
            self.say(msg)
            if target != self.pos:
                self.goto(target)
            return
        d = np.hypot(m.cents[:, 0] - row, m.cents[:, 1] - col)
        limit = max(15.0, m.diam)
        if np.isfinite(d).any() and float(np.nanmin(d)) <= limit:
            j = int(np.nanargmin(d))
            self.say(f"{where}: inside no outline; nearest centre is {m.name_mark(j)}, "
                     f"{d[j]:.0f} px away -> showing it")
            if j != self.pos:
                self.goto(j)
        else:
            self.say(f"{where}: inside no outline, and no candidate centre within {limit:.0f} px")

    def _on_scroll(self, event):
        if not self.has_set() or self.handle_scroll(event):
            return
        step = +1 if event.button == "up" else -1
        if event.inaxes is self.panels.ax_clip:
            self.zoom(step)
        elif event.inaxes is self.panels.ax_fov:
            self.fov_zoom(step, event.xdata, event.ydata)

    def fov_zoom(self, step: int, x=None, y=None):
        """Mouse wheel on the field of view: zoom around the mouse.  step 0
        shows the whole field again (key a)."""
        p = self.panels
        changed = p.fov_reset() if step == 0 else p.fov_zoom(step, x, y)
        if changed:
            self._redraw()
        w, h = p.fov_span()
        whole = w >= self.sess.d2 - 1e-6
        self.say(f"field of view: {'the whole field' if whole else f'{w:.0f} x {h:.0f} px shown'}"
                 f"  (mouse wheel on it zooms around the mouse, a shows all of it)", kind="fov")

    def zoom(self, step: int):
        p = self.panels
        if p.set_zoom(step):
            self._redraw()
        f = D.CLIP_ZOOMS[p.zoom]
        end = "" if 0 < p.zoom < len(D.CLIP_ZOOMS) - 1 else ("  (widest)" if p.zoom == 0
                                                             else "  (closest)")
        self.say(f"clip zoom x{f:g}{end}", kind="zoom")

    def brightness(self, step: int):
        """= brighter, - darker: one step of D.BRIGHT_PRESETS, no wrap-round."""
        p = self.panels
        if p.step_preset(step):
            self._redraw()
        n = len(D.BRIGHT_PRESETS)
        end = ("  (darkest)" if p.preset == 0 else "  (brightest)" if p.preset == n - 1
               else "  (the full range)" if p.preset == D.BRIGHT_DEFAULT else "")
        df = "" if p.view == "raw" else "; the dF view does not change"
        self.say(f"brightness step {p.preset + 1} of {n}: white at "
                 f"{100 * D.BRIGHT_PRESETS[p.preset]:.0f}% of the raw range{end}{df}",
                 kind="bright")

    def trace_units(self, step: int):
        self.panels.cycle_units(step)
        self._redraw()
        self.say(f"trace units: {D.UNIT_NAMES[self.panels.units]}", kind="units")

    def colour_map(self, step: int):
        self.panels.cycle_cmap(step)
        self._redraw()
        self.say(f"colour map: {self.panels.cmap}", kind="cmap")

    def signal_image(self):
        mode = self.panels.toggle_sig()
        if mode is None:
            self.say({"cn": "this session has no usable pnr.mat: only Cn to show there",
                      "pnr": "this session has no usable Cn.mat: only peak-to-noise to show there",
                      "eta": "this session has neither Cn.mat nor pnr.mat"}[self.panels.sig_mode],
                     kind="sig")
            return
        self._redraw()
        self.say("under the footprint: " + {"cn": "correlation image (Cn)",
                                            "pnr": "peak-to-noise image (PNR)"}[mode], kind="sig")

    def explain_numbers(self):
        self.explain = not self.explain
        self._side()
        if self.explain:
            self.txt.yview_moveto(0.0)
            self.say("statistics: what each number means is written under it (the panel "
                     "scrolls with the mouse wheel); h again for the short list", kind="explain")
        else:
            self.say("statistics: short list", kind="explain")

    def kept_ranges(self):
        if self.ref is None:
            self.say("no kept-cell ranges for this session's area (they are measured on "
                     "labelled sessions; see agent/review_stats_reference.py)", kind="ref")
            return
        self.show_ref = not self.show_ref
        self._side()
        self.say(f"kept-cell ranges ({self.ref.area}, {self.ref.n_sessions} labelled sessions) "
                 + ("shown: [a to b] = 9 in 10 kept cells; LOW / HIGH = outside it where "
                    "deleted candidates are common" if self.show_ref else "hidden"), kind="ref")

    def _on_key(self, event):
        ks, ch = event.keysym, event.char
        if self.handle_key(ks, ch):
            return
        if not self.has_set():
            if ch == "q":
                self.quit()
            return
        if ch and ch.isdigit():
            self.digits += ch
            self.say(f"jump to candidate: {self.digits}  (Enter to go, Esc to cancel)",
                     kind="digits")
            return
        if ks == "Return":
            if self.digits:
                n, self.digits = int(self.digits), ""
                self.jump(n)
            else:
                self.next()
            return
        if ks == "Escape":
            if self.digits:
                self.digits = ""
                self.say("jump cancelled", kind="digits")
            return
        self.digits = ""
        if ch == "k":
            self.mark(D.KEEP)
        elif ch == "d":
            self.mark(D.DELETE)
        elif ch == "m":
            self.mark(D.MOTION)
        elif ks == "Right":
            self.next()
        elif ks == "Left" or ch == "b":
            self.back()
        elif ch == "u":
            self.undo()
        elif ch == "n" or ks == "bracketright":
            self.transient(+1)
        elif ch == "N" or ks == "bracketleft":
            self.transient(-1)
        elif ch == "p" or ks == "space":
            self.playing = not self.playing
        elif ks == "comma":
            self.step(-1)
        elif ks == "period":
            self.step(+1)
        elif ch == "v":
            self.panels.set_view("df" if self.panels.view == "raw" else "raw")
            self._redraw()
        elif ch == "y":
            self.trace_units(+1)
        elif ch == "Y":
            self.trace_units(-1)
        elif ch == "f":
            self.colour_map(+1)
        elif ch == "F":
            self.colour_map(-1)
        elif ch == "r":
            self.signal_image()
        elif ch == "z":
            self.zoom(+1)
        elif ch == "Z":
            self.zoom(-1)
        elif ks in ("equal", "plus"):
            self.brightness(+1)
        elif ks == "minus":
            self.brightness(-1)
        elif ch == "i":
            self.panels.cycle_background()
            self._redraw()
        elif ch == "a":
            self.fov_zoom(0)
        elif ch == "h":
            self.explain_numbers()
        elif ch == "H":
            self.kept_ranges()
        elif ch == "o":
            self.panels.toggle_contours()
            self._redraw()
        elif ch == "q":
            self.quit()
        elif ch in NOT_IN_VIEWER:
            self.say(NOT_IN_VIEWER[ch])

    # ------------------------------------------------------------------- exit
    def quit(self):
        if self.closing:
            return
        self.closing = True
        self.stop.set()
        self.pool.shutdown(wait=False, cancel_futures=True)
        try:                       # timers still pending would fire into a destroyed window
            for after_id in self.root.tk.splitlist(self.root.tk.call("after", "info")):
                self.root.after_cancel(after_id)
        except Exception:
            pass
        try:
            self.root.destroy()
        finally:
            self.movie.close()

    def run(self):
        self.root.mainloop()

    # -------------------------------------------------------------- selfcheck
    def _run_selfcheck(self):
        """Scripted pass through the window's code paths with the window hidden:
        timings and snapshots, then exit.  Used to verify without a human."""
        from pathlib import Path
        out = Path(self.selfcheck)
        out.mkdir(parents=True, exist_ok=True)
        rep = []
        root = self.root

        def pump(sec):
            end = time.time() + sec
            while time.time() < end:
                root.update()
                time.sleep(0.01)

        try:
            pump(0.3)
            w, h = self.canvas.get_width_height()
            rep.append(f"canvas {w} x {h} px")
            import tkinter.font as tkfont
            ls = tkfont.Font(font=self.txt["font"]).metrics("linespace")
            need = self.m.stats_text(self.pos).count("\n") + 1
            # a hidden window is never laid out, so work from the requested sizes:
            # everything but the statistics box is packed first and gets its height
            fixed = 0
            for wdg in self.side.pack_slaves():
                if wdg is self.txt:
                    continue
                pad = wdg.pack_info()["pady"]
                pad = sum(int(v) for v in pad) if isinstance(pad, tuple) else 2 * int(pad)
                fixed += wdg.winfo_reqheight() + pad
            n_st = sum(1 for lst in self.m.stacked if lst)
            rep.append(f"outlines lying on another one (>= 10% of the smaller outline shared): "
                       f"{n_st} of {self.sess.K} candidates")
            rep.append(f"text output under the figure: {LOG_LINES} lines, needs "
                       f"{self.log.winfo_reqheight() + 10} px of the {WIN_H} px height; first "
                       f"line: {self._log_lines[0]}")
            rep.append(f"side panel (requested sizes, window {WIN_W} x {WIN_H}): key list "
                       f"{self.lbl_help.winfo_reqwidth()} x {self.lbl_help.winfo_reqheight()} px "
                       f"of {SIDE_W - 16} wide; everything but the statistics {fixed} px; "
                       f"statistics box gets {WIN_H - fixed} px = {(WIN_H - fixed) // ls} "
                       f"lines of {ls} px, this candidate needs {need}")
            t = time.time()
            self._redraw()
            rep.append(f"full redraw {1000 * (time.time() - t):.0f} ms")
            n = len(self.panels.clip_disp)
            t = time.time()
            for i in range(60):
                self.fi = i % n
                self._blit()
            ms = 1000 * (time.time() - t) / 60
            rep.append(f"blit {ms:.1f} ms per frame ({1000 / ms:.0f} fps possible, "
                       f"target {D.PLAY_FPS})")
            t = time.time()
            self.next()
            rep.append(f"next candidate {1000 * (time.time() - t):.0f} ms")
            t = time.time()
            self.transient(+1)
            rep.append(f"next transient {1000 * (time.time() - t):.0f} ms")
            self.back()
            pump(4.0)                                # let the event image arrive
            rep.append(f"event images ready: {sorted(self.m.eta)[:6]}")
            if self.m.field_state == "pending":
                t = time.time()
                while (self.m.disturbance is None and self.m.field_state == "pending"
                       and time.time() - t < 300):
                    pump(0.5)
                done = self.m.disturbance is not None
                rep.append(f"whole-field scan {'done' if done else 'NOT finished'} after "
                           f"{time.time() - t + 4.7:.0f} s")
                if done:
                    z = self.m.field_z
                    from .stats import FIELD_Z
                    hi = z >= FIELD_Z
                    runs = int((np.diff(np.r_[0, hi.astype(int)]) == 1).sum())
                    rep.append(f"  whole-field change score: {int(hi.sum())} frames "
                               f"({100 * hi.mean():.2f}%) at or above {FIELD_Z:.0f}, in {runs} "
                               f"runs; largest {float(z.max()):.0f} at frame {int(z.argmax())}")
                    share = self.m.tab["field_share"]
                    rep.append(f"  cells with any event at a whole-field change: "
                               f"{int(np.nansum(share > 0))} of {self.sess.K}")
            self.fi = min(D.CLIP_PRE + 2, len(self.panels.clip_disp) - 1)
            self.panels.show_frame(self.fi)
            self.panels.snapshot(out / "view_raw.png")
            self.panels.set_view("df")
            self.panels.show_frame(self.fi)
            self.panels.snapshot(out / "view_df.png")
            self.panels.set_view("raw")
            for name in D.CMAP_NAMES[1:]:
                self.panels.cycle_cmap(+1)
                self.panels.show_frame(self.fi)
                self.panels.snapshot(out / f"view_{name}.png")
            self.panels.cycle_cmap(+1)               # back to grey
            for name in D.TRACE_UNITS[1:]:
                self.panels.cycle_units(+1)
                self.panels.show_frame(self.fi)
                self.panels.snapshot(out / f"view_units_{name}.png")
            self.panels.cycle_units(+1)              # back to the default
            if self.panels.toggle_sig() is not None:     # Cn -> peak-to-noise
                self.panels.snapshot(out / "view_pnr.png")
                self.panels.toggle_sig()
            self.panels.set_zoom(+2)
            self.panels.show_frame(self.fi)
            self.panels.snapshot(out / "view_zoom.png")
            self.panels.set_zoom(-2)
            for key in ("k", "d", "m"):
                self.mark({"k": D.KEEP, "d": D.DELETE, "m": D.MOTION}[key])
            rep.append(f"marks after k, d, m: {self.m.counts()}")
            self.undo()
            rep.append(f"after undo: {self.m.counts()}, at position {self.pos + 1}")
            # the key handler itself, driven with synthetic key events
            from types import SimpleNamespace as Ev

            def key(keysym, char=""):
                self._on_key(Ev(keysym=keysym, char=char))

            self.goto(0)
            key("Right")
            key("Return")
            ok = [self.pos == 2]
            key("b", "b")
            key("Left")
            ok.append(self.pos == 0)
            target = int(self.sess.cand_no[min(7, self.sess.K - 1)])
            for ch in str(target):
                key(ch, ch)
            key("Return")
            ok.append(int(self.sess.cand_no[self.pos]) == target)
            key("9", "9")
            key("Escape")
            key("Return")                      # buffer was cleared: Enter means next
            ok.append(int(self.sess.cand_no[self.pos]) != 9 or target + 1 == 9)
            t0 = self.ti
            key("n", "n")
            key("bracketright", "]")
            key("N", "N")
            ok.append(self.ti == (t0 + 1) % len(self.m.transients[self.pos][0]))
            key("space", " ")
            ok.append(self.playing is False)
            f0 = self.fi
            key("period", ".")
            key("period", ".")
            key("comma", ",")
            ok.append(self.fi == f0 + 1)
            key("v", "v")
            ok.append(self.panels.view == "df")
            key("v", "v")
            key("equal", "=")
            ok.append(self.panels.preset == D.BRIGHT_DEFAULT + 1 and "brightness" in self.last_msg)
            key("minus", "-")
            key("minus", "-")
            ok.append(self.panels.preset == D.BRIGHT_DEFAULT - 1)
            key("equal", "=")
            ok.append(self.panels.view == "raw" and self.panels.preset == D.BRIGHT_DEFAULT)
            key("i", "i")
            key("o", "o")
            ok.append(self.panels.show_contours is False)
            key("o", "o")
            key("f", "f")
            ok.append(self.panels.cmap == D.CMAP_NAMES[1])
            key("F", "F")
            ok.append(self.panels.cmap == D.CMAP_NAMES[0])
            key("y", "y")
            ok.append(self.panels.units == D.TRACE_UNITS[1])
            key("Y", "Y")
            ok.append(self.panels.units == D.TRACE_UNITS[0])
            key("z", "z")
            self._on_scroll(Ev(inaxes=self.panels.ax_clip, button="up"))
            ok.append(self.panels.zoom == 2)
            self._on_scroll(Ev(inaxes=self.panels.ax_ctx, button="up"))   # not the clip
            key("Z", "Z")
            self._on_scroll(Ev(inaxes=self.panels.ax_clip, button="down"))
            ok.append(self.panels.zoom == 0)
            key("c", "c")
            ok.append("score" in self.last_msg)
            mode0 = self.panels.sig_mode
            key("r", "r")
            if len(self.panels.sig_modes) > 1:
                ok.append(self.panels.sig_mode != mode0 and "footprint" in self.last_msg)
                key("r", "r")
            ok.append(self.panels.sig_mode == mode0)
            # clicks on stacked outlines: every candidate at the point is named,
            # and a second click at the same point steps to the other one
            pair = next(((k, lst[0]["j"]) for k, lst in enumerate(self.m.stacked) if lst), None)
            if pair is not None:
                a, b = pair
                both = np.intersect1d(self.m.outline_px[a], self.m.outline_px[b])
                row, col = divmod(int(both[len(both) // 2]), self.sess.d2)
                self.goto(a)
                ok.append(self.m.stacked_line(a) != "" and self.last_msg == self.m.stacked_line(a))
                self._on_click(Ev(inaxes=self.panels.ax_fov, xdata=float(col), ydata=float(row)))
                na, nb = (f"#{int(self.sess.cand_no[i])} " for i in (a, b))
                first = self.pos
                ok.append(na in self.last_msg and nb in self.last_msg and first != a)
                rep.append("  click on stacked outlines: " + self.last_msg)
                n_here = len(self.m.cells_at(row, col))
                for _ in range(n_here - 1):
                    self._on_click(Ev(inaxes=self.panels.ax_ctx, xdata=float(col), ydata=float(row)))
                ok.append(self.pos == a)
            else:
                rep.append("  no stacked outlines in this session: click test on one cell only")
            c0 = self.m.cents[0]
            self._on_click(Ev(inaxes=self.panels.ax_fov, xdata=float(c0[1]), ydata=float(c0[0])))
            ok.append(f"#{int(self.sess.cand_no[0])} " in self.last_msg)
            self._on_click(Ev(inaxes=self.panels.ax_fov, xdata=0.0, ydata=0.0))
            ok.append("no outline" in self.last_msg)
            before = self.m.counts()
            key("m", "m")
            key("u", "u")
            ok.append(self.m.counts() == before)
            # statistics panel: explanations (h) and kept-cell ranges (H)

            def panel():
                return self.txt.get("1.0", "end")

            n0 = panel().count("\n")
            key("h", "h")
            ok.append(self.explain and panel().count("\n") > n0 + 40 and "noise SD" in panel()
                      and bool(self.txt.tag_ranges("note")))
            key("h", "h")
            ok.append(not self.explain and panel().count("\n") == n0)
            if self.ref is not None:
                ok.append("[" in panel())
                key("H", "H")
                ok.append("[" not in panel() and "hidden" in self.last_msg)
                key("H", "H")
                ok.append("[" in panel() and "shown" in self.last_msg)
                n_warn = sum(1 for k in range(self.sess.K)
                             for _, tag in self.m.stats_rows(k, ref=self.ref) if tag == "warn")
                rep.append(f"  kept-cell ranges: {self.ref.area}, {self.ref.n_sessions} sessions; "
                           f"{n_warn} values marked LOW / HIGH over {self.sess.K} candidates")
            else:
                key("H", "H")
                ok.append("no kept-cell ranges" in self.last_msg)
                rep.append("  kept-cell ranges: none for this session")
            rep.append(f"key handler: {sum(ok)} of {len(ok)} checks passed"
                       + ("" if all(ok) else f"  FAILED: {ok}"))

            self.jump(int(self.sess.cand_no[min(5, self.sess.K - 1)]))
            self.panels.cycle_background()
            self.panels.step_preset(+1)
            self.clip_at(self.sess.T // 2)
            self.step(+1)
            self._redraw()
            self.panels.snapshot(out / "view_marks.png")
            (out / "side_panel.txt").write_text(
                self.var_pos.get() + "\n" + self.var_counts.get() + "\n\n"
                + self.m.stats_text(self.pos) + "\n", encoding="ascii", errors="replace")
            (out / "side_panel_explained.txt").write_text(
                "\n".join(f"{tag:5s}| {text}" for text, tag in self.m.stats_rows(
                    self.pos, ref=self.ref, explain=True)) + "\n",
                encoding="ascii", errors="replace")
            (out / "text_output.txt").write_text("\n".join(self._log_lines) + "\n",
                                                 encoding="ascii", errors="replace")
            rep.append("selfcheck finished without an exception")
        except Exception:
            import traceback
            rep.append("SELFCHECK FAILED\n" + traceback.format_exc())
        (out / "selfcheck.txt").write_text("\n".join(rep) + "\n", encoding="ascii",
                                           errors="replace")
        print("\n".join(rep))
        self.quit()
