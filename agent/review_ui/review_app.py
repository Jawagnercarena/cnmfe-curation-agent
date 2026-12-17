"""
review_app.py -- the review window driven by the engine.

The engine (CNMFe_final_save.m under matlab -batch, or fake_engine.FakeEngine)
keeps the step sequence.  This window polls <session>/.review_ui/ for its
requests (protocol.py) and shows each one:

    ask    a card with the script's own question and buttons.  The 'Final
           Check' question comes with the neuron set that 'Save now' would
           save: the window loads it behind the card, and 'Look at them first'
           puts the card aside so that the set can be gone through and cells
           marked (the final look); e brings the card back.  Marks made there
           go to MATLAB through the script's own 'Delete neurons' step, whose
           pass the window answers by itself
    pass   the neurons of that pass in the viewer panels; k / d / m mark them,
           s / t split or trim a footprint with an outline drawn on the clip
           panel, e ends the pass, and only then does anything go to MATLAB
    merge  the merge step, on a screen of its own (merge_panels.py, laid out
           like the MATLAB merge figure): cells are picked by a click on the
           field (or a suggested pair with x), Enter makes the picked cells one
           group, e finishes
    done   a closing card

The window only draws and collects.  A split, a trim and a merged neuron are
computed by MATLAB (review_engine/AcornReviewUI.m) with the statements of
viewNeurons.m and cnmfe_manual_merge_merge_neurons.m; what is shown here before
that is a preview.

Every mark, split, trim and merge group is appended to a journal file as it is
made, and a window that opens on a request that already has a journal restores
them.  (Opening a second window on a running engine is not built yet, so for
now a pass that is open when the window closes has to be done again.)  Nothing
here writes outside the .review_ui folder.
"""
from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp

from . import contours as _contours
from . import display as D
from . import engine as E
from . import orient, protocol
from .app import ViewerApp
from .merge_panels import MergePanels
from .model import ReviewModel

ACTIONS = {D.UNDECIDED: "undecided", D.KEEP: "keep", D.DELETE: "delete", D.MOTION: "motion"}
CODES = {v: k for k, v in ACTIONS.items()}
VIEW_NAMES = {"footprint": "footprint", "video": "video"}
NEXT_PHASE = {
    "c": "classifier score reveal: not built yet",
    "w": "before / after an update: not built yet",
    "D": "delete all from here: not built yet",
}
# keys that still work while an outline is being drawn (looking, not deciding)
DRAW_PASS_KEYS = {"comma", "period", "equal", "plus", "minus", "space"}
DRAW_PASS_CHARS = set("zZvfFioyYrhHpa")
HELP = """\
k d m      keep / delete / motion
s t T      split / trim / trim cancel
e          end the pass (or the merge step)
Enter ->   next    b <-  back    12 Enter  jump
u          undo the last mark, split or trim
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
MERGE_HELP = """\
MERGE STEP
click      pick the cell there (never unpicks);
           same spot again: the next cell there
r-click    unpick the cell there
wheel      zoom the field (on the traces: time)
a          zoom all the way out      z Z  in / out
x  X       next / previous suggested pair
Enter      merge the picked cells (first survives)
Esc        clear the picks
u          undo the last pick, or the last group
t          traces: overlaid <-> stacked
i  o       field image / other outlines on, off
mouse      over the field: lights up the outline there
e          finish the merge step
q          quit"""
CARD_GUARD = 0.6      # seconds a new card ignores number keys (a stray keypress)
# Questions whose answer cannot be taken back, by the request's key: their cards
# take no number key at any age, only a click.  (A number typed for "jump to
# candidate" while MATLAB computes must never be able to answer them.)
MOUSE_ONLY_ASKS = ("final_check", "existing_review")
WEAK_SIM = 0.60       # below this a footprint counts as reshaped by an update
LIKE_MIN = 0.60       # footprint cosine from which a reshaped cell is said to look like a deleted one
# A cell counts as TAKEN OVER when it matches a cell deleted in this review by
# this much more than it matches its own footprint as last gone through.  It is
# the case the similarity alone misses: two candidates that overlapped from the
# start, one deleted, and the kept one moved onto its signal while its own
# similarity stayed high (second real pass, 2026-12-16: #135 took over the
# motion-deleted #205 at similarity 0.81; match 0.95 to #205 against 0.81 to
# itself).  0.10 on both recorded real passes (18 requests that came with a
# neuron set): it names that case the first time it could and the first
# pass's #137, and two further cells (#134 and #145, own match 0.53 and 0.17);
# 0.15 misses #135 at first, 0.05 adds near-duplicates that drifted.
TAKEN_MARGIN = 0.10
LOOK_BUTTON = "Look at them first"     # on the Final Check card: puts the card aside (the final look)
LOOK_NO_EDIT = ("final look: cells are marked here with k / d / m (u undoes); a split or a trim "
                "is made in a pass -- e, then 'Delete neurons' with no mark pending")
APPLY_BUTTON = "Delete neurons"        # the script's button that applies the marks of a look


def find_reshaped(d, state, seq, weak_sim=WEAK_SIM, like_min=LIKE_MIN, margin=TAKEN_MARGIN) -> dict:
    """The cells of the neuron set `state` (request `seq` in the protocol
    folder `d`) that the notice names: column index -> {"sim", "like", "own",
    "taken"} (ReviewApp._find_reshaped says what these are; like carries the
    deleted neuron's "id").  No window needed: the rule can be replayed on a
    recorded review."""
    A = sp.csc_matrix(state["A"])
    K = A.shape[1]
    ids = [int(i) for i in state["ids"]]
    sim = np.asarray(state["sim"], np.float64)
    here = set(ids)
    gone = [g for g in protocol.deleted_before(d, seq)
            if g["id"] not in here and g["A"].shape[0] == A.shape[0]]
    na = np.sqrt(np.asarray(A.multiply(A).sum(axis=0)).ravel())
    best_cos = np.full(K, -1.0)
    best_j = np.full(K, -1)
    if gone and K:
        G = sp.hstack([g["A"] for g in gone]).tocsc()
        ng = np.sqrt(np.asarray(G.multiply(G).sum(axis=0)).ravel())
        ok = (na[:, None] > 0) & (ng[None, :] > 0)
        cos = np.where(ok, np.asarray((A.T @ G).todense())
                       / np.where(ok, na[:, None] * ng[None, :], 1.0), -1.0)
        best_j = cos.argmax(axis=1)
        best_cos = cos[np.arange(K), best_j]
    own = np.full(K, np.nan)
    ref = protocol.last_pass_state(d, seq) if gone else None
    if ref is not None and ref["A"].shape[0] == A.shape[0]:
        col = {ident: j for j, ident in enumerate(ref["ids"])}
        R = ref["A"]
        nr = np.sqrt(np.asarray(R.multiply(R).sum(axis=0)).ravel())
        for k, ident in enumerate(ids):
            j = col.get(ident)
            if j is not None and na[k] > 0 and nr[j] > 0:
                own[k] = float(A[:, k].multiply(R[:, j]).sum()) / (na[k] * nr[j])
    out = {}
    for k in range(K):
        weak = bool(sim[k] < weak_sim)
        taken = bool(best_cos[k] >= like_min and np.isfinite(own[k])
                     and best_cos[k] - own[k] >= margin)
        if not (weak or taken):
            continue
        like = None
        if best_cos[k] >= like_min:
            g = gone[int(best_j[k])]
            like = {"id": int(g["id"]), "cos": float(best_cos[k]), "view": g["view"],
                    "motion": g["motion"]}
        out[k] = {"sim": float(sim[k]), "like": like,
                  "own": float(own[k]) if np.isfinite(own[k]) else None, "taken": taken}
    return out


class ReviewApp(ViewerApp):
    BANNER = "REVIEW - waiting for MATLAB"
    TITLE = "ACORN review"
    HELP_TEXT = HELP
    @property
    def LAST_MSG(self):
        if self.mode == "look":
            return "that was the last neuron of the set: e brings the Final Check question back"
        return "that was the last neuron of this pass: press e to end the pass"

    def __init__(self, session_dir, folder, movie, mstats,
                 Cn=None, pnr=None, pnr_factor=1, proc=None, log_path=None, fake=None,
                 autopilot=None, field_scan=True, hidden=False, ref=None, winlog=None):
        """folder: the protocol folder (<session>/.review_ui, or a temp folder
        with the stand-in engine).  proc: the launcher process this window
        started (None when attaching to a running engine).  fake: a FakeEngine
        thread instead of MATLAB.  autopilot: a scripted.py spec that drives the
        window's own handlers with the window hidden (tests)."""
        self.session_dir = Path(session_dir)
        self.d = Path(folder)
        self.number_of_id, self.n_candidates = None, 0     # set at the first pass
        self.base_Cn, self.base_pnr, self.base_pnr_factor = Cn, pnr, pnr_factor
        self.proc, self.fake = proc, fake
        self.tail = E.LogTail(log_path) if log_path else None
        self.token = protocol.current_token(self.d)    # the engine this window serves
        self.auto = dict(autopilot) if autopilot else None
        self.auto_n_ask = self.auto_n_pass = self.auto_n_merge = self.auto_n_look = 0
        self.draw = None               # an outline being drawn: {kind, k, pts, dragging, mask}
        self.sel: list = []            # merge step: cells picked, in pick order
        self.groups: list = []         # merge step: groups made, each a list of cells
        self.sugg: list = []           # merge step: suggested pairs (a, b, overlap, r)
        self.sugg_i = -1
        self.dots: list = []           # merge step: where the clicks landed, (x, y)
        self.merge_stacked = False     # merge step: picked traces stacked (key t), kept across steps
        self._hover_t = 0.0            # merge step: when the outline under the mouse was last looked up
        self.mode = "waiting"          # waiting | ask | look | pass | merge | failed | done | dead
        self.look = None               # the set shown with a 'Final Check' question: {seq, K, first}
        self.failed = None             # mode 'failed': {req, text} of the request that did not open
        self.req = None
        self.state = None
        self.journal = None
        self.card = None
        self.seen_seq = 0
        self.exit_code = 1
        self.done_req = None
        self.orientation_checked = False
        self.last_ask = None           # (key, answer) of the question answered last
        self.reshaped: dict = {}       # pass: cell -> what an update did to its footprint
        self.report: list = []         # what happened, for the autopilot's caller
        self._beat = 0.0
        self._alive_check = 0.0
        self._alive_cached = True
        self._closing_after_done = False
        super().__init__(None, movie, mstats, None, field_scan=field_scan,
                         name=self.session_dir.name, hidden=hidden or bool(autopilot),
                         ref=ref, winlog=winlog)
        for i, col in enumerate(D.PICK_COLOURS):       # the picked cells in the side list
            self.txt.tag_configure(f"pick{i}", foreground=col)
        # the merge step's buttons; they take the place of keep / delete / motion
        row = self.row_merge = self.tk.Frame(self.btn_holder, bg=D.FIG_BG)
        for text, fn in (("merge (Enter)", self._merge_group), ("clear (Esc)", self._merge_clear),
                         ("undo (u)", self._merge_undo), ("zoom out (a)", self._merge_zoom_out),
                         ("FINISH (e)", self._ask_end_merge)):
            self.tk.Button(row, text=text, command=lambda fn=fn: self._merge_button(fn),
                           bg="#2a2a2a", fg=D.FG, relief="flat", activebackground="#3a3a3a",
                           activeforeground=D.FG, font=("Segoe UI", 9),
                           takefocus=0).pack(side="left", padx=2)
        self._merge_ui_on = False
        self.say("waiting for MATLAB: it loads the review set and the movie first "
                 "(on a full session that takes a while). Its messages appear here.")
        self.root.after(150, self._engine_poll)

    # ------------------------------------------------------------ engine state
    def engine_alive(self) -> bool:
        if self.fake is not None:
            return self.fake.is_alive()
        if self.proc is not None:
            return self.proc.poll() is None
        if time.time() - self._alive_check > 3.0:      # attached: look the pid up
            self._alive_check = time.time()
            eng = protocol.read_engine(self.d)
            self._alive_cached = bool(eng and E.pid_is_matlab(eng.get("pid")))
        return self._alive_cached

    def _engine_poll(self):
        if self.closing:
            return
        try:
            now = time.time()
            if now - self._beat > 2.0:
                protocol.touch_window_alive(self.d)
                self._beat = now
            if self.tail is not None:
                lines = [ln.strip() for ln in self.tail.read() if ln.strip()]
                for ln in lines[-4:]:
                    self.say("MATLAB: " + ln[:300], kind="matlab" if ln.startswith("  ") else None)
            if self.mode == "waiting":
                req = protocol.pending_request(self.d, token=self.token)
                if req is not None and req["seq"] > self.seen_seq:
                    self._open_request(req)
            if self.mode not in ("done", "dead") and not self.engine_alive():
                req = protocol.pending_request(self.d, token=self.token)     # a 'done' written just before it ended
                if req is not None and req["kind"] == "done" and req["seq"] > self.seen_seq:
                    if self.mode != "failed":          # 'failed': its card is up, no retry by itself
                        self._open_request(req)
                else:
                    self._engine_ended()
            if self.mode == "done" and self._closing_after_done and not self.engine_alive():
                self._finish_autopilot()
                return
        except Exception as exc:                       # shown, never swallowed
            import traceback
            self.say(f"WINDOW ERROR: {type(exc).__name__}: {exc}")
            self.report.append("ERROR\n" + traceback.format_exc())
            if self.auto is not None:
                self.exit_code = 1
                ViewerApp.quit(self)
                return
        self.root.after(150, self._engine_poll)

    def _open_request(self, req):
        """Hand a request to its handler.  It counts as seen only once the
        handler has returned.  One that failed to show stays the pending
        request, and the person at the window gets a card to try it again or to
        stop MATLAB -- not a window that says it is waiting for MATLAB while
        MATLAB waits for the window.  A scripted run has nobody to click: there
        the error goes up to _engine_poll, which ends the run with exit code 1."""
        try:
            self._begin_request(req)
        except Exception as exc:
            if self.auto is not None:
                raise
            self._request_failed(req, exc)
            return
        self.failed = None
        self.seen_seq = req["seq"]

    def _begin_request(self, req):
        kind = req["kind"]
        self.req = req
        if kind == "ask":
            self._show_ask(req)
        elif kind == "pass":
            self._start_pass(req)
        elif kind == "merge":
            self._start_merge(req)
        elif kind == "done":
            self._show_done(req)
        if self.auto is not None:
            self.root.after(30, self._autopilot)

    def _request_failed(self, req, exc):
        """The handler of a request raised.  Nothing was sent to MATLAB and the
        request is not marked as seen.  While the card is up the poll does not
        look for requests (mode 'failed'), so nothing is retried by itself; the
        window's heartbeat goes on."""
        import traceback
        detail = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        text = f"{type(exc).__name__}: {exc}"
        self.report.append("ERROR\n" + detail)
        if self.winlog is not None:
            self.winlog.block(f"ERROR while showing request {req['seq']}", detail)
        self.say(f"WINDOW ERROR: {text}")
        self.mode = "failed"
        self.draw = None
        self.failed = {"req": req, "text": text}
        self.var_banner.set("REVIEW - a request from MATLAB could not be shown")
        self._show_failed()

    def _show_failed(self):
        req, text = self.failed["req"], self.failed["text"]
        what = {"ask": "a question", "pass": "a pass", "merge": "the merge step",
                "done": "the closing message"}.get(req.get("kind"), "a request")
        if len(text) > 600:
            text = text[:600] + " ..."
        self.show_card(
            "The window could not show MATLAB's request",
            f"Request {req['seq']} ({what}) failed to open:\n\n{text}\n\n"
            f"MATLAB is waiting for the answer to it; nothing was sent. 'Try again' opens "
            f"the same request once more. 'Stop MATLAB' ends the engine: its last checkpoint "
            f"stays on disk and starting the review again offers to resume from it.",
            ["Try again", "Stop MATLAB"], self._failed_choice, mouse_only=True)

    def _failed_choice(self, choice: str):
        req = self.failed["req"]
        if choice == "Try again":
            # back to waiting: the next poll finds the request still pending and
            # not seen, and runs its handler again -- once
            self.say(f"trying request {req['seq']} again")
            self.failed = None
            self._to_waiting()
        else:
            # mode stays 'failed' (nothing is opened again); the poll shows
            # "MATLAB has stopped" once the engine has ended
            self.failed = None
            self.say(E.stop(folder=self.d))
            self.report.append("stop requested by the window")
            self.var_banner.set("REVIEW - MATLAB was asked to stop")

    # ------------------------------------------------------------------- cards
    def show_card(self, title, text, buttons, callback, disabled=(), note="", default=None,
                  mouse_only=False, aside=None):
        """A question on top of the figure.  Answered by a click or by the
        number shown on the button; never by Enter, and never by closing it.
        mouse_only: answered by a click only -- its buttons show no number and
        no number key answers it, however long the card has been up.
        aside: (label, callback) of one more button, under the note and apart
        from the answers.  It is not an answer: a click on it takes the card
        down and calls the callback, and nothing goes to MATLAB."""
        tk = self.tk
        self.hide_card()
        if self.digits:                # a jump number being typed is not carried into a card
            self.say(f"jump to candidate {self.digits}: dropped, a question came up")
            self.digits = ""
        frame = tk.Frame(self.left, bg="#262626", highlightbackground=D.COL_CURRENT,
                         highlightthickness=2, padx=24, pady=18)
        tk.Label(frame, text=title, bg="#262626", fg=D.COL_CURRENT,
                 font=("Segoe UI", 15, "bold"), anchor="w", justify="left").pack(fill="x")
        tk.Label(frame, text=text, bg="#262626", fg=D.FG, font=("Segoe UI", 12),
                 wraplength=780, justify="left", anchor="w").pack(fill="x", pady=(10, 14))
        row = tk.Frame(frame, bg="#262626")
        row.pack(fill="x")
        for i, b in enumerate(buttons, 1):
            off = b in disabled
            tk.Button(row, text=b if mouse_only else f"[{i}]  {b}",
                      command=lambda b=b: self._card_choose(b),
                      bg="#3a3a3a", fg=D.FG_DIM if off else D.FG, relief="flat",
                      activebackground="#4a4a4a", activeforeground=D.FG, takefocus=0,
                      font=("Segoe UI", 12, "bold" if b == default else "normal"),
                      padx=12, pady=6).pack(side="left", padx=(0, 10))
        if note:
            tk.Label(frame, text=note, bg="#262626", fg="#E69F00", font=("Segoe UI", 10),
                     wraplength=780, justify="left", anchor="w").pack(fill="x", pady=(12, 0))
        if aside:
            tk.Button(frame, text=aside[0], command=self._card_aside,
                      bg="#2a2a2a", fg=D.COL_CURRENT, relief="flat",
                      activebackground="#3a3a3a", activeforeground=D.COL_CURRENT, takefocus=0,
                      font=("Segoe UI", 11), padx=12, pady=5).pack(anchor="w", pady=(12, 0))
        frame.place(relx=0.5, rely=0.40, anchor="center")
        self.card = {"frame": frame, "title": title, "buttons": list(buttons),
                     "disabled": set(disabled), "callback": callback, "t": time.time(),
                     "note": note, "mouse_only": bool(mouse_only), "aside": aside}

    def hide_card(self):
        if self.card is not None:
            self.card["frame"].destroy()
            self.card = None

    def _card_aside(self) -> bool:
        """The card's extra button: the card goes down, nothing is answered."""
        card = self.card
        if card is None or not card.get("aside"):
            return False
        self.hide_card()
        card["aside"][1]()
        return True

    def _card_choose(self, button: str) -> bool:
        """Answer the card.  False when there is no such button or it is off."""
        card = self.card
        if card is None or button not in card["buttons"]:
            return False
        if button in card["disabled"]:
            self.say(card["note"] or f"'{button}' is not available yet")
            return False
        self.hide_card()
        card["callback"](button)
        return True

    # -------------------------------------------------------------------- ask
    def _show_ask(self, req):
        self.mode = "ask"
        note, aside, off = "", None, ()
        if req.get("look") and not self._no_neurons(req):
            note, aside, off = self._prepare_look(req)
        else:
            self.look = None
        if self.look is None:
            self.var_banner.set("REVIEW - MATLAB asks a question")
        else:
            self.var_banner.set(f"FINAL CHECK - the {self.look['K']} neurons behind the question "
                                f"are what 'Save now' saves")
        self.show_card(req.get("title", "Question"), req.get("text", ""), req["buttons"],
                       self._answer_ask, default=req.get("default"), disabled=off,
                       mouse_only=req.get("key") in MOUSE_ONLY_ASKS, note=note, aside=aside)

    # ------------------------------------------------------------- final look
    # 'Save now' writes the neuron set as it is when the 'Final Check' question
    # comes up: nothing changes the footprints or the traces after that answer.
    # That set comes out of an update, and it used to be shown nowhere (in the
    # real pass of 2026-12-14 five of the eighteen saved neurons were not what
    # the reviewer had last seen).  The engine now exports it with the question
    # (AcornReviewUI.final_look; request field 'look').  The window loads it
    # behind the card.  'Look at them first' puts the card aside (mode 'look')
    # and the set can be gone through; e brings the card back.
    # Cells can be MARKED in the look (k / d / m, u; since 2026-12-16: in the
    # second real pass the reviewer pressed a mark key there, and the way to
    # one delete was a pass over all 53 neurons).  The engine is not changed
    # for it.  The marks are journalled under the question's number; while any
    # is pending the card offers 'Delete neurons' only.  Answering it makes
    # MATLAB open the script's own footprint pass on the very same set, and
    # the window answers that pass at once with the marks (_carried_marks):
    # no second walk through the set.  MATLAB then deletes, updates and asks
    # 'Final Check' again, with a new look.  A split or a trim is still made
    # in a pass.
    def _look_on(self) -> bool:
        """True while the panels show the set of a 'Final Check' question."""
        return self.look is not None and self.mode in ("ask", "look")

    def _prepare_look(self, req):
        """Load the set that came with this question (once per request) and
        return (note, aside) for its card.  A set that cannot be shown must not
        keep a review from being saved: the question is then asked without it,
        as before the final look existed, and the card says so."""
        seq = req["seq"]
        if self.look is None or self.look["seq"] != seq:
            try:
                self._load_look(req)
            except Exception as exc:
                if self.auto is not None:
                    raise
                import traceback
                detail = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
                self.look = None
                self.report.append("ERROR (final look)\n" + detail)
                if self.winlog is not None:
                    self.winlog.block(f"ERROR while loading the final look of request {seq}",
                                      detail)
                self.say(f"WINDOW ERROR: the set for the final look could not be shown "
                         f"({type(exc).__name__}: {exc})")
                return (f"The window could not show the set that 'Save now' would save "
                        f"({type(exc).__name__}: {exc}). The question is asked without it. "
                        f"What is on the panels is NOT that set; 'Delete neurons' opens a pass "
                        f"on it."), None, ()
        K, n = self.look["K"], len(self.reshaped)
        if n:
            order = sorted(self.reshaped, key=lambda k: self.reshaped[k]["sim"])
            names = ", ".join(f"#{int(self.sess.cand_no[k])}" for k in order[:8])
            more = f" and {n - 8} more" if n > 8 else ""
            note = (f"MATLAB's updates CHANGED {n} of these {K} footprint(s) strongly since you "
                    f"last went through them: {names}{more}. 'Save now' saves them as they are "
                    f"now. '{LOOK_BUTTON}' puts this question aside and shows them; you can "
                    f"mark cells there (k / d / m), and e brings this question back.")
        else:
            note = (f"Behind this question are the {K} neurons exactly as 'Save now' would save "
                    f"them. '{LOOK_BUTTON}' puts this question aside; you can mark cells there "
                    f"(k / d / m), and e brings this question back.")
        dele, motion = self._look_marks()
        off = ()
        if dele and APPLY_BUTTON in req.get("buttons", ()):
            no = {int(i): int(c) for i, c in zip(self.sess.ids, self.sess.cand_no)}
            names = ", ".join(f"#{no[i]}" for i in dele[:8]) + (f" and {len(dele) - 8} more"
                                                               if len(dele) > 8 else "")
            off = tuple(b for b in req["buttons"] if b != APPLY_BUTTON)
            note = (f"You marked {len(dele)} cell(s) in the look for deletion ({len(motion)} as "
                    f"motion): {names}. '{APPLY_BUTTON}' applies exactly these now: MATLAB "
                    f"deletes them and updates, with no second pass over the set. The other "
                    f"buttons are off until the marks are applied or taken back "
                    f"('{LOOK_BUTTON}', then u, or k on the cell).")
        return note, (LOOK_BUTTON, self._look_open), off

    def _look_marks(self):
        """(delete ids, motion ids) marked in the final look that is on the
        panels; the motion ids are among the delete ids, as in a pass."""
        if self.look is None or self.m is None or self.sess is None:
            return [], []
        marks, ids = self.m.marks, self.sess.ids
        dele = [int(i) for i in ids[(marks == D.DELETE) | (marks == D.MOTION)]]
        return dele, [int(i) for i in ids[marks == D.MOTION]]

    def _load_look(self, req):
        seq = req["seq"]
        self.say(f"MATLAB is at '{req.get('title')}' (request {seq}): preparing the "
                 f"{req.get('n')} neurons as they would be saved ...")
        self.root.update_idletasks()
        state, sess, model = self._load_request_set(req)
        self.state = state
        self.journal = protocol.Journal(self.d, seq)    # the marks made in this look
        self.reshaped = self._find_reshaped(state, sess, seq)
        self.draw = None
        self._merge_ui(False)
        first = min(self.reshaped) if self.reshaped else 0
        self.look = {"seq": seq, "K": sess.K, "first": first}
        self.load_set(sess, model, start=first, announce=False)
        restored = 0
        for ident, action in self.journal.replay().items():
            hit = np.flatnonzero(sess.ids == ident)
            if hit.size and action in CODES:
                model.marks[int(hit[0])] = CODES[action]
                restored += 1
        if restored:
            self.panels.update_marks()
            self._side()
        for note in sess.notes:
            self.say("NOTE: " + note)
        changed = sorted(int(sess.cand_no[k]) for k in self.reshaped)
        self.report.append(f"{seq:04d} look: K {sess.K}, changed by an update {changed}")
        self.say(f"final look: these {sess.K} neurons are the set 'Save now' saves, as MATLAB "
                 f"has it now. Cells can be marked here (k / d / m); '{APPLY_BUTTON}' then "
                 f"applies the marks without a second pass.")
        self._say_reshaped()           # last, so it is what the text shows under the card

    def _look_open(self):
        """'Look at them first' on the card: the card is put aside and the
        set can be gone through and marked."""
        self.mode = "look"
        n = len(self.reshaped)
        self.var_banner.set(f"FINAL LOOK - {self.sess.K} neurons as 'Save now' would save them: "
                            f"k / d / m mark, e brings the Final Check question back"
                            + (f"   --   {n} footprint(s) CHANGED by an update, see the text"
                               if n else ""))
        self._side()
        self.say("final look: go through the set with Enter / b, a number then Enter, or a click "
                 "on the field; mark with k / d / m (u undoes). e brings the Final Check "
                 "question back.")
        self.on_show(self.pos)         # the cell it opens on, if an update changed it

    def _answer_ask(self, choice: str):
        req = self.req
        dele, motion = self._look_marks() if (req.get("look") and self._look_on()) else ([], [])
        protocol.reply_ask(self.d, req, choice)
        self.last_ask = (req.get("key"), choice)
        self.say(f"{req.get('title')}: {choice}")
        self.report.append(f"{req['seq']:04d} ask {req.get('key')}: {choice}")
        if dele and choice == APPLY_BUTTON:
            self.say(f"the {len(dele)} cell(s) marked in the look ({len(motion)} as motion) go to "
                     f"MATLAB with the pass it opens now; the window answers that pass itself")
        self._to_waiting()

    def _to_waiting(self):
        self.mode = "waiting"
        self.draw = None
        self.var_banner.set("REVIEW - waiting for MATLAB")

    # ------------------------------------------------------------------- pass
    def _load_request_set(self, req):
        """The neuron set MATLAB exported with a pass or merge request, as
        (state, sess, model)."""
        seq = req["seq"]
        state = protocol.load_state(self.d, seq)
        if state["T"] != self.movie.T or (state["d1"], state["d2"]) != (self.movie.d1, self.movie.d2):
            raise RuntimeError(
                f"request {seq}: MATLAB's neurons are {state['d1']} x {state['d2']} x {state['T']} "
                f"but the movie here is {self.movie.d1} x {self.movie.d2} x {self.movie.T}")
        n_review = int(req.get("n_review") or (len(self.number_of_id)
                                               if self.number_of_id is not None else state["K"]))
        if self.number_of_id is None or len(self.number_of_id) != n_review:
            self.number_of_id, self.n_candidates, note = protocol.candidate_numbers(
                self.session_dir, n_review)
            if note:
                self.say("NOTE: " + note)
        sess = protocol.state_to_session(state, self.session_dir, self.number_of_id,
                                         self.n_candidates, Cn=self.base_Cn, pnr=self.base_pnr,
                                         pnr_factor=self.base_pnr_factor)
        model = ReviewModel(sess)
        model.attach_movie_stats(self.ms)
        if not self.orientation_checked:
            res = model.orientation_check(self.movie)
            self.orientation_checked = True        # only once it ran: a failed request is opened again
            verdict = {True: "OK", False: "FAILED", None: "not determined"}[res["ok"]]
            self.say(f"orientation check: {verdict} -- {res['detail']}")
            if res["ok"] is False:
                self.video_ok = False
                self.say("ORIENTATION CHECK FAILED: the video panels are switched off")
        return state, sess, model

    @staticmethod
    def _no_neurons(req) -> bool:
        """A pass or a merge step over a set with no neuron left (every one
        was deleted before).  There is nothing to show and no model can be
        built for it; the MATLAB viewer returns at once in this case."""
        try:
            return int(req.get("n", -1)) == 0
        except (TypeError, ValueError):
            return False

    def _start_pass(self, req):
        seq = req["seq"]
        view = VIEW_NAMES.get(req.get("view"), str(req.get("view")))
        if self._no_neurons(req):
            empty = {"ids": np.zeros(0, np.int64), "K": 0, "d1": self.movie.d1,
                     "d2": self.movie.d2}
            protocol.reply_pass(self.d, req, empty, [], [])
            self.say(f"MATLAB sent the {view} pass (request {seq}) with no neuron left in the "
                     f"set: nothing to review, so it was answered at once, with no delete")
            self.report.append(f"{seq:04d} pass {req.get('view')}: K 0, delete ids [], "
                               f"motion ids []")
            self._to_waiting()
            return
        self.say(f"MATLAB sent the {view} pass (request {seq}): preparing {req.get('n')} neurons ...")
        self.root.update_idletasks()
        state, sess, model = self._load_request_set(req)
        self.state = state
        self.look = None
        self.journal = protocol.Journal(self.d, seq)
        self.reshaped = self._find_reshaped(state, sess, seq)     # before load_set: it shows a cell
        self.mode = "pass"
        self.draw = None
        self._merge_ui(False)
        self.load_set(sess, model, announce=False)
        restored = 0
        for ident, action in self.journal.replay().items():
            hit = np.flatnonzero(sess.ids == ident)
            if hit.size and action in CODES:
                model.marks[int(hit[0])] = CODES[action]
                restored += 1
        n_edit = 0
        for kind, ident, px in self.journal.replay_edits():
            hit = np.flatnonzero(sess.ids == ident)
            if not hit.size:
                continue
            mask = orient.matlab_index_to_mask(px, sess.d1, sess.d2) if px else None
            model.add_edit(kind, int(hit[0]), mask)
            n_edit += 1
        for k in sorted({e["k"] for e in model.edits}):
            self.panels.refresh_edits(k)
        if restored or n_edit:
            self.panels.update_marks()
            self._side()
            self._redraw()
            self.say(f"restored {restored} mark(s) and {n_edit} split / trim step(s) made on "
                     f"this pass before the window was closed")
        for note in sess.notes:
            self.say("NOTE: " + note)
        carried = {} if (restored or n_edit) else self._carried_marks(req, sess)
        if carried:
            # the marks of the final look: this pass is the script's way to apply them
            for ident in sorted(carried):
                k = int(np.flatnonzero(sess.ids == ident)[0])
                model.marks[k] = CODES[carried[ident]]
                self.journal.append(ident, carried[ident], number=int(sess.cand_no[k]),
                                    source=f"final look, request {seq - 1}")
            self.panels.update_marks()
            self._side()
            self._redraw()
            mo = sorted(i for i, a in carried.items() if a == "motion")
            self.say(f"the {len(carried)} cell(s) marked in the final look ({len(mo)} as motion) "
                     f"go to MATLAB now: this {view} pass is answered by itself, there is no "
                     f"second walk through the set")
            self.report.append(f"{seq - 1:04d} look: marked delete ids {sorted(carried)}, motion "
                               f"ids {mo} -> pass {seq} answered at once")
            self._end_pass_choice("End the pass")
            return
        self._pass_banner()
        self.say(f"{view} pass: {sess.K} neurons. Mark with k / d / m, split or trim with "
                 f"s / t; e ends the pass and sends everything to MATLAB (unmarked neurons "
                 f"are kept).")
        self._say_reshaped()           # last, so it is what the text shows when the pass opens

    def _carried_marks(self, req, sess) -> dict:
        """{id: 'delete' | 'motion'}: the marks made in the final look of the
        'Final Check' question that was answered 'Delete neurons' right before
        this pass -- or {} when this pass is not that pass.  Read from the
        files (the question, its reply, its journal, its neuron set), not from
        memory, so it holds for a window that was started in between.  The
        marks are taken over only when the pass is over the very set the look
        showed; otherwise the pass opens as usual, and a line says so."""
        if req.get("view") != "footprint":
            return {}
        prev = int(req["seq"]) - 1
        try:
            preq = protocol.read_request(self.d, prev)
        except ValueError:
            return {}
        if (not preq or preq.get("kind") != "ask" or not preq.get("look")
                or preq.get("token") != req.get("token")
                or protocol.read_choice(self.d, prev) != APPLY_BUTTON):
            return {}
        marks = {int(i): a for i, a in protocol.Journal(self.d, prev).replay().items()
                 if a in ("delete", "motion")}
        if not marks:
            return {}
        try:
            look_ids = sorted(int(i) for i in protocol.load_state(self.d, prev)["ids"])
        except Exception as exc:
            self.say(f"NOTE: the set of the final look could not be read ({type(exc).__name__}); "
                     f"its {len(marks)} mark(s) are NOT applied by themselves -- mark them in "
                     f"this pass")
            return {}
        if look_ids != sorted(int(i) for i in sess.ids):
            self.say(f"NOTE: this pass is not over the set the final look showed; its "
                     f"{len(marks)} mark(s) are NOT applied by themselves -- mark them in this pass")
            return {}
        return marks

    def _pass_banner(self):
        view = VIEW_NAMES.get(self.req.get("view"), "this")
        n = len(self.reshaped)
        self.var_banner.set(f"REVIEW - {view} pass, {self.sess.K} neurons: k / d / m, "
                            f"s / t to split / trim, then e to end the pass"
                            + (f"   --   {n} footprint(s) CHANGED by an update, see the text"
                               if n else ""))

    # --------------------------------------------- footprints an update changed
    # An update re-fits every footprint to the movie.  It can move a kept cell
    # onto the signal of a neighbour the reviewer deleted (on 2026-12-14 a saved
    # neuron was, to 0.99, a cell deleted one pass earlier), and neither MATLAB
    # viewer says so.  The engine exports, per neuron, the lowest similarity of
    # its footprint to itself across the updates since the last pass; here that
    # becomes a notice, with the deleted neuron the cell now resembles.
    def _number_of(self, ident: int) -> int:
        """The window's number of an engine id (as protocol.state_to_session)."""
        n_review = len(self.number_of_id)
        ident = int(ident)
        if ident > n_review:
            return int(self.n_candidates + (ident - n_review))
        return int(np.asarray(self.number_of_id)[max(ident, 1) - 1])

    def _find_reshaped(self, state, sess, seq) -> dict:
        """cell -> {"sim", "like", "own", "taken"} for the cells of this set
        that the notice names.  Two ways in:
          weak   the engine's similarity of the footprint to itself across the
                 updates since the reviewer last went through the set is
                 below WEAK_SIM;
          taken  the footprint matches a cell deleted earlier in this review
                 (as shown in the pass that deleted it) at LIKE_MIN or more,
                 and by TAKEN_MARGIN more than it matches its OWN footprint as
                 shown in the last pass the reviewer went through.
        like: the deleted neuron the footprint resembles most, when the cosine
        reaches LIKE_MIN.  own: the match to itself as last gone through (None
        when the cell was not in that pass)."""
        try:
            found = find_reshaped(self.d, state, seq)
        except Exception as exc:       # the notice itself must not be lost to this
            found = {k: {"sim": float(sess.sim[k]), "like": None, "own": None, "taken": False}
                     for k in range(sess.K) if sess.sim[k] < WEAK_SIM}
            self.say(f"NOTE: the earlier passes could not be read ({type(exc).__name__}: {exc}); "
                     f"changed footprints are listed without the deleted cells they resemble")
        for e in found.values():
            if e["like"]:
                e["like"]["number"] = self._number_of(e["like"]["id"])
        return found

    def _reshaped_text(self, k: int) -> str:
        e = self.reshaped[k]
        text = f"#{int(self.sess.cand_no[k])}: similarity {max(e['sim'], 0.0):.2f}"
        like = e["like"]
        if like:
            how = "motion-deleted" if like["motion"] else "deleted"
            where = VIEW_NAMES.get(like["view"])
            only_taken = e.get("taken") and e["sim"] >= WEAK_SIM
            text += (f" -- it now looks {'MORE ' if only_taken else ''}like #{like['number']}, "
                     f"which you {how} in "
                     f"{'the ' + where + ' pass' if where else 'an earlier pass'} "
                     f"(footprint match {like['cos']:.2f})")
            if only_taken:
                text += f", than like itself as you last saw it ({e['own']:.2f})"
        return text

    def _say_reshaped(self):
        """The notice when a pass or a merge step opens."""
        if not self.reshaped:
            return
        order = sorted(self.reshaped, key=lambda k: self.reshaped[k]["sim"])
        only_weak = all(self.reshaped[k]["sim"] < WEAK_SIM for k in order)
        how = (f"similarity to the footprint you saw, below {WEAK_SIM}; 1 = unchanged" if only_weak
               else f"similarity to the footprint you saw below {WEAK_SIM}, or now more like a "
                    f"cell you deleted than like itself; 1 = unchanged")
        self.say(f"MATLAB's updates CHANGED {len(order)} footprint(s) strongly since you last "
                 f"went through them ({how}):")
        for k in order[:8]:
            self.say("    " + self._reshaped_text(k))
        if len(order) > 8:
            self.say(f"    ... and {len(order) - 8} more")

    def on_show(self, k: int) -> None:
        if (self.mode == "pass" or self._look_on()) and k in self.reshaped:
            self.say("CHANGED BY AN UPDATE -- " + self._reshaped_text(k))

    def can_mark(self) -> bool:
        return self.mode in ("pass", "look") and self.card is None and self.draw is None

    def on_mark(self, k: int, code: int) -> None:
        self.journal.append(int(self.sess.ids[k]), ACTIONS[code],
                            number=int(self.sess.cand_no[k]))

    def on_edit_undone(self, k: int) -> None:
        self.journal.append(int(self.sess.ids[k]), "undo_edit",
                            number=int(self.sess.cand_no[k]))

    def mark_note(self, k: int, code: int) -> str:
        """Deleting a cell that was split deletes what is left of it and
        nothing else: the parts split off are neurons of their own (in MATLAB,
        new columns at the end of the set, which a delete of this one does not
        touch).  Said every time, because it is easy to doubt."""
        n = len(self.m.splits_of(k))
        if n and code in (D.DELETE, D.MOTION):
            return (f" -- only what is left of it. The {n} part{'s' if n > 1 else ''} split "
                    f"off it stay{'' if n > 1 else 's'}: separate new neurons, shown in the "
                    f"next pass.")
        return ""

    def goto(self, pos: int):
        if isinstance(self.panels, MergePanels):   # the merge screen has no shown cell
            self.pos = int(np.clip(pos, 0, self.sess.K - 1))
            return
        if self.draw is not None:              # the buttons can move on while an outline is open
            self._draw_end()
            self.say("the outline was dropped (moved to another neuron before Enter)")
        super().goto(pos)

    # ------------------------------------------------------------ split, trim
    def start_draw(self, kind: str):
        """s / t: an outline is drawn by hand on the clip panel.
        split: what is inside becomes a NEW neuron, the cell keeps the rest.
        trim:  the cell keeps only what is inside."""
        k = self.pos
        n = int(self.sess.cand_no[k])
        self.playing = False
        self.draw = {"kind": kind, "k": k, "pts": [], "dragging": False, "mask": None}
        self.panels.set_lasso([], [])
        self.panels.show_footprint(k)
        what = ("around the part that becomes a NEW neuron (the cell keeps the rest)"
                if kind == "split" else "around the part the cell KEEPS")
        self.var_banner.set(f"REVIEW - {kind} #{n}: drag an outline on the clip panel "
                            f"{what}; Enter accepts, Esc cancels")
        self.say(f"{kind} #{n}: hold the left mouse button and drag an outline on the clip "
                 f"panel {what}. Enter accepts, Esc cancels; , and . step frames meanwhile.")
        self._redraw()

    def _draw_end(self):
        self.draw = None
        self.panels.set_lasso([], [])
        if self.mode == "pass":
            self._pass_banner()

    def _draw_cancel(self):
        k = self.draw["k"]
        self._draw_end()
        self.panels.show_footprint(k)
        self._redraw()
        self.say(f"#{int(self.sess.cand_no[k])}: outline cancelled, nothing changed")

    def finish_outline(self, pts):
        """The outline is closed (mouse released; the scripted run calls this
        directly): work out what is inside and show the preview."""
        d = self.draw
        k, kind = d["k"], d["kind"]
        n = int(self.sess.cand_no[k])
        d["mask"] = None
        if len(pts) < 3:
            self.panels.set_lasso([], [])
            self._blit()
            self.say(f"{kind} #{n}: that was a click, not an outline -- hold the button and "
                     f"drag around the part")
            return
        xs, ys = [float(q[0]) for q in pts], [float(q[1]) for q in pts]
        mask = _contours.polygon_mask(ys, xs, (self.sess.d1, self.sess.d2))
        base = self.m.current_fp(k, ("trim", None))       # what earlier splits left, untrimmed
        inside, total = float(base[mask].sum()), float(base.sum())
        problem = ""
        if inside <= 0:
            problem = "nothing of the footprint is inside that outline"
        elif kind == "split" and not (base[~mask] > 0).any():
            problem = "the whole footprint is inside that outline, so nothing would be left"
        elif not (self.m.current_fp(k, (kind, mask)) > 0).any():
            # judged by what the cell keeps after ALL its edits and this one
            # (splits first, then the trim: the order MATLAB applies them in).
            # A cell left with no pixel makes the next MATLAB update delete
            # every neuron.
            if kind == "split" and self.m.trim_of(k) is not None:
                problem = (f"with the trim already drawn for #{n}, nothing of the cell would be "
                           f"left: everything that trim keeps is inside this outline. Cancel "
                           f"the trim first (Esc, then T) or split off a smaller part")
            else:
                problem = (f"with the edits already made to #{n}, nothing of the cell would be "
                           f"left (Esc, then u takes the last edit back)")
        if problem:
            self.panels.set_lasso([], [])
            self.panels.show_footprint(k)
            self._redraw()
            self.say(f"{kind} #{n}: {problem} -- draw again, or Esc to cancel")
            return
        d["mask"] = mask
        self.panels.set_lasso(xs + xs[:1], ys + ys[:1])
        self.panels.show_footprint(k, extra=(kind, mask), note=f"preview of the {kind}")
        n_px = int((mask & (base > 0)).sum())
        share = 100.0 * inside / total
        if kind == "split":
            msg = (f"split #{n}: the {n_px} px inside the outline ({share:.0f}% of the "
                   f"footprint's weight) would become a NEW neuron with the same trace "
                   f"(dashed outline); #{n} keeps the rest.")
        else:
            msg = (f"trim #{n}: the cell would keep the {n_px} px inside the outline "
                   f"({share:.0f}% of its weight) and lose the rest.")
        self.say(msg + " Enter accepts, Esc cancels, or draw again.")
        self._redraw()

    def _draw_commit(self):
        d = self.draw
        k, kind, mask = d["k"], d["kind"], d["mask"]
        n = int(self.sess.cand_no[k])
        self.m.add_edit(kind, k, mask)
        self.journal.append(int(self.sess.ids[k]), kind, number=n,
                            px=[int(i) for i in orient.mask_to_matlab_index(mask)])
        self._draw_end()
        self.panels.refresh_edits(k)
        self._side()
        self._redraw()
        tail = ("MATLAB makes the new neuron when the pass ends; it appears in the next pass."
                if kind == "split" else "MATLAB trims the footprint when the pass ends.")
        self.say(f"#{n}: {kind} accepted ({self.m.edit_text(k)}). {tail} u takes it back.")

    def trim_cancel(self):
        k = self.pos
        n = int(self.sess.cand_no[k])
        if self.m.trim_of(k) is None:
            self.say(f"#{n} has no trim to cancel")
            return
        self.m.add_edit("trim_cancel", k)
        self.journal.append(int(self.sess.ids[k]), "trim_cancel", number=n)
        self.panels.refresh_edits(k)
        self._side()
        self._redraw()
        self.say(f"#{n}: trim cancelled")

    def _draw_key(self, ks: str, ch: str) -> bool:
        d = self.draw
        n = int(self.sess.cand_no[d["k"]])
        if ks == "Return":
            if d["mask"] is None:
                self.say(f"{d['kind']} #{n}: draw the outline on the clip panel first "
                         f"(Esc cancels)")
            else:
                self._draw_commit()
            return True
        if ks == "Escape":
            self._draw_cancel()
            return True
        if ch in ("s", "t") and ch != d["kind"][0]:
            self.start_draw("split" if ch == "s" else "trim")
            return True
        if ks in DRAW_PASS_KEYS or (ch and ch in DRAW_PASS_CHARS):
            return False                       # looking is still allowed
        self.say(f"an outline is open for the {d['kind']} of #{n}: Enter accepts it, "
                 f"Esc cancels it")
        return True

    def handle_press(self, event) -> bool:
        if self.card is not None:
            return True
        if self.draw is not None:
            d = self.draw
            if (event.inaxes is not self.panels.ax_clip or event.xdata is None
                    or getattr(event, "button", 1) not in (1, None)):
                self.say(f"the outline for the {d['kind']} is drawn on the clip panel "
                         f"(left mouse button); Esc cancels")
                return True
            had_preview = d["mask"] is not None
            d.update(pts=[(float(event.xdata), float(event.ydata))], dragging=True, mask=None)
            self.panels.set_lasso([event.xdata], [event.ydata])
            if had_preview:
                self.panels.show_footprint(d["k"])
                self._redraw()
            else:
                self._blit()
            return True
        if isinstance(self.panels, MergePanels):
            # the merge screen: every press is the merge step's.  A left press
            # on the field is a pick where the button went down, whether or
            # not the mouse moves before it comes up again.  (Dragging used to
            # draw a zoom box; a quick second click that slipped a few pixels
            # then zoomed the field instead of picking.  The wheel zooms.)
            p = self.panels
            if self.mode == "merge" and event.inaxes is p.ax_fov and event.xdata is not None:
                if getattr(event, "button", 1) == 3:
                    self._merge_unpick_at(float(event.ydata), float(event.xdata))
                else:
                    self._merge_click(float(event.ydata), float(event.xdata))
            return True
        return False

    def handle_motion(self, event) -> None:
        if isinstance(self.panels, MergePanels):
            self._merge_hover(event)
            return
        d = self.draw
        if (d is None or not d["dragging"] or event.inaxes is not self.panels.ax_clip
                or event.xdata is None):
            return
        d["pts"].append((float(event.xdata), float(event.ydata)))
        self.panels.set_lasso([q[0] for q in d["pts"]], [q[1] for q in d["pts"]])
        self._blit()

    def handle_release(self, event) -> None:
        d = self.draw
        if d is None or not d["dragging"]:
            return
        d["dragging"] = False
        self.finish_outline(d["pts"])

    def _emptied_kept(self) -> list:
        """Cells that are not marked delete or motion and that the splits and
        trims of this pass leave with no pixel.  MATLAB must never get one:
        its next update would delete every neuron.  finish_outline refuses the
        outline that would make one; edits restored from the journal do not
        pass through it, so the end of the pass looks again."""
        m = self.m
        gone = (m.marks == D.DELETE) | (m.marks == D.MOTION)
        return [k for k in sorted({e["k"] for e in m.edits})
                if not gone[k] and not (m.current_fp(k) > 0).any()]

    def _ask_end_pass(self):
        view = VIEW_NAMES.get(self.req.get("view"), "this")
        empty = self._emptied_kept()
        if empty:
            names = ", ".join(f"#{int(self.sess.cand_no[k])}" for k in empty)
            one = len(empty) == 1
            self.say(f"the pass cannot end yet: {names} would be left with an empty footprint")
            self.show_card(
                f"The {view} pass cannot end yet",
                f"{names}: the splits and trims made in this pass leave nothing of "
                f"{'this cell' if one else 'these cells'}, and "
                f"{'it is' if one else 'they are'} not marked delete. MATLAB cannot update a "
                f"neuron with an empty footprint.\n\n"
                f"Go to {'the cell' if one else 'each cell'} (type its number, then Enter) and "
                f"either delete it (d) or cancel its trim (T); u takes back the latest mark or "
                f"edit. Then press e again.", ["Back to the pass"], lambda _b: None)
            return
        c = self.m.counts()
        e = self.m.edit_counts()
        edits = ""
        if e["split"] or e["trim"]:
            edits = (f"split    {e['split']}   (each makes one new neuron, shown in the next "
                     f"pass)\ntrim     {e['trim']}\n")
            gone = (self.m.marks == D.DELETE) | (self.m.marks == D.MOTION)
            orphans = sum(len(self.m.splits_of(k)) for k in np.flatnonzero(gone))
            if orphans:
                edits += (f"         {orphans} of the new neurons were split off cells that you "
                          f"delete: they stay, only what was left of those cells goes\n")
        text = (f"delete   {c['delete'] + c['motion']}   ({c['motion']} of them as motion)\n"
                f"keep     {c['keep'] + c['undecided']}   ({c['undecided']} not marked: "
                f"they are kept, as in the MATLAB viewer)\n{edits}\n"
                f"MATLAB applies this when you end the pass; it cannot be taken back here.")
        self.show_card(f"End the {view} pass?", text, ["End the pass", "Back to the pass"],
                       self._end_pass_choice)

    def _end_pass_choice(self, choice: str):
        if choice != "End the pass":
            return
        marks, ids, m = self.m.marks, self.sess.ids, self.m
        dele = [int(i) for i in ids[(marks == D.DELETE) | (marks == D.MOTION)]]
        motion = [int(i) for i in ids[marks == D.MOTION]]
        splits = [(int(ids[e["k"]]), e["mask"]) for e in m.edits if e["kind"] == "split"]
        trims = {int(ids[k]): m.trim_of(k) for k in sorted({e["k"] for e in m.edits})
                 if m.trim_of(k) is not None}
        protocol.reply_pass(self.d, self.req, self.state, dele, motion, splits=splits,
                            trims=trims)
        edits = (f", {len(splits)} split(s), {len(trims)} trim(s)" if splits or trims else "")
        self.say(f"pass ended: {len(dele)} delete(s), {len(motion)} of them motion{edits}, "
                 f"sent to MATLAB")
        line = (f"{self.req['seq']:04d} pass {self.req.get('view')}: K {self.sess.K}, "
                f"delete ids {sorted(dele)}, motion ids {sorted(motion)}")
        if splits or trims:
            line += f", split ids {[i for i, _ in splits]}, trim ids {sorted(trims)}"
        self.report.append(line)
        self._to_waiting()

    # ------------------------------------------------------------------ merge
    # The merge step has a screen of its own (merge_panels.MergePanels), laid
    # out like the MATLAB merge figure: the field to pick on, the picked shapes,
    # the merged shape, the picked traces, the merged trace.  There is no
    # "shown cell" on it; the picks are what it is about.
    def _merge_ui(self, on: bool):
        """The side panel of the merge step: its own buttons in place of keep /
        delete / motion, its own key list in place of the review keys."""
        if on == self._merge_ui_on:
            return
        self._merge_ui_on = on
        if on:
            self.row_marks.pack_forget()
            self.row_merge.pack(fill="x")
            self.lbl_help.configure(text=MERGE_HELP)
        else:
            self.row_merge.pack_forget()
            self.row_marks.pack(fill="x")
            self.lbl_help.configure(text=self.HELP_TEXT)

    def _merge_button(self, fn):
        if self.mode == "merge" and self.card is None:
            fn()

    def _start_merge(self, req):
        seq = req["seq"]
        if self._no_neurons(req):
            protocol.reply_merge_none(self.d, req)
            self.say(f"MATLAB is at the merge step (request {seq}) with no neuron left in the "
                     f"set: nothing to merge, so it was answered at once, with no group")
            self.report.append(f"{seq:04d} merge: no groups")
            self._to_waiting()
            return
        self.say(f"MATLAB is at the merge step (request {seq}): preparing {req.get('n')} "
                 f"neurons ...")
        self.root.update_idletasks()
        state, sess, model = self._load_request_set(req)
        self.state = state
        self.look = None
        self.journal = protocol.Journal(self.d, seq)
        self.reshaped = self._find_reshaped(state, sess, seq)
        self.mode = "merge"
        self.draw = None
        self.sel, self.groups, self.sugg_i, self.dots = [], [], -1, []
        self.sugg = model.merge_suggestions()
        self._merge_ui(True)
        self.load_set(sess, model, announce=False, panels_cls=MergePanels)
        self.panels.stacked = self.merge_stacked
        restored = 0
        for g in self.journal.replay_groups():
            ks = [int(np.flatnonzero(sess.ids == i)[0]) for i in g if (sess.ids == i).any()]
            if len(ks) == len(g) and len(ks) >= 2 and not (set(ks) & self._grouped()):
                self.groups.append(ks)
                restored += 1
        self._merge_refresh()
        if restored:
            self.say(f"restored {restored} merge group(s) made before the window was closed")
        self.var_banner.set(f"REVIEW - merge step, {sess.K} neurons: click cells to pick them, "
                            f"Enter merges the picked ones, e finishes")
        self.say(f"merge step: {sess.K} neurons, {len(self.sugg)} suggested pair(s). Click the "
                 f"cells that are ONE cell (the first picked survives); the mouse wheel zooms "
                 f"the field, a shows all of it. Enter makes the picked cells a group, e finishes. "
                 f"MATLAB computes the merged neurons when you finish.")
        self._say_reshaped()

    def _grouped(self) -> set:
        return {k for g in self.groups for k in g}

    def _merge_refresh(self):
        """The screen and the side list after the picks or the groups changed.
        Every picked cell has one colour (D.pick_style, by pick order) for its
        outline, its shape and its trace; with two or more picked, the merged
        footprint and trace are previewed."""
        cells = list(self.sel)
        styles = [D.pick_style(i) for i in range(len(cells))]
        img = tr = None
        if len(cells) >= 2:
            img, tr = self.m.merge_preview(cells)
        self.panels.show_picks(cells, styles, grouped=self._grouped(), dots=self.dots,
                               merged=img, merged_trace=tr)
        self._side()
        self._redraw()

    def _cells_near(self, row: float, col: float, only=None):
        """(cells, inside): the cells whose outline contains the point, nearest
        centre first; when there is none, the one cell whose centre is nearest
        (within reach).  only: restrict to these cells."""
        m = self.m
        hits = [k for k in m.cells_at(row, col) if only is None or k in only]
        if hits:
            return hits, True
        ks = list(range(self.sess.K)) if only is None else list(only)
        dist = [(float(np.hypot(m.cents[k, 0] - row, m.cents[k, 1] - col)), k) for k in ks
                if np.isfinite(m.cents[k]).all()]
        if dist and min(dist)[0] <= max(15.0, m.diam):
            return [min(dist)[1]], False
        return [], False

    def merge_pick(self, k: int) -> bool:
        """Pick cell k (the scripted run; a click does it through _merge_click).
        False when it is picked or in a group already."""
        if k in self.sel or k in self._grouped():
            return False
        self.sel.append(int(k))
        self._merge_refresh()
        return True

    def _merge_click(self, row: float, col: float):
        """A left click on the field PICKS, and never unpicks: of the cells at
        that point, the one nearest by centre that is not picked yet.  A second
        click at the same spot therefore takes the next cell there, which is
        how a stack of outlines is picked one by one.  A dot stays where each
        click landed, as in the MATLAB merge figure."""
        no = self.sess.cand_no
        where = f"click at x {col:.0f}, y {row:.0f}"
        pool, inside = self._cells_near(row, col)
        self.dots.append((col, row))
        done = self._grouped()

        def state(k):
            return "picked" if k in self.sel else ("in a group" if k in done else "")

        free = [k for k in pool if not state(k)]
        if not free:
            self._merge_refresh()
            if not pool:
                self.say(f"{where}: no cell there")
            else:
                names = ", ".join(f"#{int(no[k])} ({state(k)})" for k in pool)
                self.say(f"{where}: nothing new to pick here -- {names}. A click never "
                         f"unpicks: right-click a picked cell (or u) takes it out.")
            return
        target = free[0]
        self.sel.append(target)
        self._merge_refresh()
        names = ", ".join(f"#{int(no[k])}" + (" (picked now)" if k == target
                                             else f" ({state(k)})" if state(k) else "")
                          for k in pool)
        head = (f"{len(pool)} outline{'s' if len(pool) > 1 else ''} here" if inside
                else "inside no outline; nearest centre")
        left = len(free) - 1
        more = f" Click again at this spot for the next ({left} left here)." if left else ""
        if len(self.sel) == 1:
            tail = " It is the survivor; pick the cell(s) to merge into it."
        else:
            ov, r = self.m.pair_numbers(self.sel[0], target)
            rr = f"{r:.2f}" if np.isfinite(r) else "--"
            tail = (f" {len(self.sel)} picked; with the survivor #{int(no[self.sel[0]])}: "
                    f"footprints overlap {100 * ov:.0f}%, trace r {rr}. Enter merges.")
        self.say(f"{where}: {head}: {names}.{more}{tail}")

    def _merge_unpick_at(self, row: float, col: float):
        """Right click: take the picked cell at that point out of the picks."""
        if not self.sel:
            self.say("right-click unpicks a picked cell; nothing is picked")
            return
        hits, _ = self._cells_near(row, col, only=self.sel)
        if not hits:
            self.say(f"right-click at x {col:.0f}, y {row:.0f}: no picked cell there")
            return
        k = hits[0]
        self.sel.remove(k)
        if not self.sel:
            self.dots = []
        self._merge_refresh()
        self.say(f"#{int(self.sess.cand_no[k])} unpicked ({len(self.sel)} picked)")

    def _merge_clear(self):
        if not self.sel and not self.dots:
            self.say("nothing is picked")
            return
        self.sel, self.dots = [], []
        self._merge_refresh()
        self.say("picks cleared")

    def _merge_suggest(self, step: int):
        if not self.sugg:
            self.say("no pair in this set reaches the suggestion thresholds "
                     "(footprints overlap 30% and trace r 0.70)")
            return
        done = self._grouped()
        n = len(self.sugg)
        for _ in range(n):
            self.sugg_i = (self.sugg_i + step) % n
            a, b, ov, r = self.sugg[self.sugg_i]
            if a not in done and b not in done:
                break
        else:
            self.say("every suggested pair has a cell that is already in a group")
            return
        # the survivor of a suggestion: the cell with the larger largest event
        z = np.nan_to_num(self.m.tab["z_max"], nan=-1.0)
        first, second = (a, b) if z[a] >= z[b] else (b, a)
        self.sel, self.dots = [first, second], []
        self.panels.fov_show_cells(self.sel)
        self._merge_refresh()
        self.say(f"suggested pair {self.sugg_i + 1} of {n}: "
                 f"#{int(self.sess.cand_no[first])} + #{int(self.sess.cand_no[second])}, "
                 f"footprints overlap {100 * ov:.0f}%, trace r {r:.2f}. Enter merges them, "
                 f"x goes to the next, Esc clears.")

    def _merge_group(self):
        if len(self.sel) < 2:
            self.say("a merge needs at least two picked cells (click cells on the field; "
                     "x takes a suggested pair)")
            return
        g = list(self.sel)
        ids, no = self.sess.ids, self.sess.cand_no
        self.groups.append(g)
        self.sel, self.dots = [], []
        self.journal.append(int(ids[g[0]]), "group", ids=[int(ids[k]) for k in g],
                            numbers=[int(no[k]) for k in g])
        self._merge_refresh()
        self.say(f"group {len(self.groups)}: #{int(no[g[0]])} takes in "
                 + ", ".join(f"#{int(no[k])}" for k in g[1:])
                 + ". MATLAB computes the merged neuron when the step is finished; u undoes.")

    def _merge_undo(self):
        if self.sel:
            k = self.sel.pop()
            if not self.sel:
                self.dots = []
            msg = f"#{int(self.sess.cand_no[k])} unpicked ({len(self.sel)} picked)"
        elif self.groups:
            g = self.groups.pop()
            self.journal.append(int(self.sess.ids[g[0]]), "undo_group")
            msg = (f"group {len(self.groups) + 1} undone "
                   f"(#{int(self.sess.cand_no[g[0]])} and {len(g) - 1} other(s))")
        else:
            self.say("nothing to undo")
            return
        self._merge_refresh()
        self.say(msg)

    def _merge_hover(self, event):
        """The outline(s) under the mouse light up, with their numbers, before
        any click: on a field where most outlines lie on another one this is
        what tells them apart.  Looked up at most 25 times a second, and drawn
        on top of the finished picture, so it costs no full redraw."""
        p = self.panels
        if self.mode != "merge" or self.card is not None:
            cells = ()
        elif event is None or event.inaxes is not p.ax_fov or event.xdata is None:
            cells = ()
        else:
            now = time.time()
            if now - self._hover_t < 0.04:
                return
            self._hover_t = now
            cells = self.m.cells_at(float(event.ydata), float(event.xdata))
        if p.set_hover(cells):
            self._blit()

    def _merge_traces(self):
        """t: the picked traces on one zero line, or each on its own."""
        self.merge_stacked = not self.merge_stacked
        self.panels.stacked = self.merge_stacked
        self._merge_refresh()
        self.say("picked traces: " + ("stacked, each on its own zero line, the first pick on top "
                                      "(events that happen together stand one above the other)"
                                      if self.merge_stacked else "overlaid on one zero line")
                 + ("" if len(self.sel) > 1 else " -- shows with two or more picked cells"),
                 kind="mergetraces")

    def _merge_zoom_out(self):
        p = self.panels
        changed = p.fov_reset()
        changed = p.time_reset() or changed
        if changed:
            self._redraw()
        self.say("zoomed all the way out: the whole field, the whole session", kind="fov")

    def handle_scroll(self, event) -> bool:
        p = self.panels
        if not isinstance(p, MergePanels):
            return False
        if event.inaxes in (p.ax_tr, p.ax_mtr):
            if p.time_zoom(+1 if event.button == "up" else -1, event.xdata):
                self._redraw()
            a, b = p.ax_tr.get_xlim()
            self.say(f"traces: frames {a:.0f} to {b:.0f} shown (mouse wheel zooms in time, "
                     f"a shows the whole session)", kind="fov")
            return True
        return False                        # the field: the base window zooms it

    def _merge_key(self, ks: str, ch: str) -> bool:
        """Every key of the merge step.  The keys of a pass do not apply on
        this screen, so nothing is passed on to the base window."""
        p = self.panels
        if ks == "Return":
            self._merge_group()
        elif ks == "Escape":
            self._merge_clear()
        elif ch == "x":
            self._merge_suggest(+1)
        elif ch == "X":
            self._merge_suggest(-1)
        elif ch == "u":
            self._merge_undo()
        elif ch == "a":
            self._merge_zoom_out()
        elif ch == "t":
            self._merge_traces()
        elif ch == "z":
            self.fov_zoom(+1)
        elif ch == "Z":
            self.fov_zoom(-1)
        elif ch == "i":
            p.cycle_background()
            self._redraw()
        elif ch == "o":
            p.toggle_contours()
            self._redraw()
            self.say("outlines of the cells that are not picked: "
                     + ("shown" if p.show_others else "hidden"), kind="outlines")
        elif ks in ("equal", "plus", "minus"):
            if p.step_preset(-1 if ks == "minus" else +1):
                self._redraw()
        elif ch and ch.strip():
            self.say("merge step: click cells on the field to pick them, Enter merges the "
                     "picked cells, e finishes (the keys are listed at the bottom right)",
                     kind="mergekeys")
        return True

    def _group_text(self, g) -> str:
        no = self.sess.cand_no
        return f"#{int(no[g[0]])} <- " + ", ".join(f"#{int(no[k])}" for k in g[1:])

    def _ask_end_merge(self):
        loose = (f"\n\n{len(self.sel)} picked cell(s) are not in a group and will NOT be "
                 f"merged." if self.sel else "")
        if not self.groups:
            self.show_card("Finish the merge step?",
                           "No group was made: MATLAB goes on without merging." + loose,
                           ["Finish without merging", "Back to the merge step"],
                           self._end_merge_choice)
            return
        lines = "\n".join(f"{i + 1})  {self._group_text(g)}" for i, g in enumerate(self.groups))
        self.show_card("Finish the merge step?",
                       f"{len(self.groups)} group(s); the first cell of each survives and "
                       f"takes the others in:\n{lines}{loose}\n\nMATLAB computes the merged "
                       f"neurons now and then re-estimates all traces; it cannot be taken "
                       f"back here.", ["Merge and continue", "Back to the merge step"],
                       self._end_merge_choice)

    def _end_merge_choice(self, choice: str):
        if choice.startswith("Back"):
            return
        ids = self.sess.ids
        groups = [[int(ids[k]) for k in g] for g in self.groups]
        protocol.reply_merge(self.d, self.req, self.state, groups)
        if groups:
            self.say(f"merge step finished: {len(groups)} group(s) sent to MATLAB")
            self.report.append(f"{self.req['seq']:04d} merge: groups {groups}")
        else:
            self.say("merge step finished without merging")
            self.report.append(f"{self.req['seq']:04d} merge: no groups")
        self.sel, self.groups, self.dots = [], [], []
        self._to_waiting()

    def _side(self):
        if not isinstance(self.panels, MergePanels):
            super()._side()
            if self._look_on() and self.has_set():     # the look: say what it is
                k = self.pos
                c = self.m.counts()
                gone = c["delete"] + c["motion"]
                self.var_pos.set(f"final look  #{int(self.sess.cand_no[k])}    {k + 1} of "
                                 f"{self.sess.K}\nmark: "
                                 f"{D.DECISION_NAMES[int(self.m.marks[k])]}")
                self.var_counts.set(f"marked here: delete {gone}  ({c['motion']} as motion)"
                                    if gone else "nothing marked: the set 'Save now' saves")
            return
        sess, no = self.sess, self.sess.cand_no
        self.var_pos.set(f"merge step    {sess.K} neurons\n"
                         f"picked {len(self.sel)}    groups made {len(self.groups)}")
        self.lbl_pos.configure(fg=D.COL_CURRENT)
        self.var_counts.set("")
        rows = [("PICKED (first = survivor)", "head")]
        for i, k in enumerate(self.sel):
            line = {"-": "", "--": "   dashed", ":": "   dotted"}[D.pick_style(i)[1]]
            if i == 0:
                what = "   survivor"
            else:
                ov, r = self.m.pair_numbers(self.sel[0], k)
                what = f"   overlap {100 * ov:3.0f}%   r " + (f"{r:.2f}" if np.isfinite(r) else "--")
            rows.append((f"#{int(no[k])}{what}{line}", f"pick{i % len(D.PICK_COLOURS)}"))
        if not self.sel:
            rows.append(("none", ""))
        elif len(self.sel) > 1:
            rows.append(("overlap and r: with the survivor", "note"))
        rows += [("", ""), (f"GROUPS MADE ({len(self.groups)})", "head")]
        rows += [(f"{i + 1})  {self._group_text(g)}", "") for i, g in enumerate(self.groups)] \
            or [("none", "")]
        done = self._grouped()
        rows += [("", ""), (f"SUGGESTED PAIRS ({len(self.sugg)})   x = next", "head"),
                 ("footprints overlap >= 30%, trace r >= 0.70", "note")]
        for i, (a, b, ov, r) in enumerate(self.sugg[:40]):
            tag = "warn" if i == self.sugg_i else ""
            state = "  [grouped]" if (a in done or b in done) else ""
            rows.append((f"{i + 1:2d})  #{int(no[a])} + #{int(no[b])}   {100 * ov:3.0f}%   "
                         f"r {r:.2f}{state}", tag))
        if len(self.sugg) > 40:
            rows.append((f"... and {len(self.sugg) - 40} more (x steps through all)", "note"))
        if not self.sugg:
            rows.append(("none", ""))
        self.txt.configure(state="normal")
        self.txt.delete("1.0", "end")
        for text, tag in rows:
            self.txt.insert("end", text + "\n", (tag,) if tag else ())
        self.txt.configure(state="disabled")

    # ------------------------------------------------------------- done, dead
    def _show_done(self, req):
        self.mode = "done"
        self.done_req = req
        self.exit_code = 0
        self.var_banner.set("REVIEW - saved")
        self.report.append(f"{req['seq']:04d} done: n_final {req.get('n_final')}")
        self.show_card("Review saved",
                       f"{req.get('n_final')} final neurons; {req.get('n_keep')} review candidates "
                       f"labelled keep, {req.get('n_motion')} motion delete(s).\n\n"
                       f"MATLAB has written labels.mat and the session outputs and exits by "
                       f"itself.", ["Close the window"], lambda _b: ViewerApp.quit(self))

    def _cancelled_existing(self) -> bool:
        """True when MATLAB ended because the person answered 'Cancel' to
        'Existing review found' and nothing has been asked since.  The script
        stops with an error there on purpose; for the person nothing failed."""
        return (self.last_ask == ("existing_review", "Cancel") and self.mode == "waiting"
                and self.req is not None and self.req.get("key") == "existing_review")

    def _engine_ended(self):
        if self._cancelled_existing():
            self.mode = "dead"
            code = self.proc.returncode if self.proc is not None else None
            self.var_banner.set("REVIEW - cancelled, nothing was changed")
            self.say("cancelled: the finished review in this folder was left as it is, and "
                     "MATLAB has stopped (it ends with an error message here; that is how the "
                     "script stops)")
            self.report.append(f"engine ended: cancelled at 'Existing review found', the saved "
                               f"review was left untouched (exit code {code})")
            self.show_card("Cancelled -- nothing was changed",
                           "You chose 'Cancel' on 'Existing review found'. The finished review "
                           "in this folder was left exactly as it is: no label, trace or image "
                           "was rewritten.\n\nMATLAB has stopped. Its last lines read like an "
                           "error; that is only how the script ends at this point.",
                           ["Close the window"], lambda _b: ViewerApp.quit(self))
            if self.auto is not None:
                self.exit_code = 1
                self.root.after(50, lambda: ViewerApp.quit(self))
            return
        self.mode = "dead"
        code = self.proc.returncode if self.proc is not None else None
        if self.fake is not None and self.fake.result is not None:
            why = f"stand-in engine: {self.fake.result['status']}"
        elif code == E.EXIT_ABORTED:
            why = "MATLAB stopped because this window asked it to"
        else:
            why = f"MATLAB stopped before the review was saved (exit code {code})"
        tail = "\n".join(self._log_lines[-6:])
        self.var_banner.set("REVIEW - MATLAB has stopped")
        self.report.append(f"engine ended: {why}")
        self.show_card("MATLAB has stopped",
                       f"{why}.\n\nThe last checkpoint (if any) is on disk: starting the review "
                       f"again offers to resume from it.\n\nLast messages:\n{tail}",
                       ["Close the window"], lambda _b: ViewerApp.quit(self))
        if self.auto is not None:
            self.exit_code = 1
            self.root.after(50, lambda: ViewerApp.quit(self))

    # ------------------------------------------------------------------- keys
    def handle_key(self, ks: str, ch: str) -> bool:
        if self.card is not None:
            if ch and ch.isdigit():
                if self.card["mouse_only"]:
                    self.say(f"'{self.card['title']}' is answered with the mouse: click one of "
                             f"its buttons (number keys are switched off for this question)",
                             kind="mouseonly")
                elif time.time() - self.card["t"] >= CARD_GUARD:
                    i = int(ch)
                    if 1 <= i <= len(self.card["buttons"]):
                        self._card_choose(self.card["buttons"][i - 1])
            return True                                  # a card takes every key
        if ch == "q":
            self.quit()
            return True
        if isinstance(self.panels, MergePanels) and self.mode != "merge":
            self.say("the merge step is finished: waiting for MATLAB")
            return True                    # the merge screen is still up; no pass key applies
        if self.draw is not None:
            return self._draw_key(ks, ch)
        if ch == "e":
            if self.mode == "pass":
                self._ask_end_pass()
            elif self.mode == "merge":
                self._ask_end_merge()
            elif self.mode == "look":
                self._show_ask(self.req)       # the Final Check question again; nothing is reloaded
            else:
                self.say("no pass is open: waiting for MATLAB")
            return True
        if ch in NEXT_PHASE:
            self.say(NEXT_PHASE[ch])
            return True
        if self.mode == "merge":
            return self._merge_key(ks, ch)
        if ch and ch in "stT":
            if self.mode == "look":
                self.say(LOOK_NO_EDIT, kind="lookro")
            elif self.mode != "pass" or not self.has_set():
                self.say("no pass is open: waiting for MATLAB")
            elif ch == "T":
                self.trim_cancel()
            else:
                self.start_draw("split" if ch == "s" else "trim")
            return True
        if ch == "g":
            self.say("merging is done in the merge step, which MATLAB offers after the passes "
                     "(Manual Merge) and under Final Check; there, cells are picked by clicking")
            return True
        if self.mode not in ("pass", "look") and ch in ("k", "d", "m", "u"):
            self.say("no pass is open: waiting for MATLAB")
            return True
        return False

    # ------------------------------------------------------------------- exit
    def quit(self):
        if self.closing:
            return
        if self.mode in ("done", "dead") or not self.engine_alive():
            ViewerApp.quit(self)
            return
        if self._cancelled_existing():
            # MATLAB is on its way out by itself: nothing to stop, nothing to lose
            self.report.append("closed after 'Cancel' on 'Existing review found': the saved "
                               "review was left untouched")
            ViewerApp.quit(self)
            return
        back = self.card
        self.show_card(
            "MATLAB is still running",
            "Stop MATLAB too? Everything up to the last finished step is in its checkpoint: "
            "starting the review again offers to resume there. A pass that is open now is "
            "NOT carried over yet -- its marks would have to be made again (the same as "
            "closing the MATLAB viewer in the middle of a pass).\n\n"
            "If you only close the window, MATLAB goes on waiting and stops by itself after "
            "10 minutes without a window.",
            ["Stop MATLAB and close", "Close the window only", "Back"],
            lambda b: self._quit_choice(b, back))

    def _quit_choice(self, choice: str, back):
        if choice == "Back":
            if back is not None:
                self._begin_again()
            return
        if choice == "Stop MATLAB and close":
            self.say(E.stop(folder=self.d))
            self.report.append("stop requested by the window")
        ViewerApp.quit(self)

    def _begin_again(self):
        """Put the card of the open request back after 'Back' on the quit card.
        (An end-of-pass card is simply dropped: the pass is still open.)"""
        if self.mode == "ask" and self.req is not None:
            self._show_ask(self.req)
        elif self.mode == "failed" and self.failed is not None:
            self._show_failed()

    # -------------------------------------------------------------- autopilot
    def _key(self, keysym, char=""):
        self._on_key(SimpleNamespace(keysym=keysym, char=char))

    def _autopilot(self):
        """Drive the window's own handlers from a scripted.py spec (tests).
        Any error ends the run with exit code 1 instead of leaving a hidden
        window waiting for ever."""
        try:
            self._autopilot_step()
        except Exception as exc:
            import traceback
            self.report.append("ERROR in the scripted run: " + str(exc))
            self.report.append(traceback.format_exc())
            self.exit_code = 1
            self.say(E.stop(folder=self.d))
            ViewerApp.quit(self)

    def _autopilot_step(self):
        a = self.auto
        if self.mode == "ask":
            answers = a.get("answers", [])
            if self.auto_n_ask >= len(answers):
                raise RuntimeError(f"autopilot: question '{self.req.get('title')}' is not scripted")
            title, answer = answers[self.auto_n_ask]
            if title != self.req.get("title"):
                raise RuntimeError(f"autopilot: question is '{self.req.get('title')}', "
                                   f"the script expects '{title}'")
            self.auto_n_ask += 1
            if self.req.get("look") and self.look is not None:
                # "look_marks": per Final Check, {"del": [...], "motion": [...]} --
                # positions (1-based) to mark in its look before the answer
                looks = a.get("look_marks", [])
                lm = looks[self.auto_n_look] if self.auto_n_look < len(looks) else {}
                self.auto_n_look += 1
                if lm.get("del") or lm.get("motion"):
                    if not self._card_aside():
                        raise RuntimeError("autopilot: the Final Check card offers no look")
                    for key, name in (("d", "del"), ("m", "motion")):
                        for pos in lm.get(name, []):
                            self.goto(pos - 1)
                            self._key(key, key)
                    self._key("e", "e")
            if not self._card_choose(answer):
                raise RuntimeError(f"autopilot: '{answer}' cannot be chosen on the card "
                                   f"'{title}' (no such button, or it is switched off)")
        elif self.mode == "pass":
            passes = a.get("passes", [])
            if self.auto_n_pass >= len(passes):
                raise RuntimeError("autopilot: this pass is not scripted")
            p = passes[self.auto_n_pass]
            self.auto_n_pass += 1
            for key, name in (("s", "split"), ("t", "trim")):
                for pos, box in p.get(name, []):
                    self.goto(pos - 1)
                    self._key(key, key)
                    self.finish_outline(self._box_outline(box))
                    self._key("Return")
                    if self.draw is not None:
                        raise RuntimeError(f"autopilot: the {name} of position {pos} was "
                                           f"not accepted: {self.last_msg}")
            for pos in p.get("trim_cancel", []):
                self.goto(pos - 1)
                self._key("T", "T")
            for pos in p.get("del", []):
                self.goto(pos - 1)
                self._key("d", "d")
            for pos in p.get("motion", []):
                self.goto(pos - 1)
                self._key("m", "m")
            self._key("e", "e")
            if not self._card_choose("End the pass"):
                raise RuntimeError(f"autopilot: the pass cannot be ended: {self.last_msg}")
        elif self.mode == "merge":
            merges = a.get("merges", [])
            groups = merges[self.auto_n_merge] if self.auto_n_merge < len(merges) else []
            self.auto_n_merge += 1
            for g in groups:
                for pos in g:
                    if not self.merge_pick(pos - 1):
                        raise RuntimeError(f"autopilot: position {pos} cannot be picked "
                                           f"(picked or grouped already)")
                self._key("Return")
            if len(self.groups) != len(groups):
                raise RuntimeError(f"autopilot: {len(groups)} group(s) scripted, "
                                   f"{len(self.groups)} made: {self.last_msg}")
            self._key("e", "e")
            self._card_choose(self.card["buttons"][0])
        elif self.mode == "done":
            self._closing_after_done = True

    @staticmethod
    def _box_outline(box):
        """Corner points (x, y) of an outline around rows r0..r1-1 and columns
        c0..c1-1 (0-based, full frame): what a scripted run 'draws'."""
        r0, r1, c0, c1 = (float(v) for v in box)
        return [(c0 - 0.5, r0 - 0.5), (c1 - 0.5, r0 - 0.5), (c1 - 0.5, r1 - 0.5),
                (c0 - 0.5, r1 - 0.5)]

    def _finish_autopilot(self):
        code = self.proc.returncode if self.proc is not None else 0
        if self.fake is not None:
            code = 0 if (self.fake.result or {}).get("status") == "done" else 1
        self.exit_code = 0 if code == 0 else 1
        self.report.append(f"engine exit code {code}")
        ViewerApp.quit(self)
