"""
scripted.py -- a reviewer that answers an engine's requests from a list.

Test tool: it drives the real protocol (protocol.py) without a window, so the
MATLAB engine and the fake engine can be run end to end with known decisions.

spec = {"answers": [[title, answer], ...],        questions, in the order asked
        "passes":  [{"del": [...], "motion": [...],
                     "split": [[pos, [r0, r1, c0, c1]], ...],
                     "trim":  [[pos, [r0, r1, c0, c1]], ...]}, ...]   one entry per pass
        "merges":  [[[pos, pos, ...], ...], ...]}    one entry per merge step:
                                                     its groups, survivor first
Positions are 1-based and count the neurons in the order the engine sends them
(the order the MATLAB viewer would show them); a motion position is a delete as
well, as in the viewers.  The outline of a split or a trim is the rectangle of
rows r0..r1-1 and columns c0..c1-1 (0-based, full frame); the splits of a pass
are made in the order listed.  A merge step beyond the list is finished without
a group.  A question whose title is not the next expected one, or a pass beyond
the list, is an error.
"""
from __future__ import annotations

import time

import numpy as np

from . import protocol


def box_mask(box, d1: int, d2: int) -> np.ndarray:
    """The rectangle [r0, r1) x [c0, c1) as a boolean (d1, d2) mask."""
    r0, r1, c0, c1 = (int(v) for v in box)
    mask = np.zeros((d1, d2), bool)
    mask[r0:r1, c0:c1] = True
    return mask


class ScriptError(RuntimeError):
    pass


class ScriptedReviewer:
    def __init__(self, session_dir, spec: dict, say=print, merge_answer_none: bool = True):
        self.d = protocol.ui_dir(session_dir)
        self.token = protocol.current_token(self.d)   # the engine started for this run
        self.answers = [tuple(a) for a in spec.get("answers", [])]
        self.passes = list(spec.get("passes", []))
        self.merges = list(spec.get("merges", []))
        self.say = say
        self.n_ask = 0
        self.n_pass = 0
        self.n_merge = 0
        self.handled: list = []          # (seq, kind, what was answered)
        self.done = None                 # the 'done' request once seen
        self._seen = set()

    def step(self):
        """Answer the pending request, if there is one.  Returns its kind."""
        req = protocol.pending_request(self.d, token=self.token)
        if req is None or req["seq"] in self._seen:
            return None
        seq, kind = req["seq"], req["kind"]
        self._seen.add(seq)
        if kind == "ask":
            if self.n_ask >= len(self.answers):
                raise ScriptError(f"question {seq} '{req.get('title')}' is not in the script")
            title, answer = self.answers[self.n_ask]
            if title != req.get("title"):
                raise ScriptError(f"question {seq} is '{req.get('title')}', the script "
                                  f"expects '{title}'")
            self.n_ask += 1
            protocol.reply_ask(self.d, req, answer)
            self.handled.append((seq, kind, f"{req.get('key')}: {answer}"))
        elif kind == "pass":
            if self.n_pass >= len(self.passes):
                raise ScriptError(f"pass {seq} is not in the script")
            p = self.passes[self.n_pass]
            self.n_pass += 1
            state = protocol.load_state(self.d, seq)
            ids = state["ids"]
            motion = [int(ids[i - 1]) for i in p.get("motion", [])]
            dele = sorted(set(int(ids[i - 1]) for i in p.get("del", [])) | set(motion))
            d1, d2 = state["d1"], state["d2"]
            splits = [(int(ids[pos - 1]), box_mask(box, d1, d2)) for pos, box in p.get("split", [])]
            trims = {int(ids[pos - 1]): box_mask(box, d1, d2) for pos, box in p.get("trim", [])}
            protocol.reply_pass(self.d, req, state, dele, motion, splits=splits, trims=trims)
            what = f"{req.get('view')}: K {state['K']}, delete ids {dele}, motion ids {motion}"
            if splits or trims:
                what += f", split ids {[i for i, _ in splits]}, trim ids {sorted(trims)}"
            self.handled.append((seq, kind, what))
        elif kind == "merge":
            by_pos = self.merges[self.n_merge] if self.n_merge < len(self.merges) else []
            self.n_merge += 1
            state = protocol.load_state(self.d, seq)
            ids = state["ids"]
            groups = [[int(ids[pos - 1]) for pos in g] for g in by_pos]
            protocol.reply_merge(self.d, req, state, groups)
            self.handled.append((seq, kind, f"groups {groups}" if groups else "no groups"))
        elif kind == "done":
            self.done = req
            self.handled.append((seq, kind, f"n_final {req.get('n_final')}"))
        self.say(f"  [scripted] {seq:04d} {kind}: {self.handled[-1][2]}")
        return kind

    def run(self, alive=lambda: True, timeout: float = 3600.0, poll: float = 0.2):
        """Answer requests until 'done', until alive() turns False, or timeout.
        Keeps the window heartbeat fresh meanwhile.  Returns True on 'done'."""
        t0 = time.time()
        beat = 0.0
        while time.time() - t0 < timeout:
            if time.time() - beat > 2.0:
                protocol.touch_window_alive(self.d)
                beat = time.time()
            self.step()
            if self.done is not None:
                return True
            if not alive():
                self.step()                # a last request written just before it ended
                return self.done is not None
            time.sleep(poll)
        return False
