"""
fake_engine.py -- a Python stand-in for the MATLAB engine.

For tests and for working on the window without MATLAB.  It plays the same step
sequence as CNMFe_final_save.m (same questions, same titles and buttons, same
order of passes) and writes the same files as review_engine/AcornReviewUI.m,
but its "updates" do no numerics: an update only re-sorts the neurons, which is
enough to exercise the id bookkeeping on the window side.  Splits, trims and
merges are applied the way review_engine/AcornReviewUI.m applies them (same
order, same bookkeeping of ids), except that a merged neuron is not rescaled by
its noise level.

It is NOT a model of what CNMF-E computes; nothing it produces is a result.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import scipy.io as sio
import scipy.sparse as sp

from . import orient, protocol

# (key, title, text, buttons, default) -- the questions of CNMFe_final_save.m
QUESTIONS = {
    "intermediate_update": (
        "Intermediate Update",
        "Run intermediate update to reclaim signal from deleted neighbors? "
        "(recommended if you deleted any overlapping neurons; ~1-2 min)",
        ["Yes", "Skip"], "Skip"),
    "pre_video_merge": (
        "Pre-Video Merge", "Do you want to run manual merge before video inspection?",
        ["Yes", "Skip"], "Skip"),
    "another_video_pass": (
        "Video Review", "Do you want to do another pass through the video?",
        ["Yes, go again", "No, continue"], "No, continue"),
    "manual_merge": (
        "Manual Merge", "Do you want to run manual merge (for split cells)?",
        ["Yes", "Skip"], "Skip"),
    "final_check": (
        "Final Check", "Neurons remaining: {n}.  Make any more changes before saving?",
        ["Delete neurons", "Merge neurons", "Save now"], "Save now"),
    "video_after_delete": (
        "Video Check", "Run video inspection on updated set?", ["Yes", "Skip"], "Skip"),
    "video_after_merge": (
        "Video Check", "Run video inspection on updated set?", ["Yes", "Skip"], "Skip"),
    "another_video_pass_after_delete": (
        "Video Review", "Another video pass?", ["Yes, go again", "No, continue"], "No, continue"),
    "another_video_pass_after_merge": (
        "Video Review", "Another video pass?", ["Yes, go again", "No, continue"], "No, continue"),
}


class Aborted(Exception):
    pass


class FakeEngine(threading.Thread):
    """footprints (N, d1, d2), C, C_raw, S (N, T): the review set in
    review_neuron.mat's order.  Start with .start(); .result is set when it
    ends: {"status": "done" | "aborted" | "error", "kept_ids": [...],
    "motion_ids": [...], "labels": (N,), "log": [...], "splits": [(id, new id)],
    "trims": [id], "merges": [[survivor id, id, ...]], "emptied": [id]}."""

    def __init__(self, session_dir, footprints, C, C_raw, S, poll: float = 0.02,
                 grace: float = 30.0, folder=None):
        """folder: the protocol folder to use instead of <session>/.review_ui
        (a temp folder, so that trying the window on a real session writes
        nothing into it)."""
        super().__init__(daemon=True)
        self.session_dir = Path(session_dir)
        self.d = Path(folder) if folder is not None else protocol.ui_dir(session_dir)
        self.d.mkdir(exist_ok=True)
        fps = np.asarray(footprints, np.float64)
        self.d1, self.d2 = int(fps.shape[1]), int(fps.shape[2])
        self.A = orient.images_to_fcols(fps)                  # (pixels, N), MATLAB order
        self.C = np.asarray(C, np.float64).copy()
        self.C_raw = np.asarray(C_raw, np.float64).copy()
        self.S = np.asarray(S, np.float64).copy()
        self.n_review = self.A.shape[1]
        self.ids = np.arange(1, self.n_review + 1)
        # As AcornReviewUI.sim: per neuron, the lowest footprint similarity to
        # itself across the updates since the last pass; 1 = unchanged.  The
        # stand-in's update reshapes nothing, so this stays 1 unless a test
        # sets it through on_update.
        self.sim = np.ones(self.n_review)
        self.on_update = None                     # tests: called with the engine at the end of update()
        self.next_id = self.n_review + 1          # ids of neurons made by a split
        self.motion_ids: list = []
        self.splits: list = []                    # (id that was split, id of the new neuron)
        self.trims: list = []
        self.merges: list = []
        self.emptied: list = []                   # ids removed because nothing was left of them
        self.poll, self.grace = poll, grace
        self.look_seq = 0                         # as AcornReviewUI.look_seq (final_look)
        self.seq = max(protocol.list_requests(self.d) or [0])
        self.log: list = []
        self.result = None
        lock = protocol.read_lock(self.d)
        if not lock or "token" not in lock:
            raise RuntimeError("no lock.json: the window has to create the lock first")
        self.token = lock["token"]

    # ------------------------------------------------------------- plumbing
    def _say(self, msg):
        self.log.append(msg)

    def _write_request(self, req):
        req = dict(req)
        req["token"] = self.token
        protocol.atomic_write_text(protocol.req_path(self.d, req["seq"]), json.dumps(req))

    def _export_state(self, seq):
        dest = protocol.state_path(self.d, seq)
        tmp = dest.with_name(dest.name + ".tmp")
        with open(tmp, "wb") as fh:
            sio.savemat(fh, {"A": sp.csc_matrix(self.A), "C": self.C.astype(np.float32),
                             "C_raw": self.C_raw.astype(np.float32),
                             "S": self.S.astype(np.float32),
                             "ids": self.ids.astype(np.float64).reshape(-1, 1),
                             "sim": np.asarray(self.sim, np.float64).reshape(-1, 1),
                             "d1": float(self.d1),
                             "d2": float(self.d2), "seq": float(seq)}, do_compression=True)
        os.replace(tmp, dest)

    def _wait(self, seq):
        rep = protocol.rep_path(self.d, seq)
        t0 = time.time()
        beat = 0.0
        while not rep.is_file():
            if (self.d / "abort.flag").is_file():
                raise Aborted()
            if time.time() - beat > 0.5:
                protocol.atomic_write_text(self.d / "engine_alive.txt", f"{time.time():.1f}\n")
                beat = time.time()
                if protocol.file_age(self.d / "window_alive.txt") > self.grace \
                        and time.time() - t0 > self.grace:
                    raise RuntimeError("no review window: stopping")
            time.sleep(self.poll)
        m = sio.loadmat(str(rep))
        if float(np.asarray(m.get("abort", 0)).ravel()[0]) != 0:
            raise Aborted()
        if int(np.asarray(m["seq"]).ravel()[0]) != seq:
            raise RuntimeError(f"reply file does not answer request {seq}")
        return m

    def _next(self):
        if (self.d / "abort.flag").is_file():
            raise Aborted()
        self.seq += 1
        return self.seq

    # ------------------------------------------------------------- requests
    def final_look(self):
        """AcornReviewUI.final_look: export the set as 'Save now' would save it
        under the number the next question gets, so that the window can show
        it with the 'Final Check' question.  An empty set is not exported."""
        self.look_seq = 0
        if len(self.ids) == 0:
            return
        self._export_state(self.seq + 1)
        self.look_seq = self.seq + 1

    def ask(self, key):
        title, text, buttons, default = QUESTIONS[key]
        seq = self._next()
        req = {"seq": seq, "kind": "ask", "key": key, "title": title,
               "text": text.format(n=len(self.ids)), "buttons": buttons, "default": default}
        if self.look_seq == seq:
            req.update(look=True, n=len(self.ids), n_review=self.n_review)
        self.look_seq = 0
        self._write_request(req)
        m = self._wait(seq)
        choice = str(np.asarray(m["choice"]).ravel()[0])
        if choice not in buttons:
            raise RuntimeError(f"reply {seq} does not name one of the buttons")
        self._say(f"ask {key}: {choice}")
        return choice

    def do_pass(self, view):
        seq = self._next()
        self._export_state(seq)
        self._write_request({"seq": seq, "kind": "pass", "view": view, "n": len(self.ids),
                             "n_review": self.n_review})
        m = self._wait(seq)
        dele = np.asarray(m["del_ids"], np.int64).ravel()
        motion = np.asarray(m["motion_ids"], np.int64).ravel()
        known = set(self.ids.tolist())
        if not set(dele.tolist()) <= known or not set(motion.tolist()) <= set(dele.tolist()):
            raise RuntimeError(f"reply {seq} names a neuron that is not in this pass")
        splits, trims = protocol.read_reply_edits(m, self.d1, self.d2)
        if not ({i for i, _ in splits} | set(trims)) <= known:
            raise RuntimeError(f"reply {seq} splits or trims a neuron that is not in this pass")
        # AcornReviewUI.apply_pass: the splits at once and in order, then the
        # trims, then the deletes.  A new neuron goes to the end of the set.
        made = []
        for ident, mask in splits:
            j = int(np.flatnonzero(self.ids == ident)[0])
            px = orient.mask_to_matlab_index(mask) - 1
            new = np.zeros(self.A.shape[0])
            new[px] = self.A[px, j]
            self.A[px, j] = 0
            self.A = np.column_stack([self.A, new])
            self.C = np.vstack([self.C, self.C[j]])
            self.C_raw = np.vstack([self.C_raw, self.C_raw[j]])
            self.S = np.vstack([self.S, self.S[j]])
            self.ids = np.append(self.ids, self.next_id)
            made.append((int(ident), int(self.next_id)))
            self.next_id += 1
        for ident, mask in trims.items():
            j = int(np.flatnonzero(self.ids == ident)[0])
            out = np.ones(self.A.shape[0], bool)
            out[orient.mask_to_matlab_index(mask) - 1] = False
            self.A[out, j] = 0
        self.splits += made
        self.trims += sorted(trims)
        self.motion_ids += [int(i) for i in motion]
        keep = ~np.isin(self.ids, dele)
        self.A, self.C, self.C_raw, self.S = (self.A[:, keep], self.C[keep], self.C_raw[keep],
                                              self.S[keep])
        self.ids = self.ids[keep]
        self.sim = np.ones(len(self.ids))           # AcornReviewUI.pass: the set has been seen
        self._say(f"pass {view}: deleted ids {sorted(dele.tolist())}, motion "
                  f"{sorted(motion.tolist())}"
                  + (f", splits (id -> new id) {made}, trimmed ids {sorted(trims)}"
                     if made or trims else ""))
        # AcornReviewUI.pass: an empty footprint never reaches an update.  A
        # column the split / trim left with nothing in it is removed with its
        # id, whatever the reply said.  Nothing changes when no column is empty.
        empty = (self.A ** 2).sum(axis=0) == 0
        if empty.any():
            removed = [int(i) for i in self.ids[empty]]
            keep = ~empty
            self.A, self.C, self.C_raw, self.S = (self.A[:, keep], self.C[keep],
                                                  self.C_raw[keep], self.S[keep])
            self.ids = self.ids[keep]
            self.sim = self.sim[keep]
            self.emptied += removed
            self._say(f"pass {view}: removed ids {removed} left with an empty footprint")

    def merge(self):
        seq = self._next()
        self._export_state(seq)
        self._write_request({"seq": seq, "kind": "merge", "n": len(self.ids),
                             "n_review": self.n_review})
        m = self._wait(seq)
        groups = protocol.read_reply_groups(m)
        flat = [i for g in groups for i in g]
        if any(len(g) < 2 for g in groups) or len(set(flat)) != len(flat) \
                or not set(flat) <= set(self.ids.tolist()):
            raise RuntimeError(f"reply {seq}: merge groups are not valid for this neuron set")
        # AcornReviewUI.apply_merge: every group is fitted to the set as it was
        # BEFORE the merge step; the first id survives, the others are removed.
        A_bk, C_bk = self.A.copy(), self.C_raw.copy()
        gone = np.zeros(len(self.ids), bool)
        for g in groups:
            cols = [int(np.flatnonzero(self.ids == i)[0]) for i in g]
            active = A_bk[:, cols].sum(axis=1) > 0
            data = A_bk[active][:, cols] @ C_bk[cols]
            ci = C_bk[cols[0]].copy()
            for _ in range(10):
                ai = data @ ci / (ci @ ci)
                ci = ai @ data / (ai @ ai)
            self.A[active, cols[0]] = ai
            self.C_raw[cols[0]] = ci
            self.S[cols[0]] = ci
            gone[cols[1:]] = True
        keep = ~gone
        self.A, self.C, self.C_raw, self.S = (self.A[:, keep], self.C[keep], self.C_raw[keep],
                                              self.S[keep])
        self.ids = self.ids[keep]
        self.sim = self.sim[keep]                   # a merge step does not count as seen
        self.merges += groups
        self._say(f"merge: groups {groups}" if groups else "merge: no groups")

    def update(self):
        """Stand-in for the update block: re-sort by mean of C, largest first
        (what orderROIs('mean') does), nothing else."""
        order = np.argsort(-self.C.mean(axis=1), kind="stable")
        self.A, self.C, self.C_raw, self.S = (self.A[:, order], self.C[order],
                                              self.C_raw[order], self.S[order])
        self.ids = self.ids[order]
        self.sim = self.sim[order]
        self._say("update (re-sort only)")
        if self.on_update is not None:
            self.on_update(self)

    def video_loop(self, key_again):
        while True:
            self.do_pass("video")
            if self.ask(key_again) != "Yes, go again":
                break

    # ------------------------------------------------------------- sequence
    def sequence(self):
        self.update()                               # orderROIs('mean') before step 1
        self.do_pass("footprint")                   # STEP 1
        if self.ask("intermediate_update") == "Yes":
            self.update()
        if self.ask("pre_video_merge") == "Yes":
            self.merge()
        self.video_loop("another_video_pass")       # STEP 2
        if self.ask("manual_merge") == "Yes":       # STEP 3
            self.merge()
        self.update()                               # STEP 4
        while True:                                 # STEP 4b
            self.final_look()
            choice = self.ask("final_check")
            if choice == "Delete neurons":
                self.do_pass("footprint")
                self.update()
                if self.ask("video_after_delete") == "Yes":
                    self.video_loop("another_video_pass_after_delete")
            elif choice == "Merge neurons":
                self.merge()
                if self.ask("video_after_merge") == "Yes":
                    self.video_loop("another_video_pass_after_merge")
            else:
                break

    def run(self):
        status = "error"
        try:
            protocol.atomic_write_text(self.d / "engine.json", json.dumps(
                {"schema": 1, "pid": os.getpid(), "release": "fake", "token": self.token,
                 "started": time.strftime("%Y-%m-%d %H:%M:%S")}))
            self.sequence()
            seq = self._next()
            self._write_request({"seq": seq, "kind": "done", "n_final": len(self.ids),
                                 "n_keep": len(self.ids),
                                 "n_motion": len(set(self.motion_ids))})
            status = "done"
        except Aborted:
            status = "aborted"
            self._say("aborted by the window")
        except Exception as exc:                    # reported, never swallowed
            self._say(f"ERROR {type(exc).__name__}: {exc}")
        labels = np.zeros(self.n_review, np.int8)
        kept = self.ids[self.ids <= self.n_review]
        if status == "done":
            labels[kept - 1] = 1
        self.result = {"status": status, "kept_ids": [int(i) for i in self.ids],
                       "motion_ids": sorted(set(self.motion_ids)), "labels": labels,
                       "log": list(self.log), "splits": list(self.splits),
                       "trims": list(self.trims), "merges": list(self.merges),
                       "emptied": list(self.emptied)}
