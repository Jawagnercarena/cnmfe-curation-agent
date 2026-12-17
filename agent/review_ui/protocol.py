"""
protocol.py -- the files the review window and the MATLAB engine talk through.

MATLAB (CNMFe_final_save.m under matlab -batch, through review_engine/
AcornReviewUI.m) keeps the step sequence and all the numerics.  Wherever the
script would open a dialog or a viewer it writes a REQUEST here and waits for
the window's REPLY.

One folder per session: <session>/.review_ui/ .  A dot folder: ingest and every
scanner skip it, and the push uses explicit file lists.  Nothing in this module
opens the server.

    written by the engine (MATLAB)          written by the window (Python)
    engine.json      pid, release, token    lock.json            token, who launched
    engine_alive.txt heartbeat while it     window_alive.txt     heartbeat while a
                     waits for a reply                           window is attached
    state_<seq>.mat  the neuron set as      rep_<seq>.mat        the answer to
                     plain arrays                                request <seq>
    req_<seq>.json   the request,           journal_<seq>.jsonl  every mark, split,
                     written LAST                                trim and merge
    engine_*.log     all MATLAB prints                           group, as made
                                            window_*.log         the window's own
                                                                 text and errors

Every file is written as <name>.tmp and then renamed, so a reader never sees
half a file.  <seq> counts up by one per request and never restarts within a
folder (a restarted engine carries on after the highest number present).

Request kinds
    ask    a question with buttons: one questdlg of CNMFe_final_save.m, same
           text, same buttons, same default.  Reply: choice (one of the buttons).
           The 'Final Check' question also carries look = true, n and n_review,
           and has a state_<seq>.mat: the neuron set as 'Save now' would save
           it, for the window to show with the question (the final look).
           Nothing of that set comes back in the reply.  Cells marked in the
           look go to MATLAB the script's own way: the window answers 'Delete
           neurons' and then the pass that follows, with those marks.
    pass   go through the neurons in state_<seq>.mat and mark deletes: one
           viewNeurons / viewNeuronsVideo call.  Reply: del_ids, motion_ids
           (motion_ids is a subset of del_ids, as in the viewers), and when the
           reviewer split or trimmed footprints: split_ids + split_px, trim_ids
           + trim_px (one sparse pixel column per mask, MATLAB pixel order).
    merge  the manual merge step.  Reply: n_groups, and when it is not zero
           group_len + group_ids (the ids of every group one after the other,
           the survivor first).  The window only draws and collects; MATLAB
           computes the split, the trim and the merged neuron.
    done   the review is saved.  No reply is expected.
Any reply may carry abort = 1 instead: the engine then stops with its last
checkpoint on disk.

Every request carries the token of the engine that wrote it.  Starting an
engine writes a new token into lock.json, so a request left unanswered by an
earlier engine (stopped, or dead) is recognised and never shown again.

Neuron identity: the engine gives every neuron an id.  Ids 1..N_review are the
review candidates in review_neuron.mat's order; the engine carries an id across
re-ordering, deletes and updates by footprint similarity, and gives a neuron it
cannot trace back a new id above N_review.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import time
from pathlib import Path

import numpy as np
import scipy.io as sio
import scipy.sparse as sp

from . import orient
from .session_files import SessionData, review_rows

UI_DIR = ".review_ui"
SCHEMA = 1
KINDS = ("ask", "pass", "merge", "done")
MARK_ACTIONS = ("keep", "delete", "motion", "undecided")      # journal records
EDIT_ACTIONS = ("split", "trim", "trim_cancel")
_REQ_RE = re.compile(r"^req_(\d{4,})\.json$")


# ------------------------------------------------------------------- paths

def ui_dir(session_dir) -> Path:
    return Path(session_dir) / UI_DIR


def req_path(d: Path, seq: int) -> Path:
    return Path(d) / f"req_{int(seq):04d}.json"


def rep_path(d: Path, seq: int) -> Path:
    return Path(d) / f"rep_{int(seq):04d}.mat"


def state_path(d: Path, seq: int) -> Path:
    return Path(d) / f"state_{int(seq):04d}.mat"


def journal_path(d: Path, seq: int) -> Path:
    return Path(d) / f"journal_{int(seq):04d}.jsonl"


# ------------------------------------------------------------ atomic writes

def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="ascii", errors="replace")
    os.replace(tmp, path)


def read_json(path: Path):
    """A JSON file, or None when it is missing or (for an instant) unreadable."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return None


# ------------------------------------------------------- lock and liveness

def new_token() -> str:
    return secrets.token_hex(8)


def write_lock(d: Path, token: str, **extra) -> None:
    info = {"schema": SCHEMA, "token": token, "window_pid": os.getpid(),
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    info.update(extra)
    atomic_write_text(Path(d) / "lock.json", json.dumps(info, indent=1))


def read_lock(d: Path):
    return read_json(Path(d) / "lock.json")


def read_engine(d: Path):
    """engine.json as the engine wrote it ({pid, release, token, started}) or None."""
    return read_json(Path(d) / "engine.json")


def touch_window_alive(d: Path) -> None:
    """The window's heartbeat.  The engine gives up (keeping its checkpoint)
    when this has not been refreshed for its grace period."""
    atomic_write_text(Path(d) / "window_alive.txt", f"{time.time():.1f}\n")


def file_age(path: Path) -> float:
    """Seconds since the file was last written; inf when it does not exist."""
    try:
        return max(0.0, time.time() - Path(path).stat().st_mtime)
    except OSError:
        return float("inf")


def engine_alive_age(d: Path) -> float:
    return file_age(Path(d) / "engine_alive.txt")


# ----------------------------------------------------------------- requests

def list_requests(d: Path) -> list:
    """Sequence numbers of every request file present, ascending."""
    out = []
    d = Path(d)
    if d.is_dir():
        for p in d.iterdir():
            m = _REQ_RE.match(p.name)
            if m:
                out.append(int(m.group(1)))
    return sorted(out)


def read_request(d: Path, seq: int):
    """Request <seq> as a dict, validated; None when not (yet) readable."""
    req = read_json(req_path(d, seq))
    if not isinstance(req, dict):
        return None
    if int(req.get("seq", -1)) != int(seq) or req.get("kind") not in KINDS:
        raise ValueError(f"request {seq} is malformed: {req}")
    if req["kind"] == "ask":
        btn = req.get("buttons")
        if isinstance(btn, str):          # jsonencode writes a 1-cell as a string
            req["buttons"] = [btn]
        if not req.get("buttons"):
            raise ValueError(f"request {seq}: a question without buttons")
    return req


def pending_request(d: Path, token: str | None = None):
    """The newest request when it has no reply yet, else None.  A 'done'
    request never gets a reply; it stays the pending one until the folder is
    used again.

    token: the token of the engine being served (lock.json).  A request that
    carries another token was written by an EARLIER engine of this session --
    one that was stopped or died while it waited -- and nobody will ever read a
    reply to it, so it is not pending."""
    seqs = list_requests(d)
    if not seqs:
        return None
    seq = seqs[-1]
    if rep_path(d, seq).is_file():
        return None
    req = read_request(d, seq)
    if req is not None and token is not None and req.get("token") != token:
        return None
    return req


def current_token(d: Path):
    """The token of the engine this folder is locked for, or None."""
    lock = read_lock(d)
    return lock.get("token") if isinstance(lock, dict) else None


# -------------------------------------------------------------------- state

def load_state(d: Path, seq: int) -> dict:
    """state_<seq>.mat -> dict: A (csc, pixels x K, MATLAB pixel order), C,
    C_raw, S (K x T float32), ids (K,), sim (K,), d1, d2."""
    m = sio.loadmat(str(state_path(d, seq)))
    d1, d2 = int(m["d1"].ravel()[0]), int(m["d2"].ravel()[0])
    A = sp.csc_matrix(m["A"])
    K = A.shape[1]
    if A.shape[0] != d1 * d2:
        raise ValueError(f"state {seq}: A has {A.shape[0]} rows, frame is {d1} x {d2}")

    def rows(name):
        v = np.asarray(m[name], dtype=np.float32)
        if v.ndim != 2 or v.shape[0] != K:
            v = v.reshape(K, -1)
        return np.ascontiguousarray(v)

    C, C_raw, S = rows("C"), rows("C_raw"), rows("S")
    if not (C.shape == C_raw.shape == S.shape):
        raise ValueError(f"state {seq}: C {C.shape}, C_raw {C_raw.shape}, S {S.shape} disagree")
    ids = np.asarray(m["ids"], dtype=np.int64).ravel()
    sim = (np.asarray(m["sim"], dtype=np.float64).ravel() if "sim" in m
           else np.ones(K, np.float64))
    if ids.size != K or sim.size != K or len(set(ids.tolist())) != K:
        raise ValueError(f"state {seq}: ids do not match the {K} neurons one to one")
    return {"seq": int(seq), "A": A, "C": C, "C_raw": C_raw, "S": S, "ids": ids,
            "sim": sim, "d1": d1, "d2": d2, "K": K, "T": int(C.shape[1])}


def candidate_numbers(session_dir, n_review: int):
    """(number_of_id, n_candidates, note): number_of_id[i] is the all-candidate
    number (the one in review_report.pdf) of engine id i + 1.  Falls back to
    1..n_review when candidate_features.npz does not describe this review set."""
    npz = Path(session_dir) / "candidate_features.npz"
    if npz.is_file():
        with np.load(str(npz), allow_pickle=False) as z:
            n_cand = (int(np.asarray(z["n_candidates"]).ravel()[0])
                      if "n_candidates" in z.files else int(len(z["feature_matrix"])))
            auto = (np.asarray(z["auto_rejected"]).ravel()
                    if "auto_rejected" in z.files else np.zeros(0, np.int64))
        rows = review_rows(n_cand, auto)
        if len(rows) == n_review:
            return rows + 1, n_cand, ""
        return (np.arange(1, n_review + 1), n_review,
                f"candidate_features.npz lists {len(rows)} review candidates but the "
                f"engine has {n_review}: numbering 1..{n_review} instead")
    return (np.arange(1, n_review + 1), n_review,
            "no candidate_features.npz: numbering the review set 1..N")


def state_to_session(state: dict, session_dir, number_of_id, n_candidates: int,
                     Cn=None, pnr=None, pnr_factor: int = 1) -> SessionData:
    """The neuron set of one request as the SessionData the window draws.
    A neuron whose id is above the review set (the engine could not trace it
    back to a candidate) is numbered after the last candidate and listed in
    .is_new."""
    d1, d2, K = state["d1"], state["d2"], state["K"]
    session_dir = Path(session_dir)
    fps = np.ascontiguousarray(
        orient.fcols_to_images(state["A"].toarray(), d1, d2), dtype=np.float32)
    ids = state["ids"]
    n_review = len(number_of_id)
    is_new = ids > n_review
    cand_no = np.where(is_new, n_candidates + (ids - n_review),
                       np.asarray(number_of_id)[np.clip(ids, 1, n_review) - 1]).astype(np.int64)
    notes = []
    if is_new.any():
        notes.append(f"{int(is_new.sum())} neuron(s) could not be traced back to a "
                     f"review candidate and carry new numbers above {n_candidates}")
    if Cn is not None and np.asarray(Cn).shape != (d1, d2):
        Cn = None
    if pnr is not None and np.asarray(pnr).shape != (d1, d2):
        pnr = None
    return SessionData(
        session_dir=session_dir, name=session_dir.name, layout="engine",
        d1=d1, d2=d2, T=state["T"], footprints=fps,
        C_raw=state["C_raw"], C=state["C"], S=state["S"],
        Cn=None if Cn is None else np.asarray(Cn, np.float32),
        cand_no=cand_no, rows=np.arange(K, dtype=np.int64), n_files=K, n_auto=0,
        A_all=sp.csr_matrix(fps.reshape(K, d1 * d2)), C_raw_all=state["C_raw"],
        notes=notes, pnr=pnr, pnr_factor=pnr_factor,
        ids=ids.copy(), sim=state["sim"].copy(), is_new=is_new)


# ------------------------------------------------------------------ replies

def _col(v) -> np.ndarray:
    return np.asarray(list(v), dtype=np.float64).reshape(-1, 1)


def write_reply(d: Path, seq: int, **fields) -> Path:
    """rep_<seq>.mat, atomically.  Refuses to answer the same request twice."""
    dest = rep_path(d, seq)
    if dest.is_file():
        raise FileExistsError(f"request {seq} already has a reply")
    out = {"seq": float(seq), "abort": float(fields.pop("abort", 0))}
    out.update(fields)
    tmp = dest.with_name(dest.name + ".tmp")
    with open(tmp, "wb") as fh:
        sio.savemat(fh, out, do_compression=False, oned_as="column")
    os.replace(tmp, dest)
    return dest


def reply_ask(d: Path, req: dict, choice: str) -> Path:
    if choice not in req["buttons"]:
        raise ValueError(f"'{choice}' is not one of {req['buttons']}")
    return write_reply(d, req["seq"], choice=choice)


def _mask_columns(masks, d1: int, d2: int):
    """Boolean (d1, d2) masks -> sparse (pixels, n) of ones in MATLAB pixel
    order, the form MATLAB reads back as one logical column per mask."""
    cols = []
    for mask in masks:
        mask = np.asarray(mask)
        if mask.dtype != bool or mask.shape != (d1, d2):
            raise ValueError(f"a mask has to be boolean {d1} x {d2}, got {mask.dtype} {mask.shape}")
        if not mask.any():
            raise ValueError("an empty mask")
        cols.append(orient.mask_to_matlab_index(mask) - 1)
    data = np.ones(sum(len(c) for c in cols), np.float64)
    indptr = np.concatenate([[0], np.cumsum([len(c) for c in cols])])
    return sp.csc_matrix((data, np.concatenate(cols), indptr), shape=(d1 * d2, len(cols)))


def reply_pass(d: Path, req: dict, state: dict, del_ids, motion_ids,
               splits=(), trims=None) -> Path:
    """del_ids: ids to delete; motion_ids: the ones deleted as motion artifacts.

    splits: [(id, mask), ...] in the order they were made.  The part of the
            footprint inside the mask becomes a new neuron with a copy of the
            trace; the rest stays (viewNeurons.m, 's').  A second split of one
            id cuts what the first one left.
    trims:  {id: mask}.  The footprint is kept inside the mask only, when the
            pass ends (viewNeurons.m, 't').
    Masks are boolean (d1, d2) images.  An id may be split, trimmed and
    deleted in one pass, as in the MATLAB viewer."""
    known = set(state["ids"].tolist())
    del_ids = sorted(int(i) for i in set(del_ids))
    motion_ids = sorted(int(i) for i in set(motion_ids))
    if not set(del_ids) <= known:
        raise ValueError("a delete names an id that is not in this pass")
    if not set(motion_ids) <= set(del_ids):
        raise ValueError("motion deletes must be a subset of the deletes")
    splits = [(int(i), m) for i, m in splits]
    trims = {int(i): m for i, m in (trims or {}).items()}
    if not {i for i, _ in splits} <= known or not set(trims) <= known:
        raise ValueError("a split or a trim names an id that is not in this pass")
    fields = {}
    d1, d2 = state["d1"], state["d2"]
    if splits:
        fields["split_ids"] = _col(i for i, _ in splits)
        fields["split_px"] = _mask_columns([m for _, m in splits], d1, d2)
    if trims:
        order = sorted(trims)
        fields["trim_ids"] = _col(order)
        fields["trim_px"] = _mask_columns([trims[i] for i in order], d1, d2)
    return write_reply(d, req["seq"], del_ids=_col(del_ids), motion_ids=_col(motion_ids),
                       n_seen=float(state["K"]), n_split=float(len(splits)),
                       n_trim=float(len(trims)), **fields)


def reply_merge_none(d: Path, req: dict) -> Path:
    return write_reply(d, req["seq"], n_groups=0.0)


def reply_merge(d: Path, req: dict, state: dict, groups) -> Path:
    """groups: [[id, id, ...], ...].  The first id of a group is the survivor:
    its column takes the merged footprint and trace, the others are removed
    (cnmfe_manual_merge_merge_neurons.m).  Every group has at least two ids and
    no id is in two groups -- the MATLAB merge figure allows the second, and
    then fits the later group to the earlier group's un-merged data."""
    groups = [[int(i) for i in g] for g in groups]
    if not groups:
        return reply_merge_none(d, req)
    flat = [i for g in groups for i in g]
    if any(len(g) < 2 for g in groups):
        raise ValueError("a merge group needs at least two neurons")
    if len(set(flat)) != len(flat):
        raise ValueError("a neuron is in two merge groups, or twice in one")
    if not set(flat) <= set(state["ids"].tolist()):
        raise ValueError("a merge group names an id that is not in this neuron set")
    return write_reply(d, req["seq"], n_groups=float(len(groups)),
                       group_len=_col(len(g) for g in groups), group_ids=_col(flat))


def read_reply_edits(rep: dict, d1: int, d2: int):
    """(splits, trims) of a pass reply as loaded with scipy.io.loadmat: the
    stand-in engine's reading of what reply_pass wrote."""
    def cols(name_ids, name_px):
        if name_ids not in rep:
            return []
        ids = np.asarray(rep[name_ids], np.int64).ravel()
        px = sp.csc_matrix(rep[name_px])
        if px.shape != (d1 * d2, ids.size):
            raise ValueError(f"{name_px} is {px.shape}, expected {(d1 * d2, ids.size)}")
        return [(int(ids[j]), orient.matlab_index_to_mask(px[:, j].indices + 1, d1, d2))
                for j in range(ids.size)]
    return cols("split_ids", "split_px"), dict(cols("trim_ids", "trim_px"))


def read_reply_groups(rep: dict) -> list:
    """Merge groups of a merge reply as loaded with scipy.io.loadmat."""
    n = int(np.asarray(rep.get("n_groups", 0)).ravel()[0])
    if n == 0:
        return []
    lens = np.asarray(rep["group_len"], np.int64).ravel()
    flat = np.asarray(rep["group_ids"], np.int64).ravel()
    if lens.size != n or lens.sum() != flat.size:
        raise ValueError("merge reply: group_len and group_ids disagree")
    out, at = [], 0
    for ln in lens:
        out.append([int(i) for i in flat[at:at + ln]])
        at += int(ln)
    return out


def read_choice(d: Path, seq: int):
    """The button a question was answered with, or None (no reply yet, an
    aborted one, or not a question's reply).  Read-only."""
    try:
        rep = sio.loadmat(str(rep_path(d, seq)))
        if float(np.asarray(rep.get("abort", 0)).ravel()[0]) != 0 or "choice" not in rep:
            return None
        return str(np.asarray(rep["choice"]).ravel()[0]).strip()
    except Exception:
        return None


def reply_abort(d: Path, seq: int) -> Path:
    return write_reply(d, seq, abort=1)


def deleted_before(d: Path, before_seq: int) -> list:
    """The neurons the reviewer deleted in the passes of this review that were
    answered before request before_seq, each as it was shown in the pass that
    deleted it.  One dict per neuron: id, seq and view of that pass, motion
    (deleted as a motion artifact), A (its footprint then, a pixels x 1 csc
    column in MATLAB pixel order).  An id deleted in two passes is listed once,
    as deleted last.

    The folder outlives a review.  A pass answered before the question
    'Existing review found' was asked, or before 'Resume Review' was answered
    with 'Start over', belongs to an earlier review and is left out.

    Read-only.  A request, reply or state file that is missing or cannot be
    read is skipped: this feeds a notice, and half the list is better than
    none."""
    d = Path(d)
    out: dict = {}
    for seq in list_requests(d):
        if seq >= int(before_seq):
            break
        try:
            req = read_request(d, seq)
        except ValueError:
            continue
        if req is None:
            continue
        kind, key = req.get("kind"), req.get("key")
        if kind == "ask" and key == "existing_review":
            out.clear()
            continue
        if kind not in ("ask", "pass") or not rep_path(d, seq).is_file():
            continue
        try:
            rep = sio.loadmat(str(rep_path(d, seq)))
        except Exception:
            continue
        if float(np.asarray(rep.get("abort", 0)).ravel()[0]) != 0:
            continue
        if kind == "ask":
            if key == "resume" and "choice" in rep \
                    and str(np.asarray(rep["choice"]).ravel()[0]).strip() == "Start over":
                out.clear()
            continue
        if "del_ids" not in rep or not state_path(d, seq).is_file():
            continue
        dele = [int(i) for i in np.asarray(rep["del_ids"], np.int64).ravel()]
        if not dele:
            continue
        motion = set(int(i) for i in np.asarray(rep.get("motion_ids", []), np.int64).ravel())
        try:
            st = sio.loadmat(str(state_path(d, seq)), variable_names=["A", "ids"])
            A = sp.csc_matrix(st["A"])
            ids = [int(i) for i in np.asarray(st["ids"], np.int64).ravel()]
        except Exception:
            continue
        if A.shape[1] != len(ids):
            continue
        for ident in dele:
            if ident in ids:
                out[ident] = {"id": ident, "seq": int(seq), "view": str(req.get("view")),
                              "motion": ident in motion, "A": A[:, ids.index(ident)]}
    return [out[i] for i in sorted(out)]


def last_pass_state(d: Path, before_seq: int):
    """The neuron set of the last pass of this review that was answered before
    request before_seq, as it was shown in that pass: {"seq", "ids", "A"} (A:
    pixels x K csc, MATLAB pixel order), or None.  It is the set the reviewer
    last went through; a merge step and a final look do not count.

    As deleted_before: a pass that belongs to an earlier review of the folder
    (before 'Existing review found', or before 'Start over') is left out, and
    a file that cannot be read gives None.  Read-only."""
    d = Path(d)
    last = None
    for seq in list_requests(d):
        if seq >= int(before_seq):
            break
        try:
            req = read_request(d, seq)
        except ValueError:
            continue
        if req is None:
            continue
        kind, key = req.get("kind"), req.get("key")
        if kind == "ask" and key == "existing_review":
            last = None
            continue
        if kind not in ("ask", "pass") or not rep_path(d, seq).is_file():
            continue
        try:
            rep = sio.loadmat(str(rep_path(d, seq)))
        except Exception:
            continue
        if float(np.asarray(rep.get("abort", 0)).ravel()[0]) != 0:
            continue
        if kind == "ask":
            if key == "resume" and "choice" in rep \
                    and str(np.asarray(rep["choice"]).ravel()[0]).strip() == "Start over":
                last = None
            continue
        if "del_ids" in rep and state_path(d, seq).is_file():
            last = seq
    if last is None:
        return None
    try:
        st = sio.loadmat(str(state_path(d, last)), variable_names=["A", "ids"])
        A = sp.csc_matrix(st["A"])
        ids = [int(i) for i in np.asarray(st["ids"], np.int64).ravel()]
    except Exception:
        return None
    if A.shape[1] != len(ids):
        return None
    return {"seq": int(last), "ids": ids, "A": A}


# ------------------------------------------------------------------ journal

class Journal:
    """Every mark of one pass, appended as it is made, so a window that dies
    in the middle of a pass loses nothing.  One JSON object per line; a
    truncated last line (the crash) is ignored on reading."""

    def __init__(self, d: Path, seq: int):
        self.path = journal_path(d, seq)
        self.seq = int(seq)

    def append(self, ident: int, action: str, **extra) -> None:
        rec = {"t": round(time.time(), 2), "seq": self.seq, "id": int(ident),
               "action": action}
        rec.update(extra)
        with open(self.path, "a", encoding="ascii") as fh:
            fh.write(json.dumps(rec) + "\n")
            fh.flush()

    def read(self) -> list:
        out = []
        try:
            lines = self.path.read_text(encoding="ascii", errors="replace").splitlines()
        except OSError:
            return out
        for line in lines:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if isinstance(rec, dict) and rec.get("seq") == self.seq:
                out.append(rec)
        return out

    def replay(self) -> dict:
        """id -> last mark ('keep' | 'delete' | 'motion' | 'undecided')."""
        marks = {}
        for rec in self.read():
            if rec.get("action") in MARK_ACTIONS:
                marks[int(rec["id"])] = rec["action"]
        return marks

    def replay_edits(self) -> list:
        """The splits and trims of the pass still standing, in the order made:
        [(kind, id, px), ...] with kind 'split' | 'trim' | 'trim_cancel' and px
        the mask as 1-based MATLAB pixel indices.  An 'undo_edit' record takes
        the latest one back."""
        out = []
        for rec in self.read():
            act = rec.get("action")
            if act in EDIT_ACTIONS:
                out.append((act, int(rec["id"]), [int(i) for i in rec.get("px", [])]))
            elif act == "undo_edit" and out:
                out.pop()
        return out

    def replay_groups(self) -> list:
        """Merge groups still standing ([[survivor id, id, ...], ...]); an
        'undo_group' record takes the latest one back."""
        out = []
        for rec in self.read():
            act = rec.get("action")
            if act == "group":
                out.append([int(i) for i in rec.get("ids", [])])
            elif act == "undo_group" and out:
                out.pop()
        return out
