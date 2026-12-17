"""Replay a recorded window review, then add ONE decision at its last question:
one neuron deleted as a motion artifact, as if it had been marked in the final
look before "Save now".

Usage:
  replay_plus_one.py <label> <session copy> <engine root> <record .review_ui folder>
                     <out dir> --delete-number N | --delete-id ID
                     [--pool N] [--interval S] [--stop-below GB] [--stop-always]
                     [--test-save-anyway]

Why: in the second real pass (2026-12-16) the saved neuron #135 was the
motion-deleted #205 under another number.  Julian: "Can we just call #135 a
motion delete by editing the decisions?", then "yes, do the replay".  The
decisions were applied by MATLAB as they were made, so the only way to edit
one is to let MATLAB apply them again.

What it does, on a FRESH copy of the session (no result, no checkpoint, no
.review_ui):

1. Starts the engine as the window does (review_ui.engine.launch) and answers
   every request up to the record's last question with the RECORDED reply
   file, byte for byte.  Before each answer the new request must equal the
   recorded one (kind, key, title, text, buttons, view, set size), and every
   neuron set MATLAB hands over (state file) must equal the recorded one value
   for value: ids, A, C, C_raw, S, sim.
2. The record's last question must be "Final Check" with a look, answered
   "Save now".  Here it is answered "Delete neurons" instead.
3. MATLAB then opens the script's footprint pass on the same set.  It is
   answered as the window answers it for a mark made in the look: that one id
   deleted, as motion (protocol.reply_pass).
4. "Video Check" is answered "Skip" (as in every recorded case).
5. MATLAB updates and asks "Final Check" again, with a new look.  The window's
   notice rule (review_app.find_reshaped: a footprint reshaped by the update,
   or a cell taken over by a deleted one) is run on that set.  If it names no
   cell the answer is "Save now".  If it names one, or with --stop-always,
   the engine is asked to stop (review_ui.engine.stop: abort.flag; its
   checkpoint stays) so that a person can look before anything is saved.

If the run parts from the record anywhere, the engine is asked to stop and the
program says where.  The record is only read.  Nothing is ended, except the
tree this program started when free physical memory falls below --stop-below
GB (default 10).  --pool N is for the mini session only; never at full size.
--test-save-anyway answers "Save now" even when the notice names a cell: it
exists to check the save branch on the mini session, whose footprints jump at
every update, and is refused without --pool.

Exit code: 0 saved, 3 stopped before the save because the notice named a cell
(or --stop-always), 1 anything else.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import scipy.io as sio
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
AGENT = HERE.parents[2]
TOOLS = AGENT / "eval" / "review_ui_compare_2026-12" / "tools"
sys.path.insert(0, str(AGENT))
sys.path.insert(0, str(TOOLS))
from review_ui import engine, protocol  # noqa: E402
from review_ui.review_app import LIKE_MIN, TAKEN_MARGIN, WEAK_SIM, find_reshaped  # noqa: E402
from tree_sampler import TreeSampler, now, warm_up  # noqa: E402

GB = 1024.0 ** 3
DELETE_BUTTON = "Delete neurons"
SAVE_BUTTON = "Save now"
ASK_KEYS = ("kind", "key", "title", "text", "buttons", "default")


def compare_request(new: dict, old: dict) -> list:
    """Differences between a new request and the recorded one (token aside)."""
    keys = {"ask": ASK_KEYS + ("look", "n", "n_review"),
            "pass": ("kind", "view", "n", "n_review"),
            "merge": ("kind", "n", "n_review"),
            "done": ("kind", "n_final", "n_keep", "n_motion")}
    if new.get("kind") != old.get("kind"):
        return [f"kind '{new.get('kind')}', recorded '{old.get('kind')}'"]
    return [f"{k} {new.get(k)!r}, recorded {old.get(k)!r}"
            for k in keys[new["kind"]] if new.get(k) != old.get(k)]


def compare_states(new_path: Path, old_path: Path) -> list:
    """Differences between two state files, value for value.  [] = equal."""
    a, b = sio.loadmat(str(new_path)), sio.loadmat(str(old_path))
    diffs = []
    ia = np.asarray(a["ids"]).ravel().astype(np.int64)
    ib = np.asarray(b["ids"]).ravel().astype(np.int64)
    if ia.size != ib.size or not np.array_equal(ia, ib):
        first = next((k for k in range(min(ia.size, ib.size)) if ia[k] != ib[k]),
                     min(ia.size, ib.size))
        return [f"ids differ ({ia.size} vs {ib.size} neurons; first difference at position "
                f"{first + 1})"]
    for name in ("d1", "d2", "sim", "C", "C_raw", "S"):
        if (name in a) != (name in b):
            diffs.append(f"{name} is in one file only")
            continue
        if name not in a:
            continue
        x, y = np.asarray(a[name], np.float64), np.asarray(b[name], np.float64)
        if x.shape != y.shape:
            diffs.append(f"{name} shape {x.shape}, recorded {y.shape}")
        elif not np.array_equal(x, y, equal_nan=True):
            diffs.append(f"{name} differs, largest difference {np.nanmax(np.abs(x - y)):.3g}")
    A, B = sp.csc_matrix(a["A"]), sp.csc_matrix(b["A"])
    if A.shape != B.shape:
        diffs.append(f"A shape {A.shape}, recorded {B.shape}")
    else:
        D = (A - B).tocsc()
        if D.nnz and np.abs(D.data).max() > 0:
            diffs.append(f"A differs, largest difference {np.abs(D.data).max():.3g}")
    return diffs


def main(argv) -> int:
    args, opts, flags = [], {}, set()
    it = iter(argv)
    for a in it:
        if a in ("--pool", "--interval", "--stop-below", "--delete-number", "--delete-id"):
            opts[a] = next(it)
        elif a in ("--stop-always", "--test-save-anyway"):
            flags.add(a)
        else:
            args.append(a)
    if len(args) != 5 or ("--delete-number" in opts) == ("--delete-id" in opts):
        print(__doc__)
        return 2
    label = args[0]
    sd, root, rec, out = (Path(a).resolve() for a in args[1:])
    pool = int(opts["--pool"]) if "--pool" in opts else None
    interval = float(opts.get("--interval", 2.0))
    stop_below = float(opts.get("--stop-below", 10.0))
    if "--test-save-anyway" in flags and (pool is None or "--stop-always" in flags):
        print("REFUSED: --test-save-anyway is for the mini session (with --pool), and not "
              "with --stop-always")
        return 2

    for name in ("labels.mat", "review_checkpoint.mat", ".review_ui", "review_meta.txt"):
        if (sd / name).exists():
            print(f"REFUSED: {sd} already holds {name}; a copy is never run twice")
            return 2
    low = str(sd).lower()
    if low.startswith("d:\\julian_cnmfe") or low.startswith("\\\\") or low.startswith("x:"):
        print("REFUSED: the session copy is in a protected place")
        return 2
    if out == sd or sd in out.parents:
        print("REFUSED: the out folder lies inside the session copy")
        return 2
    if not rec.is_dir() or rec == protocol.ui_dir(sd) or rec.parent == sd:
        print(f"REFUSED: record folder {rec}")
        return 2
    out.mkdir(parents=True, exist_ok=True)
    summary = out / f"run_summary_{label}.txt"
    if summary.exists():
        print(f"REFUSED: {summary} exists already")
        return 2

    # the record: the requests of the engine that wrote request 1, up to 'done'
    old_reqs = {}
    token0 = None
    for s in protocol.list_requests(rec):
        rq = json.loads(protocol.req_path(rec, s).read_text(encoding="utf-8", errors="replace"))
        if token0 is None:
            token0 = rq.get("token")
        if rq.get("token") != token0:
            continue
        old_reqs[s] = rq
        if rq["kind"] == "done":
            break
    last = max(old_reqs)
    if old_reqs[last]["kind"] != "done" or sorted(old_reqs) != list(range(1, last + 1)):
        print("the record is not one finished review numbered from 1")
        return 2
    for s, rq in old_reqs.items():
        if rq["kind"] != "done" and not protocol.rep_path(rec, s).is_file():
            print(f"the record has no reply to request {s}")
            return 2
    dev = last - 1
    dq = old_reqs[dev]
    if not (dq["kind"] == "ask" and dq.get("key") == "final_check" and dq.get("look")
            and protocol.read_choice(rec, dev) == SAVE_BUTTON
            and protocol.state_path(rec, dev).is_file()):
        print(f"the record's last question (request {dev}) is not a 'Final Check' with a look "
              f"that was answered '{SAVE_BUTTON}'")
        return 2
    n_review = int(old_reqs[1].get("n_review") or dq.get("n_review"))
    num, _n_cand, _note = protocol.candidate_numbers(rec.parent, n_review)
    num = [int(v) for v in num]

    def name(ident):
        return f"#{num[ident - 1]} (id {ident})" if 1 <= ident <= n_review else f"new neuron id {ident}"

    if "--delete-id" in opts:
        target = int(opts["--delete-id"])
    else:
        want = int(opts["--delete-number"])
        if num.count(want) != 1:
            print(f"candidate number {want} is not one of the {n_review} review candidates")
            return 2
        target = num.index(want) + 1
    rec_ids = np.asarray(sio.loadmat(str(protocol.state_path(rec, dev)),
                                     variable_names=["ids"])["ids"]).ravel().astype(int).tolist()
    if target not in rec_ids:
        print(f"{name(target)} is not in the set the record saved (request {dev})")
        return 2

    lines = []

    def say(text=""):
        lines.append(text)
        print(text, flush=True)

    say(f"run {label}: the recorded review replayed, plus one motion delete at its last question")
    say(f"session copy: {sd}")
    say(f"engine root:  {root}")
    say(f"record:       {rec} (requests 1..{last}, token {token0})")
    say(f"the one added decision: {name(target)} deleted as motion at request {dev} "
        f"(recorded answer there: '{SAVE_BUTTON}', {len(rec_ids)} neurons)")
    say(f"notice rule: similarity below {WEAK_SIM}, or a match of {LIKE_MIN} or more to a deleted "
        f"cell that is {TAKEN_MARGIN} above the match to itself")
    say(f"free physical memory before the launch: {psutil.virtual_memory().available / GB:.1f} GB")
    say(f"process listing warmed up in {warm_up():.1f} s")
    t0 = time.time()
    run = engine.launch(sd, engine_root=root, pool=pool)
    proc = run["proc"]
    d = run["folder"]
    say(f"launched {now()}: launcher pid {proc.pid}, engine log {run['log'].name}, "
        f"token {run['token']}, pool {pool}")
    smp = TreeSampler(proc.pid, out, log_path=run["log"], label=label)
    (out / f"run_info_{label}.json").write_text(json.dumps(
        {"label": label, "launcher_pid": proc.pid, "started": now(), "session": str(sd),
         "log": str(run["log"]), "pool": pool, "delete_id": target}, indent=1), encoding="ascii")

    seen = set()
    parted = None
    done = False
    stopped_low = False
    stopped_notice = None          # the cells the notice named, when that stopped the run
    named = None                   # what the notice named at the new Final Check
    states_equal = 0
    result = {"label": label, "delete_id": target, "delete_number": num[target - 1]
              if target <= n_review else None, "deviation_request": dev}
    beat = 0.0
    next_sample = 0.0
    rc = None
    t_end = None

    def part(why):
        nonlocal parted
        parted = why
        say(f"  PARTED at {now()}: {why} -> {engine.stop(sd)}")

    while True:
        t = time.time()
        if t - beat > 2.0 and rc is None:
            protocol.touch_window_alive(d)
            beat = t
        smp.read_log()
        if t >= next_sample:
            row = smp.sample()
            next_sample = t + interval
            if row["free_phys_gb"] < stop_below and not stopped_low and proc.poll() is None:
                stopped_low = True
                smp.event(f"LOW MEMORY {row['free_phys_gb']} GB free: ending the tree of launcher "
                          f"pid {proc.pid}")
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                               capture_output=True, text=True)
        if not done and parted is None and stopped_notice is None:
            try:
                req = protocol.pending_request(d, token=run["token"])
            except ValueError as exc:
                req = None
                part(f"a malformed request: {exc}")
            if req is not None and req["seq"] not in seen:
                seq = req["seq"]
                seen.add(seq)
                smp.event(f"REQUEST {seq} {req['kind']} "
                          + " ".join(f"{k}={req.get(k)}" for k in ("key", "view", "n", "n_final")
                                     if req.get(k) is not None))
                what = req["kind"] + (f" {req.get('key')}" if req["kind"] == "ask" else "") \
                    + (f" {req.get('view')} n {req.get('n')}" if req["kind"] == "pass" else "") \
                    + (f" n {req.get('n')}" if req["kind"] == "merge" else "")
                if seq <= dev:
                    # ---- the recorded part
                    old = old_reqs[seq]
                    diffs = compare_request(req, old)
                    has_state = protocol.state_path(rec, seq).is_file()
                    if not diffs and has_state != protocol.state_path(d, seq).is_file():
                        diffs.append("a neuron set came with one of the two requests only")
                    if not diffs and has_state:
                        diffs = compare_states(protocol.state_path(d, seq),
                                               protocol.state_path(rec, seq))
                        states_equal += 0 if diffs else 1
                    if diffs:
                        part(f"request {seq}: " + "; ".join(diffs))
                    elif seq < dev:
                        data = protocol.rep_path(rec, seq).read_bytes()
                        dest = protocol.rep_path(d, seq)
                        tmp = dest.with_name(dest.name + ".tmp")
                        with open(tmp, "xb") as fh:
                            fh.write(data)
                        os.replace(tmp, dest)
                        say(f"  {now()} request {seq:04d} {what}: equals the record"
                            + (", its neuron set value for value" if has_state else "")
                            + f"; answered with the recorded reply ({len(data)} bytes)")
                        smp.event(f"REPLY {seq} written ({len(data)} bytes)")
                    else:
                        protocol.reply_ask(d, req, DELETE_BUTTON)
                        say(f"  {now()} request {seq:04d} {what}: equals the record, its "
                            f"{req.get('n')} neurons value for value. THE REPLAY ENDS HERE: "
                            f"answered '{DELETE_BUTTON}' (recorded: '{SAVE_BUTTON}')")
                        smp.event(f"REPLY {seq} written: {DELETE_BUTTON}")
                elif seq == dev + 1:
                    # ---- the pass MATLAB opens on the same set
                    try:
                        st = protocol.load_state(d, seq)
                    except Exception as exc:
                        st = None
                        part(f"request {seq}: its neuron set cannot be read: {exc}")
                    if st is not None:
                        ids = [int(i) for i in st["ids"]]
                        if not (req["kind"] == "pass" and req.get("view") == "footprint"
                                and ids == rec_ids):
                            part(f"request {seq} is not a footprint pass over the set of "
                                 f"request {dev} ({what}, {len(ids)} neurons)")
                        else:
                            protocol.Journal(d, seq).append(
                                target, "motion", number=result["delete_number"],
                                source=f"replay_plus_one, added to the record at request {dev}")
                            protocol.reply_pass(d, req, st, [target], [target])
                            say(f"  {now()} request {seq:04d} {what}: the set of request {dev}; "
                                f"answered: {name(target)} deleted as motion, the other "
                                f"{len(ids) - 1} kept")
                            smp.event(f"REPLY {seq} written: delete id {target} as motion")
                elif req["kind"] == "ask" and req.get("key") == "video_after_delete" \
                        and named is None:
                    protocol.reply_ask(d, req, "Skip")
                    say(f"  {now()} request {seq:04d} {what}: answered 'Skip'")
                    smp.event(f"REPLY {seq} written: Skip")
                elif req["kind"] == "ask" and req.get("key") == "final_check" and named is None:
                    # ---- the new Final Check: the notice decides
                    try:
                        st = protocol.load_state(d, seq)
                        found = find_reshaped(d, st, seq)
                    except Exception as exc:
                        st = None
                        part(f"request {seq}: the new set cannot be read or checked: {exc}")
                    if st is not None:
                        ids = [int(i) for i in st["ids"]]
                        named = []
                        for k in sorted(found):
                            e = found[k]
                            like = e.get("like")
                            named.append({
                                "id": ids[k], "name": name(ids[k]), "sim": e["sim"],
                                "own": e.get("own"), "taken": bool(e.get("taken")),
                                "like": None if like is None else
                                {"id": like["id"], "name": name(like["id"]), "cos": like["cos"],
                                 "motion": bool(like["motion"])}})
                        result.update(new_final_request=seq, n_after=len(ids), named=named,
                                      target_still_there=target in ids,
                                      min_sim=round(float(np.min(st["sim"])), 3) if len(ids) else None)
                        say(f"  {now()} request {seq:04d} {what}: {len(ids)} neurons after the "
                            f"update; {name(target)} gone: {target not in ids}; lowest similarity "
                            f"to the footprint before the update: {result['min_sim']}")
                        for e in named:
                            lk = e["like"]
                            say(f"      NOTICE names {e['name']}: similarity {e['sim']:.2f}"
                                + ("" if e["own"] is None else f", match to itself {e['own']:.2f}")
                                + ("" if lk is None else
                                   f", match {lk['cos']:.2f} to deleted {lk['name']}"
                                   + (" (motion)" if lk["motion"] else ""))
                                + (" -- TAKEN OVER" if e["taken"] else ""))
                        if target in ids:
                            part(f"request {seq}: {name(target)} is still in the set")
                        elif (named and "--test-save-anyway" not in flags) \
                                or "--stop-always" in flags:
                            stopped_notice = named
                            why = (f"the notice names {len(named)} cell(s)" if named
                                   else "--stop-always")
                            say(f"  NOT SAVED: {why} -> {engine.stop(sd)}")
                            smp.event(f"STOP requested at request {seq}: {why}")
                        else:
                            protocol.reply_ask(d, req, SAVE_BUTTON)
                            say(f"      the notice names no cell: answered '{SAVE_BUTTON}'"
                                if not named else
                                f"      --test-save-anyway: answered '{SAVE_BUTTON}' although "
                                f"the notice names {len(named)} cell(s)")
                            smp.event(f"REPLY {seq} written: {SAVE_BUTTON}")
                elif req["kind"] == "done" and named is not None:
                    done = True
                    result.update(n_final=req.get("n_final"), n_keep=req.get("n_keep"),
                                  n_motion=req.get("n_motion"))
                    say(f"  {now()} request {seq:04d} done: n_final {req.get('n_final')}, n_keep "
                        f"{req.get('n_keep')}, n_motion {req.get('n_motion')} (recorded review: "
                        f"{old_reqs[last].get('n_final')}, {old_reqs[last].get('n_keep')}, "
                        f"{old_reqs[last].get('n_motion')})")
                else:
                    part(f"request {seq} ({what}) is not expected after the added decision")
        if rc is None and proc.poll() is not None:
            rc = proc.returncode
            t_end = time.time()
            smp.event(f"EXIT launcher pid {proc.pid} exit code {rc}")
        if rc is not None:
            left = smp.alive_pids()
            if not left or time.time() - t_end > 300:
                break
        time.sleep(0.2)
    took = time.time() - t0
    smp.sample(note="after the run")
    left = smp.alive_pids()
    smp.close()

    say(f"launcher exit code: {rc}; run time {took:.0f} s ({took / 60:.1f} min); ended {now()}")
    say(f"requests answered or seen: {sorted(seen)}; 'done' request seen: {done}")
    say(f"neuron sets of the recorded part that equal the record value for value: {states_equal}")
    if parted:
        say(f"PARTED FROM THE PLAN: {parted}")
    if stopped_notice is not None:
        say(f"STOPPED BEFORE THE SAVE: the notice named {len(stopped_notice)} cell(s)"
            + (" (--stop-always)" if "--stop-always" in flags else ""))
    if stopped_low:
        say(f"STOPPED BY THIS PROGRAM: free physical memory fell below {stop_below} GB")
    say(f"processes of this run's tree seen: {len(smp.seen)}; still alive now: {left}")
    say(f"free physical memory after the run: {psutil.virtual_memory().available / GB:.1f} GB")
    text = run["log"].read_text(encoding="utf-8", errors="replace").splitlines()
    say(f"engine log {run['log']}: {len(text)} lines")
    say("---- lines with warning / error / interrupted / not split ----")
    hits = [ln for ln in text if any(k in ln.lower() for k in
                                    ("warning", "error", "interrupted", "was not split",
                                     "was not trimmed", "skipped"))]
    for ln in hits:
        say(ln)
    say(f"({len(hits)} such line(s))")
    say("---- log tail ----")
    for ln in text[-16:]:
        say(ln)
    need = ["labels.mat", "review_meta.txt", "neuron.mat", "A.txt", "C.txt", "C_raw.txt",
            "S.txt", "C_df.txt", "Cnn.txt", "ROIs.jpg", "Coor.mat", "spatial_footprints.mat"]
    missing = [n for n in need if not (sd / n).is_file()]
    say(f"standard outputs present: {len(need) - len(missing)} of {len(need)}"
        + (f"; MISSING {missing}" if missing else ""))
    say(f"review_checkpoint.mat left: {(sd / 'review_checkpoint.mat').exists()}")
    same = sum(1 for s in sorted(seen) if s < dev and protocol.rep_path(d, s).is_file()
               and protocol.rep_path(d, s).read_bytes() == protocol.rep_path(rec, s).read_bytes())
    say(f"reply files of the recorded part that are byte-identical to the record: {same} of "
        f"{dev - 1}")
    saved = bool(rc == 0 and done and not parted and not left and not missing
                 and stopped_notice is None and not stopped_low)
    result.update(saved=saved, parted=parted, stopped_before_save=stopped_notice is not None,
                  launcher_exit_code=rc, states_equal=states_equal,
                  replies_identical=same, run_seconds=round(took, 1))
    (out / f"plus_one_{label}.json").write_text(json.dumps(result, indent=1), encoding="ascii")
    with open(summary, "x", encoding="ascii", errors="replace", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    if saved:
        return 0
    if stopped_notice is not None and not parted and not stopped_low and not left:
        return 3
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
