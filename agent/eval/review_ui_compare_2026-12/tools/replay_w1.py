"""Replay a recorded window review through the window path, with no window.

Usage:
  replay_w1.py <label> <session copy> <engine root> <record .review_ui folder>
               <out dir> [--pool N] [--interval S]

Starts the engine as the window does (review_ui.engine.launch: the edited
script under `matlab -batch`, REVIEW_UI set), keeps the window heartbeat fresh
(every 2 s) and answers each request with the RECORDED reply file of the same
number, byte for byte, written as the protocol writes (temporary name, then
rename).

Before each answer the new request is compared with the recorded one: kind,
key and title and text and buttons (a question), view (a pass), set size (a
pass or a merge step); and for a pass or a merge step the ids of the new state
file must equal the recorded ones, in order.  If anything differs the engine
is asked to stop (review_ui.engine.stop: abort.flag; its checkpoint stays) and
the program reports where the run parted from the record.

The record is only read.  The session copy must be fresh (no result, no
checkpoint, no .review_ui).  The process tree of the launcher this program
started is sampled (tree_sampler.py); nothing is ended, except -- as the brief
allows -- the tree this program started when free physical memory falls below
--stop-below GB (default 10).

--pool N is for the mini-session check only; never at full size.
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

HERE = Path(__file__).resolve().parent
AGENT = HERE.parents[2]
sys.path.insert(0, str(AGENT))
sys.path.insert(0, str(HERE))
from review_ui import engine, protocol  # noqa: E402
from tree_sampler import TreeSampler, now, warm_up  # noqa: E402

GB = 1024.0 ** 3


def state_ids(path: Path) -> list:
    m = sio.loadmat(str(path), variable_names=["ids"])
    return np.asarray(m["ids"]).ravel().astype(int).tolist()


def compare_request(new: dict, old: dict) -> list:
    """Differences between a new request and the recorded one (token aside)."""
    keys = {"ask": ("kind", "key", "title", "text", "buttons", "default"),
            "pass": ("kind", "view", "n", "n_review"),
            "merge": ("kind", "n", "n_review"),
            "done": ("kind", "n_final", "n_keep", "n_motion")}
    diffs = []
    if new.get("kind") != old.get("kind"):
        return [f"kind '{new.get('kind')}', recorded '{old.get('kind')}'"]
    for k in keys[new["kind"]]:
        if new.get(k) != old.get(k):
            diffs.append(f"{k} {new.get(k)!r}, recorded {old.get(k)!r}")
    return diffs


def main(argv) -> int:
    args, opts = [], {}
    it = iter(argv)
    for a in it:
        if a in ("--pool", "--interval", "--stop-below"):
            opts[a] = next(it)
        else:
            args.append(a)
    if len(args) != 5:
        print(__doc__)
        return 2
    label = args[0]
    sd, root, rec, out = (Path(a).resolve() for a in args[1:])
    pool = int(opts["--pool"]) if "--pool" in opts else None
    interval = float(opts.get("--interval", 2.0))
    stop_below = float(opts.get("--stop-below", 10.0))

    for name in ("labels.mat", "review_checkpoint.mat", ".review_ui", "review_meta.txt"):
        if (sd / name).exists():
            print(f"REFUSED: {sd} already holds {name}; a copy is never run twice")
            return 2
    low = str(sd).lower()
    if low.startswith("d:\\julian_cnmfe") or "realpass_pnb106" in low or low.startswith("\\\\"):
        print("REFUSED: the session copy is in a protected place")
        return 2
    if out == sd or sd in out.parents:
        print("REFUSED: the out folder lies inside the session copy")
        return 2
    if not rec.is_dir() or rec == protocol.ui_dir(sd):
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

    lines = []

    def say(text=""):
        lines.append(text)
        print(text, flush=True)

    say(f"run {label}: window path, answered with the recorded reply files")
    say(f"session copy: {sd}")
    say(f"engine root:  {root}")
    say(f"record:       {rec} (requests 1..{last}, token {token0})")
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
         "log": str(run["log"]), "pool": pool}, indent=1), encoding="ascii")

    seen = set()
    parted = None
    done = False
    stopped_low = False
    beat = 0.0
    next_sample = 0.0
    rc = None
    t_end = None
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
        if not done and parted is None:
            try:
                req = protocol.pending_request(d, token=run["token"])
            except ValueError as exc:
                req = None
                parted = f"a malformed request: {exc}"
                say(f"  PARTED: {parted} -> {engine.stop(sd)}")
            if req is not None and req["seq"] not in seen:
                seq = req["seq"]
                seen.add(seq)
                smp.event(f"REQUEST {seq} {req['kind']} "
                          + " ".join(f"{k}={req.get(k)}" for k in ("key", "view", "n", "n_final")
                                     if req.get(k) is not None))
                old = old_reqs.get(seq)
                diffs = ([f"request {seq} is not in the record"] if old is None
                         else compare_request(req, old))
                if not diffs and req["kind"] in ("pass", "merge"):
                    new_ids = state_ids(protocol.state_path(d, seq))
                    old_ids = state_ids(protocol.state_path(rec, seq))
                    if new_ids != old_ids:
                        first = next((k for k in range(min(len(new_ids), len(old_ids)))
                                      if new_ids[k] != old_ids[k]), min(len(new_ids), len(old_ids)))
                        diffs.append(f"ids of the state file differ from the recorded ones "
                                     f"({len(new_ids)} vs {len(old_ids)} neurons; first difference "
                                     f"at position {first + 1})")
                if diffs:
                    parted = f"request {seq}: " + "; ".join(diffs)
                    say(f"  PARTED at {now()}: {parted} -> {engine.stop(sd)}")
                elif req["kind"] == "done":
                    done = True
                    say(f"  {now()} request {seq:04d} done: n_final {req.get('n_final')}, n_keep "
                        f"{req.get('n_keep')}, n_motion {req.get('n_motion')} = recorded")
                else:
                    data = protocol.rep_path(rec, seq).read_bytes()
                    dest = protocol.rep_path(d, seq)
                    tmp = dest.with_name(dest.name + ".tmp")
                    with open(tmp, "xb") as fh:
                        fh.write(data)
                    os.replace(tmp, dest)
                    what = req["kind"] + (f" {req.get('key')}" if req["kind"] == "ask" else "") \
                        + (f" {req.get('view')} n {req.get('n')}" if req["kind"] == "pass" else "") \
                        + (f" n {req.get('n')}" if req["kind"] == "merge" else "")
                    say(f"  {now()} request {seq:04d} {what}: equals the record; answered with the "
                        f"recorded reply ({len(data)} bytes)")
                    smp.event(f"REPLY {seq} written ({len(data)} bytes)")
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
    if parted:
        say(f"PARTED FROM THE RECORD: {parted}")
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
    # the replies in the copy must be the recorded bytes
    same = sum(1 for s in sorted(seen) if protocol.rep_path(d, s).is_file()
               and protocol.rep_path(d, s).read_bytes() == protocol.rep_path(rec, s).read_bytes())
    say(f"reply files in the copy that are byte-identical to the record: {same} of "
        f"{sum(1 for s in seen if protocol.rep_path(d, s).is_file())}")
    with open(summary, "x", encoding="ascii", errors="replace", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    return 0 if (rc == 0 and done and not parted and not left and not missing) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
