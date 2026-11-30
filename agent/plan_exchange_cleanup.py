"""
plan_exchange_cleanup.py -- periodic clean-up plan for the review exchange
(<EXCHANGE_ROOT>/inbox and <EXCHANGE_ROOT>/outbox).  Run it every few months.

SAFETY.  This script is READ-ONLY on the server, on DATA_PARENT and on the
backup mirror.  It never deletes, moves or writes anything on the server, and
there is no delete, move or rename call in this file.  Its only writes are the
report files in a NEW local run folder
    DATA_PARENT/.exchange_cleanup/<YYYY-MM-DD_HHMMSS>/
(a dot folder, so every scanner skips it).  The deletion is a human action:
`verify` prints a four-line PowerShell block for the operator to paste (it shows
progress, skips folders already gone and ends with a total); that text is the
only place a delete verb appears here, and this script never runs it.

    python agent/plan_exchange_cleanup.py plan                # ~15 min over the network
    python agent/plan_exchange_cleanup.py verify <run folder>  # right before deleting

PLAN walks inbox/ and outbox/, finds every session folder (the top-most folder
holding review_neuron.mat, labels.mat, neuron.mat or run_final_review.m; park
folders such as .gsig9_wrongparams inside it count as part of it), matches it to
the local session by name (an operator park prefix like ".stale_x_" is stripped;
a renamed bundle is matched by a byte-identical review_neuron.mat) and sorts it:

  DELETE  inbox : labels.mat md5-equal to the local live labels.mat or to a
                  parked .rereview/ copy (a return without labels.mat qualifies
                  when the local session is labelled), AND every file in it has
                  a same-size copy in the local session (live, .rereview/ or
                  .pre_ingest/; exempt: the movie .mat when the session has its
                  .tif, junk like .DS_Store, and ingest's CENTRAL_ONLY files
                  such as red_guide.png, whose home is the retro project).
          outbox: the local session is labelled (a re-review bundle: its return
                  is parked locally and no request is open).
          Both also need: the whole local session on the backup mirror, file
          for file at the same size, and no server file newer than --min-age-days.
  DECIDE  outdated, but something in it exists only on the server, or it needs a
          human: an ingested return with server-only files, a return never
          ingested although the session is labelled, an operator-set-aside
          return, a retired session's return, a stale bundle (session re-run
          since the push, still unlabelled).
  KEEP    in use or unresolvable: a bundle still out for review (identical
          review_neuron.mat), a return not ingested yet (incl. partial ones),
          an open re-review, a training sandbox, no or ambiguous local match,
          and every DELETE candidate held back by the mirror or age gate.

VERIFY re-checks every DELETE row of a run (server folder unchanged since the
plan, local session still labelled and still on the mirror, inbox labels.mat
still equal to the local copy, path inside inbox/ or outbox/ and below the
reviewer level) and writes delete_verified.txt plus the operator command.

Options: --exchange, --data-parent, --mirror (defaults from local_config:
CNMFE_EXCHANGE_ROOT, CNMFE_DATA_PARENT, CNMFE_BACKUP_MIRROR), --min-age-days (7).
"""
import argparse
import csv
import hashlib
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(AGENT_DIR))
from local_config import BACKUP_MIRROR, DATA_PARENT, EXCHANGE_ROOT
from ingest_returns import CENTRAL_ONLY, PROVENANCE_NAME, TRAINING_MARKER
from review_prep import (ASSIGNMENT_MARKER, REREVIEW_MARKER, parked_versions, read_kv,
                         rereview_state)

TOPS = ("inbox", "outbox")
MARKERS = {"review_neuron.mat", "labels.mat", "neuron.mat", "run_final_review.m"}
JUNK = {".DS_Store", "Thumbs.db", "desktop.ini"}
RUN_DIRNAME = ".exchange_cleanup"
STAMP_FMT = "%Y-%m-%d %H:%M:%S"


def is_junk(name: str) -> bool:
    return name in JUNK or name.startswith("._")


# ---------------------------------------------------------------- inventory
def inventory(exchange: Path):
    """[(top, rel_parts, size, mtime_str)] for every file under inbox/ and outbox/."""
    out = []
    for top in TOPS:
        root = exchange / top
        if not root.is_dir():
            print(f"  NOTE: {root} not found; nothing to plan there.")
            continue
        stack = [root]
        while stack:
            d = stack.pop()
            try:
                with os.scandir(d) as it:
                    for e in it:
                        if e.is_dir(follow_symlinks=False):
                            stack.append(Path(e.path))
                        elif e.is_file(follow_symlinks=False):
                            st = e.stat()
                            rel = Path(e.path).relative_to(root).parts
                            out.append((top, rel, st.st_size,
                                        datetime.fromtimestamp(st.st_mtime).strftime(STAMP_FMT)))
            except OSError as ex:
                print(f"  ERROR reading {d}: {ex}")
    return out


def group_sessions(files):
    """Top-most session folders and the files under each; files outside any = loose."""
    marked = set()
    for top, rel, _, _ in files:
        # at least <reviewer>/<session>: a stray marker file at inbox/ or
        # inbox/<reviewer>/ level must never turn that whole level into a "session"
        if rel[-1] in MARKERS and len(rel) >= 3:
            marked.add((top, rel[:-1]))
    sessions = set()
    for top, d in marked:
        if not any((top, d[:i]) in marked for i in range(1, len(d))):
            sessions.add((top, d))
    members = defaultdict(list)
    loose = []
    for top, rel, size, mtime in files:
        owner = None
        for i in range(1, len(rel)):
            if (top, rel[:i]) in sessions:
                owner = (top, rel[:i])
                break
        if owner is None:
            loose.append((top, rel, size, mtime))
        else:
            members[owner].append((rel[len(owner[1]):], size, mtime))
    return sorted(sessions), members, loose


# ---------------------------------------------------------------- local side
def base_name(folder: str) -> str:
    """Strip an operator park prefix: '.stale_x_AVG5x-TSeries-...' -> 'AVG5x-TSeries-...'."""
    if folder.startswith("."):
        hits = [i for i in (folder.find("AVG"), folder.find("TSeries")) if i > 0]
        if hits:
            return folder[min(hits):]
    return folder


def local_index(data_parent: Path):
    """name -> [session dirs]; covers {area}/{task}/{s} and {area}/.excluded/{task}/{s}."""
    idx = defaultdict(list)
    for area in sorted(data_parent.iterdir()):
        if not area.is_dir() or area.name.startswith("."):
            continue
        for task in sorted(area.iterdir()):
            if not task.is_dir():
                continue
            if task.name == ".excluded":
                tasks = [t for t in task.iterdir() if t.is_dir()]
            elif task.name.startswith("."):
                continue
            else:
                tasks = [task]
            for t in tasks:
                for s in t.iterdir():
                    if s.is_dir():
                        idx[s.name].append(s)
    return idx


class Hasher:
    def __init__(self):
        self.cache = {}

    def md5(self, p: Path):
        k = str(p)
        if k not in self.cache:
            h = hashlib.md5()
            try:
                with open(p, "rb") as f:
                    for chunk in iter(lambda: f.read(8 << 20), b""):
                        h.update(chunk)
                self.cache[k] = h.hexdigest()
            except OSError:
                self.cache[k] = None
        return self.cache[k]


def fsize(p: Path):
    try:
        return p.stat().st_size
    except OSError:
        return None


def mirror_check(local: Path, data_parent: Path, mirror: str, cache: dict):
    """(ok, n_files_not_on_mirror) for the whole local session folder."""
    k = str(local)
    if k in cache:
        return cache[k]
    if not mirror:
        cache[k] = (False, -1)
        return cache[k]
    mroot = Path(mirror) / local.relative_to(data_parent)
    bad = 0
    for root, _, names in os.walk(local):
        for n in names:
            lp = Path(root) / n
            if fsize(mroot / lp.relative_to(local)) != fsize(lp):
                bad += 1
    cache[k] = (bad == 0, bad)
    return cache[k]


def labelled(local: Path) -> bool:
    s = fsize(local / "labels.mat")
    return bool(s)


# ---------------------------------------------------------------- classify
def classify(exchange: Path, data_parent: Path, mirror: str, min_age_days: float, files):
    sessions, members, loose = group_sessions(files)
    idx = local_index(data_parent)
    rn_by_size = None
    hasher = Hasher()
    mcache = {}
    now = time.time()
    rows, server_only = [], []

    for top, d in sessions:
        sdir = exchange / top / Path(*d)
        flist = members[(top, d)]
        names = {rel[-1] for rel, _, _ in flist if len(rel) == 1}
        newest = max((m for _, _, m in flist), default="")
        age = (now - datetime.strptime(newest, STAMP_FMT).timestamp()) / 86400 if newest else 0
        set_aside = any(p.startswith(".") for p in d)
        r = dict(bucket="", reason="", top=top, path=str(sdir), reviewer=d[0],
                 session=base_name(d[-1]), n_files=len(flist),
                 bytes=sum(s for _, s, _ in flist), newest_mtime=newest,
                 age_days=round(age, 1), local_dir="", match="", local_reviewer="",
                 assigned="", n_server_only=0, server_only_bytes=0, mirror="")

        def done(bucket, reason):
            r["bucket"], r["reason"] = bucket, reason
            rows.append(r)

        if TRAINING_MARKER in names:
            done("KEEP", "training sandbox (TRAINING_SESSION.txt); not this tool's business")
            continue

        # -- resolve the local session
        matches = idx.get(r["session"], [])
        if not matches and "review_neuron.mat" in names:
            if rn_by_size is None:
                rn_by_size = defaultdict(list)
                for lst in idx.values():
                    for L in lst:
                        s = fsize(L / "review_neuron.mat")
                        if s:
                            rn_by_size[s].append(L)
            srn = sdir / "review_neuron.mat"
            same = [L for L in rn_by_size.get(fsize(srn), [])
                    if hasher.md5(L / "review_neuron.mat") == hasher.md5(srn)]
            if len(same) == 1:
                matches = same
                r["match"] = "identical review_neuron.mat (renamed)"
        if not matches:
            done("KEEP", "no local session by this name and no identical review_neuron.mat "
                         "locally (renamed? never on this machine?)")
            continue
        if len(matches) > 1:
            r["local_dir"] = " || ".join(str(m.relative_to(data_parent)) for m in matches)
            done("KEEP", f"ambiguous: {len(matches)} local sessions with this name")
            continue
        L = matches[0]
        r["match"] = r["match"] or "name"
        r["local_dir"] = str(L.relative_to(data_parent))
        retired = ".excluded" in L.relative_to(data_parent).parts
        is_lab = labelled(L)
        r["local_reviewer"] = read_kv(L / PROVENANCE_NAME).get("reviewer", "")
        a = read_kv(L / ASSIGNMENT_MARKER)
        r["assigned"] = (f"{a.get('to', '?')} {a.get('assigned', '?')}" if a else "")
        mok, mbad = mirror_check(L, data_parent, mirror, mcache)
        r["mirror"] = "ok" if mok else ("no mirror set" if mbad < 0 else f"{mbad} files differ")
        tag = " (retired session)" if retired else ""

        candidate = None
        if top == "inbox":
            parked = [p for _, p, _ in parked_versions(L)]
            has_tif = any(f.suffix.lower() in (".tif", ".tiff") for f in L.iterdir() if f.is_file())
            movie_names = {f"{r['session']}.mat", f"{L.name}.mat", f"{d[-1]}.mat"}
            for rel, s, m in flist:
                n = rel[-1]
                if is_junk(n) or n in CENTRAL_ONLY:
                    continue
                if len(rel) == 1 and n in movie_names and (has_tif or fsize(L / f"{L.name}.mat") == s):
                    continue
                spots = [L / Path(*rel), L / ".pre_ingest" / Path(*rel)] + [p / Path(*rel) for p in parked]
                if any(fsize(x) == s for x in spots):
                    continue
                r["n_server_only"] += 1
                r["server_only_bytes"] += s
                server_only.append((top, "/".join(d), "/".join(rel), s, m))
            only = (f"{r['n_server_only']} files ({r['server_only_bytes'] / 1e6:.1f} MB) exist only "
                    f"on the server (server_only.csv)")
            sl = sdir / "labels.mat"
            partial = False
            if "labels.mat" in names:
                if not fsize(sl):
                    integrated, partial = False, True
                else:
                    h = hasher.md5(sl)
                    integrated = ((is_lab and hasher.md5(L / "labels.mat") == h)
                                  or any(hasher.md5(p / "labels.mat") == h for p in parked))
            else:
                integrated = is_lab and r["n_server_only"] == 0
            if integrated and r["n_server_only"] == 0:
                candidate = ("return ingested (labels.mat identical to the local live or a parked "
                             "copy); every file on D:"
                             if "labels.mat" in names else
                             "return without labels.mat; session labelled locally; every file on D:") + tag
            elif integrated:
                done("DECIDE", "return ingested, but " + only + tag)
                continue
            elif set_aside:
                done("DECIDE", "set aside by the operator (dot folder), never ingested; " + only + tag)
                continue
            elif retired:
                done("DECIDE", "session retired locally (.excluded); this return was never ingested; " + only)
                continue
            elif is_lab:
                done("DECIDE", f"not ingested: labels.mat differs from the local live labels (local reviewer "
                               f"{r['local_reviewer'] or '?'}) and from every parked copy; ingest it as a "
                               f"re-review or drop it; " + only)
                continue
            else:
                done("KEEP", "return not ingested yet" +
                     (" -- PARTIAL: labels.mat is 0 bytes" if partial else ""))
                continue
        else:
            rr = rereview_state(L)
            if REREVIEW_MARKER in names:
                if rr and rr.get("state") == "out":
                    done("KEEP", "re-review bundle; request still open (" + rr.get("summary", "") + ")")
                    continue
                if not parked_versions(L):
                    done("KEEP", "re-review bundle, but no request or parked return locally")
                    continue
                candidate = "re-review returned (parked locally); bundle obsolete" + tag
            elif is_lab:
                sup = ""
                if "review_neuron.mat" in names and \
                        fsize(sdir / "review_neuron.mat") != fsize(L / "review_neuron.mat"):
                    sup = "; bundle superseded (session re-run after this push)"
                candidate = (f"session labelled locally (reviewer {r['local_reviewer'] or '?'}); "
                             f"bundle obsolete" + sup + tag)
            elif retired:
                done("DECIDE", "session retired locally (.excluded) and never reviewed")
                continue
            elif "review_neuron.mat" not in names:
                done("KEEP", "bundle without review_neuron.mat; look at it by hand")
                continue
            elif hasher.md5(sdir / "review_neuron.mat") == hasher.md5(L / "review_neuron.mat"):
                done("KEEP", f"out for review ({r['assigned'] or 'no local marker'}; "
                             f"{r['age_days']:.0f} days old)")
                continue
            else:
                done("DECIDE", "stale bundle: the local session was re-run since this push and is still "
                               "unlabelled; a reviewer may be reviewing an outdated set")
                continue

        # -- gates for a DELETE candidate
        if not mok:
            done("KEEP", "HOLD (would be DELETE): local session not fully on the backup mirror "
                         f"({r['mirror']}); re-run after the next backup -- " + candidate)
        elif age < min_age_days:
            done("KEEP", f"HOLD (would be DELETE): a server file changed {age:.1f} days ago "
                         f"(< {min_age_days:g}); re-run later -- " + candidate)
        else:
            done("DELETE", candidate)
    return rows, server_only, loose


# ---------------------------------------------------------------- outputs
FIELDS = ["bucket", "reason", "top", "path", "reviewer", "session", "n_files", "bytes",
          "newest_mtime", "age_days", "local_dir", "match", "local_reviewer", "assigned",
          "n_server_only", "server_only_bytes", "mirror"]


def write_csv(path: Path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def report_text(rows, loose, exchange, data_parent, mirror, min_age, run_dir):
    tot = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        t = tot[r["bucket"]]
        t[0] += 1
        t[1] += r["n_files"]
        t[2] += r["bytes"]
    lines = [f"Exchange cleanup plan  {datetime.now().strftime(STAMP_FMT)}",
             f"exchange    {exchange}",
             f"data parent {data_parent}",
             f"mirror      {mirror or '(not set: nothing can be listed for deletion)'}",
             f"min age     {min_age:g} days",
             f"run folder  {run_dir}", ""]
    for b in ("DELETE", "DECIDE", "KEEP"):
        n, nf, by = tot[b]
        lines.append(f"{b:7} {n:4} folders  {nf:6} files  {by / 1e9:8.1f} GB")
    lines.append(f"loose   {len(loose):4} files outside any session folder "
                 f"({sum(s for _, _, s, _ in loose) / 1e6:.1f} MB)")
    for b in ("DECIDE", "KEEP"):
        lines += ["", f"--- {b} ---"]
        for r in sorted((x for x in rows if x["bucket"] == b), key=lambda x: x["path"]):
            lines.append(f"{r['top']}\\{Path(r['path']).relative_to(exchange / r['top'])}  "
                         f"[{r['bytes'] / 1e9:.2f} GB]")
            lines.append(f"    {r['reason']}")
    lines += ["", "--- loose files ---"]
    lines += [f"{top}\\{os.path.join(*rel)}  {size} bytes" for top, rel, size, _ in loose]
    lines += ["", "NEXT: read the DECIDE and KEEP lists above; when ready to delete, run (read-only)",
              f"    python agent/plan_exchange_cleanup.py verify \"{run_dir}\"",
              "and paste the operator command it prints. DECIDE items are never deleted by that "
              "command; handle them by hand."]
    return "\n".join(lines) + "\n"


def cmd_plan(a):
    exchange, data_parent = Path(a.exchange), Path(a.data_parent)
    if not a.exchange or not (exchange / "inbox").is_dir() and not (exchange / "outbox").is_dir():
        sys.exit(f"Exchange root not reachable or has no inbox/outbox: '{a.exchange}'. "
                 f"Map the share / set CNMFE_EXCHANGE_ROOT and re-run. Nothing written.")
    if not data_parent.is_dir():
        sys.exit(f"DATA_PARENT not found: {data_parent}. Nothing written.")
    if a.mirror and not Path(a.mirror).is_dir():
        sys.exit(f"Backup mirror not found: {a.mirror} (drive unplugged?). Nothing written.")
    run_dir = data_parent / RUN_DIRNAME / datetime.now().strftime("%Y-%m-%d_%H%M%S")
    t0 = time.time()
    print(f"Inventory of {exchange} (read-only) ...", flush=True)
    files = inventory(exchange)
    print(f"  {len(files)} files, {sum(f[2] for f in files) / 1e9:.1f} GB "
          f"({time.time() - t0:.0f} s)", flush=True)
    print("Classifying against the local tree and the mirror (read-only) ...", flush=True)
    rows, server_only, loose = classify(exchange, data_parent, a.mirror, a.min_age_days, files)
    run_dir.mkdir(parents=True, exist_ok=False)
    write_csv(run_dir / "inventory.csv", ["top", "rel", "size", "mtime"],
              [(t, "\\".join(rel), s, m) for t, rel, s, m in files])
    write_csv(run_dir / "sessions.csv", FIELDS, [[r[k] for k in FIELDS] for r in rows])
    write_csv(run_dir / "server_only.csv", ["top", "server_dir", "file", "size", "mtime"], server_only)
    write_csv(run_dir / "delete_candidates.csv", FIELDS,
              [[r[k] for k in FIELDS] for r in rows if r["bucket"] == "DELETE"])
    txt = report_text(rows, loose, exchange, data_parent, a.mirror, a.min_age_days, run_dir)
    (run_dir / "report.txt").write_text(txt, encoding="utf-8")
    print(txt)
    print(f"({time.time() - t0:.0f} s; nothing was written outside {run_dir})")


# ---------------------------------------------------------------- verify
def tree_stats(p: Path):
    n, b, newest = 0, 0, ""
    for root, _, names in os.walk(p):
        for nm in names:
            st = os.stat(os.path.join(root, nm))
            n += 1
            b += st.st_size
            newest = max(newest, datetime.fromtimestamp(st.st_mtime).strftime(STAMP_FMT))
    return n, b, newest


def operator_command(run_dir: Path) -> str:
    """The PowerShell block a human pastes.  Every line is a complete statement,
    so a console that runs a paste line by line still runs it correctly.  It
    shows each folder before deleting it, skips (and logs) folders already
    gone, and ends with a one-line total; delete_log.txt gets one line per folder."""
    return (
        "$run = '" + str(run_dir) + "'\n"
        "$list = @(Get-Content -LiteralPath \"$run\\delete_verified.txt\" | Where-Object { $_.Trim() }); "
        "$log = \"$run\\delete_log.txt\"; $n = $list.Count; $i = 0; $del = 0; $gone = 0; $bad = 0; "
        "Write-Host \"Deleting $n folders listed in $run\\delete_verified.txt\"\n"
        "foreach ($p in $list) { $i++; Write-Host (\"[{0}/{1}] {2}\" -f $i, $n, $p); "
        "if (-not (Test-Path -LiteralPath $p)) { $gone++; "
        "Add-Content -LiteralPath $log -Value \"already gone $p\"; "
        "Write-Host '    already gone, skipped' -ForegroundColor Yellow; continue }; "
        "try { Remove-Item -LiteralPath $p -Recurse -Force -ErrorAction Stop; $del++; "
        "Add-Content -LiteralPath $log -Value \"deleted $p\" } "
        "catch { $bad++; Add-Content -LiteralPath $log -Value \"FAILED $p : $($_.Exception.Message)\"; "
        "Write-Host \"    FAILED: $($_.Exception.Message)\" -ForegroundColor Red } }\n"
        "Write-Host (\"Done: {0} deleted, {1} already gone, {2} failed. Log: {3}\" -f "
        "$del, $gone, $bad, $log) -ForegroundColor Green")


def cmd_verify(a):
    run_dir = Path(a.run_dir)
    exchange, data_parent = Path(a.exchange), Path(a.data_parent)
    cand = run_dir / "delete_candidates.csv"
    if not cand.is_file():
        sys.exit(f"No delete_candidates.csv in {run_dir}.")
    rows = list(csv.DictReader(open(cand, encoding="utf-8")))
    hasher, mcache = Hasher(), {}
    ok, held = [], []
    for r in rows:
        p = Path(r["path"])
        why = []
        try:
            rel = p.relative_to(exchange)
        except ValueError:
            rel = None
        if rel is None or len(rel.parts) < 3 or rel.parts[0] not in TOPS:
            why.append("path is not a folder below inbox\\<reviewer>\\ or outbox\\<reviewer>\\")
        elif not p.is_dir():
            why.append("server folder no longer exists")
        else:
            n, b, newest = tree_stats(p)
            if n != int(r["n_files"]) or b != int(r["bytes"]) or newest > r["newest_mtime"]:
                why.append(f"server folder CHANGED since the plan (files {r['n_files']}->{n}, "
                           f"bytes {r['bytes']}->{b}, newest {r['newest_mtime']}->{newest})")
        L = data_parent / r["local_dir"] if r["local_dir"] else None
        if L is None or not L.is_dir():
            why.append(f"local session missing: {r['local_dir'] or '(none)'}")
        else:
            rr = rereview_state(L)
            if r["top"] == "outbox" and rr and rr.get("state") == "out" and "re-review" in r["reason"]:
                why.append("a re-review request is open again")
            if not labelled(L) and "re-review" not in r["reason"]:
                why.append("local labels.mat missing or empty")
            mok, mbad = mirror_check(L, data_parent, a.mirror, mcache)
            if not mok:
                why.append(f"local session not fully on the mirror ({mbad} files differ)")
            sl = p / "labels.mat"
            if r["top"] == "inbox" and not why and sl.is_file():
                h = hasher.md5(sl)
                if not (hasher.md5(L / "labels.mat") == h
                        or any(hasher.md5(q / "labels.mat") == h for _, q, _ in parked_versions(L))):
                    why.append("server labels.mat no longer equals the local live or parked labels")
        (held if why else ok).append((r["path"], why))
        print(("OK    " if not why else "HOLD  ") + r["path"]
              + ("" if not why else "\n      " + "; ".join(why)), flush=True)
    out = run_dir / "delete_verified.txt"
    out.write_text("".join(p + "\n" for p, _ in ok), encoding="utf-8")
    gb = sum(int(r["bytes"]) for r in rows if r["path"] in {p for p, _ in ok}) / 1e9
    print(f"\n{len(ok)} of {len(rows)} folders verified ({gb:.1f} GB) -> {out}")
    print(f"{len(held)} on HOLD (left out of the list)")
    print("\nOPERATOR-RUN (PowerShell, by a human; this script does not run it). Paste all four lines. "
          "Deletes exactly the folders in delete_verified.txt, shows each one as it goes, skips any "
          "already gone, ends with a total, and logs each folder to delete_log.txt in the run folder:\n")
    print(operator_command(run_dir))
    return 0 if not held else 1


def main():
    ap = argparse.ArgumentParser(description="Read-only clean-up plan for the review exchange.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "verify"):
        s = sub.add_parser(name)
        s.add_argument("--exchange", default=EXCHANGE_ROOT)
        s.add_argument("--data-parent", default=str(DATA_PARENT))
        s.add_argument("--mirror", default=BACKUP_MIRROR)
        if name == "plan":
            s.add_argument("--min-age-days", type=float, default=7.0)
        else:
            s.add_argument("run_dir")
    a = ap.parse_args()
    if a.cmd == "plan":
        cmd_plan(a)
        return 0
    return cmd_verify(a)


if __name__ == "__main__":
    sys.exit(main())
