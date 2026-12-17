"""Do the checks of "marking in the final look" (2026-12-16) bite?  As
mutants_requests.py: for each property a scratch COPY of the window package
with that one property taken out, and the window test run against the copy.

Usage: mutants_marking.py <repo agent dir> <scratch out dir> [mutant name ...]
Writes nothing outside <scratch out dir>.
"""
import shutil
import subprocess
import sys
from pathlib import Path

AGENT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
only = sys.argv[3:]
RA = "review_ui/review_app.py"
WIN = "test_review_ui_window.py"

MUTANTS = [
    ("1_look_not_markable", RA,
     "        return self.mode in (\"pass\", \"look\") and self.card is None and self.draw is None",
     "        return self.mode == \"pass\" and self.card is None and self.draw is None"),
    ("2_pass_not_answered_by_itself", RA,
     "        carried = {} if (restored or n_edit) else self._carried_marks(req, sess)",
     "        carried = {}"),
    ("3_save_now_stays_on_with_marks_pending", RA,
     "            off = tuple(b for b in req[\"buttons\"] if b != APPLY_BUTTON)",
     "            off = ()"),
    ("4_motion_carried_as_a_plain_delete", RA,
     "                model.marks[k] = CODES[carried[ident]]",
     "                model.marks[k] = CODES[\"delete\"]"),
    ("5_marks_carried_into_another_set", RA,
     "        if look_ids != sorted(int(i) for i in sess.ids):",
     "        if False:"),
    ("6_marks_carried_into_any_pass", RA,
     "        if req.get(\"view\") != \"footprint\":\n            return {}\n        prev = int(req[\"seq\"]) - 1",
     "        prev = int(req[\"seq\"]) - 1"),
    ("7_marks_of_another_engine", RA,
     "                or preq.get(\"token\") != req.get(\"token\")\n",
     ""),
    ("8_marks_not_journalled", RA,
     "        self.journal = protocol.Journal(self.d, seq)    # the marks made in this look",
     "        self.journal = protocol.Journal(self.d, 0)    # the marks made in this look"),
]

for name, rel, old, new in MUTANTS:
    if only and name not in only:
        continue
    root = OUT / name
    if root.exists():
        raise SystemExit(f"{root} exists; give a new out dir")
    dest = root / "agent"
    dest.mkdir(parents=True)
    shutil.copytree(AGENT / "review_ui", dest / "review_ui",
                    ignore=shutil.ignore_patterns("__pycache__"))
    for f in ("review_gui.py", "local_config.py", "features.py", "movie_mat.py", WIN):
        shutil.copy2(AGENT / f, dest / f)
    p = dest / rel
    text = p.read_text(encoding="utf-8")
    assert text.count(old) == 1, (name, text.count(old))
    p.write_text(text.replace(old, new), encoding="utf-8")
    try:
        r = subprocess.run([sys.executable, str(dest / WIN)], capture_output=True, text=True,
                           timeout=600)
        out, code = r.stdout + r.stderr, r.returncode
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or b"").decode("utf-8", "replace") if isinstance(exc.stdout, bytes) \
            else (exc.stdout or "")
        code = "TIMEOUT after 600 s"
    (root / "test_output.txt").write_text(out, encoding="utf-8", errors="replace")
    lines = out.splitlines()
    fails = [ln.strip() for ln in lines if ln.startswith("  FAIL")]
    result = next((ln for ln in lines if ln.startswith("RESULT")), "no RESULT line")
    tb = [ln for ln in lines if ln.startswith(("Traceback", "AssertionError")) or "Error:" in ln]
    print(f"\n== mutant {name}: {WIN} -> exit {code}; {result}; "
          f"{sum(ln.startswith('  ok') for ln in lines)} ok, {len(fails)} FAIL", flush=True)
    for ln in fails[:4]:
        print("   " + ln[:200])
    if not fails and tb:
        print("   (no FAIL line; the run broke: " + " | ".join(t.strip()[:160] for t in tb[-2:]) + ")")
