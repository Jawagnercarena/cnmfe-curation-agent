"""Do the new checks bite?  For each fix, a scratch COPY of the window package
with that one fix taken out again, and the test file run against the copy.
A mutant that still passes means the checks do not pin that fix.

Usage: mutants.py <repo agent dir> <scratch out dir>
Writes nothing outside <scratch out dir>.
"""
import shutil
import subprocess
import sys
from pathlib import Path

AGENT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
only = sys.argv[3:]

RA = "review_ui/review_app.py"
FE = "review_ui/fake_engine.py"
WIN, PROT = "test_review_ui_window.py", "test_review_ui_protocol.py"

MUTANTS = [
    ("1a_split_judged_without_trim", WIN, RA,
     "        elif not (self.m.current_fp(k, (kind, mask)) > 0).any():",
     "        elif False:"),
    ("1b_end_of_pass_does_not_look", WIN, RA,
     "        return [k for k in sorted({e[\"k\"] for e in m.edits})\n"
     "                if not gone[k] and not (m.current_fp(k) > 0).any()]",
     "        return []"),
    ("2_fake_engine_keeps_empty_column", PROT, FE,
     "        if empty.any():",
     "        if False:"),
    ("3_no_mouse_only_cards", WIN, RA,
     'MOUSE_ONLY_ASKS = ("final_check", "existing_review")',
     "MOUSE_ONLY_ASKS = ()"),
    ("3_digits_not_cleared", WIN, RA,
     "        if self.digits:                # a jump number being typed is not carried into a card",
     "        if False:"),
    ("4_seen_before_the_handler", WIN, RA,
     "        try:\n            self._begin_request(req)\n        except Exception as exc:\n"
     "            if self.auto is not None:\n                raise\n"
     "            self._request_failed(req, exc)\n            return\n"
     "        self.failed = None\n        self.seen_seq = req[\"seq\"]",
     "        self.seen_seq = req[\"seq\"]\n        self._begin_request(req)"),
    ("4_zero_neuron_pass_not_answered", WIN, RA,
     "    def _no_neurons(req) -> bool:\n"
     "        \"\"\"A pass or a merge step over a set with no neuron left (every one\n"
     "        was deleted before).  There is nothing to show and no model can be\n"
     "        built for it; the MATLAB viewer returns at once in this case.\"\"\"\n"
     "        try:",
     "    def _no_neurons(req) -> bool:\n        return False\n        try:"),
]

for name, test, rel, old, new in MUTANTS:
    if only and name not in only:
        continue
    root = OUT / name
    if root.exists():
        raise SystemExit(f"{root} exists; give a new out dir")
    dest = root / "agent"
    dest.mkdir(parents=True)
    shutil.copytree(AGENT / "review_ui", dest / "review_ui",
                    ignore=shutil.ignore_patterns("__pycache__"))
    for f in ("review_gui.py", "local_config.py", "features.py", "movie_mat.py", WIN, PROT):
        shutil.copy2(AGENT / f, dest / f)
    p = dest / rel
    text = p.read_text(encoding="utf-8")
    assert text.count(old) == 1, (name, text.count(old))
    p.write_text(text.replace(old, new), encoding="utf-8")
    try:
        r = subprocess.run([sys.executable, str(dest / test)], capture_output=True, text=True,
                           timeout=420)
        out, code = r.stdout + r.stderr, r.returncode
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or b"").decode("utf-8", "replace") if isinstance(exc.stdout, bytes) \
            else (exc.stdout or "")
        code = "TIMEOUT after 420 s"
    (root / "test_output.txt").write_text(out, encoding="utf-8", errors="replace")
    lines = out.splitlines()
    fails = [ln.strip() for ln in lines if ln.startswith("  FAIL")]
    result = next((ln for ln in lines if ln.startswith("RESULT")), "no RESULT line")
    tb = [ln for ln in lines if ln.startswith(("Traceback", "AssertionError")) or "Error:" in ln]
    print(f"\n== mutant {name}: {test} -> exit {code}; {result}; "
          f"{sum(ln.startswith('  ok') for ln in lines)} ok, {len(fails)} FAIL")
    for ln in fails[:12]:
        print("   " + ln[:230])
    if not fails and tb:
        print("   (no FAIL line; the run broke: " + " | ".join(t.strip()[:160] for t in tb[-2:]) + ")")
