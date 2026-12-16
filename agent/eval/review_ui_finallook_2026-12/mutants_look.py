"""Do the checks of the final look bite?  For each property of the final look,
a scratch COPY of the window package with that one property taken out again,
and the test file run against the copy.  A mutant that still passes means the
checks do not pin that property.  (Same method as
agent/eval/review_ui_fixes_2026-12/mutants.py.)

Usage: mutants_look.py <repo agent dir> <scratch out dir> [mutant name ...]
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
    ("1_engine_sends_no_look_protocol", PROT, FE,
     "            self.final_look()\n            choice = self.ask(\"final_check\")",
     "            choice = self.ask(\"final_check\")"),
    ("1_engine_sends_no_look_window", WIN, FE,
     "            self.final_look()\n            choice = self.ask(\"final_check\")",
     "            choice = self.ask(\"final_check\")"),
    ("2_look_can_be_marked", WIN, RA,
     "        return self.mode == \"pass\" and self.card is None and self.draw is None",
     "        return self.mode in (\"pass\", \"look\") and self.card is None and self.draw is None"),
    ("3_keys_not_stopped_in_the_look", WIN, RA,
     "            if self.mode == \"look\":\n                self.say(LOOK_READ_ONLY, kind=\"lookro\")\n"
     "            else:\n                self.say(\"no pass is open: waiting for MATLAB\")\n"
     "            return True\n        return False",
     "            self.say(\"no pass is open: waiting for MATLAB\")\n"
     "            return True\n        return False"),
    ("4_set_loaded_again_on_e", WIN, RA,
     "        if self.look is None or self.look[\"seq\"] != seq:\n            try:",
     "        if True:\n            try:"),
    ("5_look_counts_as_a_pass", WIN, FE,
     "        self._export_state(self.seq + 1)\n        self.look_seq = self.seq + 1",
     "        self._export_state(self.seq + 1)\n        self.look_seq = self.seq + 1\n"
     "        self.sim = np.ones(len(self.ids))"),
    ("6_failed_look_blocks_the_question", WIN, RA,
     "            except Exception as exc:\n                if self.auto is not None:\n"
     "                    raise\n                import traceback\n"
     "                detail = \"\".join(traceback.format_exception(type(exc), exc, exc.__traceback__))\n"
     "                self.look = None",
     "            except Exception as exc:\n                if True:\n"
     "                    raise\n                import traceback\n"
     "                detail = \"\".join(traceback.format_exception(type(exc), exc, exc.__traceback__))\n"
     "                self.look = None"),
    ("7_opens_on_the_first_cell_always", WIN, RA,
     "        first = min(self.reshaped) if self.reshaped else 0",
     "        first = 0"),
    ("8_changed_cell_not_said_in_the_look", WIN, RA,
     "        if (self.mode == \"pass\" or self._look_on()) and k in self.reshaped:",
     "        if self.mode == \"pass\" and k in self.reshaped:"),
    ("9_e_does_not_bring_the_card_back", WIN, RA,
     "            elif self.mode == \"look\":\n                self._show_ask(self.req)",
     "            elif False:\n                self._show_ask(self.req)"),
    ("10_look_over_an_empty_set", WIN, FE,
     "        if len(self.ids) == 0:\n            return\n        self._export_state(self.seq + 1)",
     "        self._export_state(self.seq + 1)"),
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
    print(f"\n== mutant {name}: {test} -> exit {code}; {result}; "
          f"{sum(ln.startswith('  ok') for ln in lines)} ok, {len(fails)} FAIL", flush=True)
    for ln in fails[:12]:
        print("   " + ln[:230])
    if not fails and tb:
        print("   (no FAIL line; the run broke: " + " | ".join(t.strip()[:160] for t in tb[-2:]) + ")")
