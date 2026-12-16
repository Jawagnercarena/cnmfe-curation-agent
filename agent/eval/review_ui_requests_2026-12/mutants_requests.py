"""Do the checks of the five changes of 2026-12-16 bite?  For each change, a
scratch COPY of the window package with that one property taken out again, and
the test file run against the copy.  A mutant that still passes means the
checks do not pin that property.  (Method of
agent/eval/review_ui_fixes_2026-12/mutants.py.)

Usage: mutants_requests.py <repo agent dir> <scratch out dir> [mutant name ...]
Writes nothing outside <scratch out dir>.
"""
import shutil
import subprocess
import sys
from pathlib import Path

AGENT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
only = sys.argv[3:]

RA, PA, MP, PR = ("review_ui/review_app.py", "review_ui/panels.py", "review_ui/merge_panels.py",
                  "review_ui/protocol.py")
WIN, PROT, PAN = "test_review_ui_window.py", "test_review_ui_protocol.py", "test_review_ui_panels.py"

MUTANTS = [
    ("1_no_std_step", PAN, PA,
     "    if getattr(ms, \"std_img\", None) is not None:\n        order.append(\"std\")\n    return order",
     "    return order"),
    ("1_std_is_the_mean_image", PAN, PA,
     "        img = ms.std_img\n        lo, hi = D.raw_limits(*(float(v) for v in np.percentile(img, (1.0, 99.9))), preset)",
     "        img = ms.mean_img\n        lo, hi = D.raw_limits(*(float(v) for v in np.percentile(img, (1.0, 99.9))), preset)"),
    ("2_field_line_averaged_not_max", PAN, PA,
     "        top = np.array([z[a:max(e, a + 1)].max() for a, e in zip(e2[:-1], e2[1:])])",
     "        top = np.array([z[a:max(e, a + 1)].mean() for a, e in zip(e2[:-1], e2[1:])])"),
    ("2_field_line_on_the_trace_itself", PAN, PA,
     "        head = TRACE_HEAD_FIELD if self.ax_trace_f.get_visible() else TRACE_HEAD",
     "        head = TRACE_HEAD"),
    ("3_no_light_under_the_mouse", WIN, RA,
     "        if p.set_hover(cells):\n            self._blit()",
     "        if False and p.set_hover(cells):\n            self._blit()"),
    ("3_no_dark_edge", WIN, MP,
     "        self.lc_pick = LineCollection([], linewidths=2.4, path_effects=DARK_EDGE)",
     "        self.lc_pick = LineCollection([], linewidths=2.4)"),
    ("4_stacked_without_clearance", WIN, MP,
     "            step = max(STACK_MIN_STEP, max(float(y.max()) for y in ys) + STACK_CLEAR)",
     "            step = STACK_MIN_STEP"),
    ("4_overlaid_opaque", WIN, MP,
     "                ln.set_alpha(1.0 if stacked else ALPHA_OVERLAID)",
     "                ln.set_alpha(1.0)"),
    ("5_no_taken_over_rule_window", WIN, RA,
     "        taken = bool(best_cos[k] >= like_min and np.isfinite(own[k])\n"
     "                     and best_cos[k] - own[k] >= margin)",
     "        taken = False"),
    ("5_no_taken_over_rule_protocol", PROT, RA,
     "        taken = bool(best_cos[k] >= like_min and np.isfinite(own[k])\n"
     "                     and best_cos[k] - own[k] >= margin)",
     "        taken = False"),
    ("5_taken_over_never_forgotten", WIN, PR,
     "        if \"del_ids\" in rep and state_path(d, seq).is_file():\n            last = seq",
     "        if \"del_ids\" in rep and state_path(d, seq).is_file() and last is None:\n            last = seq"),
    ("5_margin_ignored", PROT, RA,
     "                     and best_cos[k] - own[k] >= margin)",
     "                     and best_cos[k] - own[k] >= -1.0)"),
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
    for f in ("review_gui.py", "local_config.py", "features.py", "movie_mat.py", WIN, PROT, PAN):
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
    for ln in fails[:6]:
        print("   " + ln[:200])
    if not fails and tb:
        print("   (no FAIL line; the run broke: " + " | ".join(t.strip()[:160] for t in tb[-2:]) + ")")
