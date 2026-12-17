"""Scratch driver: run the edited CNMFe_final_save.m as the review window's engine
on a session COPY, answered by a ScriptedReviewer.  No window.
Usage: run_window_path.py <agent_dir> <session_dir> <engine_root> <spec.json> [pool]"""
import json
import sys
import time
from pathlib import Path

agent, session_dir, root, spec_path = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
pool = int(sys.argv[5]) if len(sys.argv) > 5 else 4
sys.path.insert(0, agent)
from review_ui import engine, protocol  # noqa: E402
from review_ui.scripted import ScriptedReviewer  # noqa: E402

spec = json.loads(Path(spec_path).read_text())
t0 = time.time()
run = engine.launch(session_dir, engine_root=root, pool=pool, grace=120)
print("launched: launcher pid", run["proc"].pid, "log", run["log"].name)
rev = ScriptedReviewer(session_dir, spec)
ok = rev.run(alive=lambda: run["proc"].poll() is None, timeout=1800)
try:
    rc = run["proc"].wait(timeout=600)
except Exception:
    rc = None
eng = protocol.read_engine(run["folder"])
print(f"done request seen: {ok}; launcher exit code: {rc}; {time.time() - t0:.0f} s; "
      f"engine pid was {eng and eng.get('pid')}; still a MATLAB process: "
      f"{engine.pid_is_matlab(eng.get('pid')) if eng else None}")
print("questions answered:", rev.n_ask, "of", len(rev.answers), "| passes:", rev.n_pass, "of", len(rev.passes))
print("---- engine log tail ----")
print("\n".join(run["log"].read_text(errors="replace").splitlines()[-25:]))
sys.exit(0 if (ok and rc == 0) else 1)
