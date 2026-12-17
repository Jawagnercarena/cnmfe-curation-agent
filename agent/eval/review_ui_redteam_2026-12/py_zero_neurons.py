"""Red team 2026-12: the reviewer deletes EVERY neuron in the first pass (an
all-junk session).  The script then still asks its questions and opens the video
pass with zero neurons (the MATLAB viewer simply returns).  What does the window
do with a pass of zero neurons?  Python only: synthetic session, stand-in
engine, hidden window on autopilot, temp folder.

Run: <PYTHON_EXE> py_zero_neurons.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

AGENT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AGENT))
from review_ui import synth  # noqa: E402

spec = {"answers": [["Intermediate Update", "Skip"], ["Pre-Video Merge", "Skip"],
                    ["Video Review", "No, continue"], ["Manual Merge", "Skip"],
                    ["Final Check", "Save now"]],
        "passes": [{"del": [1, 2, 3, 4], "motion": []}, {"del": [], "motion": []}]}
with tempfile.TemporaryDirectory() as td:
    sd, _ = synth.make_session(td, d1=64, d2=96, T=600)
    sf, rf = Path(td) / "spec.json", Path(td) / "report.txt"
    sf.write_text(json.dumps(spec))
    p = subprocess.run([sys.executable, str(AGENT / "review_gui.py"), "review", str(sd), "--fake",
                        "--no-field-scan", "--autopilot", str(sf), "--report", str(rf)],
                       capture_output=True, text=True, timeout=300)
    print("exit code", p.returncode)
    print("---- report ----")
    print(rf.read_text() if rf.is_file() else "(no report)")
    print("---- stderr tail ----")
    print(p.stderr[-1500:])
