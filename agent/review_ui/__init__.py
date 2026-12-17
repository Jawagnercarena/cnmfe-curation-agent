"""
review_ui -- the Python review window for ACORN.

MATLAB stays the engine (CNMFe_final_save.m keeps the step sequence, the CNMF-E
updates, the checkpoints, the label derivation and the final save); this package
is the screen and the keyboard.  Phase 1 is a read-only viewer: it reads a
session folder and writes nothing.

The modules import their siblings in agent/ (features, movie_mat, local_config)
by plain name, the way every script in agent/ does, so agent/ is put on sys.path
here once.
"""
import sys
from pathlib import Path

_AGENT = Path(__file__).resolve().parent.parent
if str(_AGENT) not in sys.path:
    sys.path.insert(0, str(_AGENT))
