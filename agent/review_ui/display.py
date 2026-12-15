"""
display.py -- fixed display rules and the palette.

The MATLAB video viewer set no colormap and no colour limits, so every frame
was stretched to its own min and max.  Here nothing rescales per frame:
  raw view   limits fixed per candidate from sampled frames
  dF view    (frame - per-pixel baseline) / per-pixel noise,
             fixed at DF_LIMITS for every candidate and every session
Greyscale by default; CMAP_NAMES are the other maps a key cycles through.
There are no sliders; BRIGHT_PRESETS (fixed steps, darker and brighter) are the
only adjustment, on the raw view.
"""
from __future__ import annotations

# decisions (in-memory codes used by model.py and panels.py)
UNDECIDED, KEEP, DELETE, MOTION = 0, 1, 2, 3
DECISION_NAMES = {UNDECIDED: "undecided", KEEP: "keep", DELETE: "delete",
                  MOTION: "motion delete"}

# colour-blind-safe (Okabe-Ito) on a dark ground
COL_CURRENT = "#F0E442"
COL_KEEP = "#009E73"
COL_DELETE = "#D55E00"
COL_MOTION = "#CC79A7"
COL_UNDECIDED = "#9a9a9a"
DECISION_COLOURS = {UNDECIDED: COL_UNDECIDED, KEEP: COL_KEEP,
                    DELETE: COL_DELETE, MOTION: COL_MOTION}

FIG_BG = "#1c1c1c"
AX_BG = "#0e0e0e"
FG = "#d8d8d8"
FG_DIM = "#8a8a8a"
GRID = "#333333"
COL_RAW = "#8c8c8c"       # C_raw
COL_C = "#56B4E9"         # denoised C
COL_S = "#E69F00"         # deconvolved S
COL_EVENT = "#F0E442"
COL_SPAN = "#ffffff"
COL_EXTRA = "#56B4E9"     # parts split off a cell in a pass
COL_LASSO = "#ffffff"     # an outline being drawn by hand; the merged-trace preview
# Cells picked in the merge step, by pick order: outline, footprint tint and
# trace overlay of a cell share one colour.  The three hues are the dark-surface
# steps of orange, aqua and violet in the dataviz reference palette; as a set
# they pass its checks with every pair side by side (validate_palette.py,
# surface AX_BG: worst pair 12.8 under colour-vision deficiency, 23.7 with
# normal vision; no fourth hue of that palette can be added without failing).
# So picks 4 to 6 reuse the three hues dashed, 7 to 9 dotted, and every picked
# cell carries its number as well (the side list, and on the picked-cells panel).
PICK_COLOURS = ("#e76624", "#00a888", "#9887ef")
PICK_LINES = ("-", "--", ":")
COL_GROUPED = "#f2f2f2"   # outline of a cell in a merge group already made
COL_DOT = "#ffffff"       # where a click landed (merge step)
FOV_ZOOM = 1.5            # one wheel step on the field of view
FOV_MIN_PX = 48           # the field of view never shows less than this width

CMAP = "gray"                     # field-of-view map and strip: always grey
# Colour maps for the cell panels (clip, context, footprint, Cn at the cell).
# All run dark -> light in one direction, so brighter always means more; no
# rainbow map.  The limits stay fixed whatever the map.
CMAP_NAMES = ("gray", "fire", "viridis")
# outline of the current candidate on each map (yellow disappears on the
# yellow end of fire and viridis)
CMAP_OUTLINE = {"gray": COL_CURRENT, "fire": "#56E0FF", "viridis": "#ffffff"}
# y axis of the trace panels; a key cycles through them, the first is the default
#   sd      (trace - baseline) / noise SD, the event detector's own scale: an
#           event's height on the axis is the "sd" printed in the gallery
#   dff     display dF/F in percent (stats.compute_f0)
#   matlab  trace x max(A): what viewNeurons / viewNeuronsVideo plot
TRACE_UNITS = ("sd", "dff", "matlab")
UNIT_NAMES = {"sd": "noise SD", "dff": "dF/F", "matlab": "MATLAB viewer units"}
CLIP_ZOOMS = (1.0, 1.5, 2.0, 3.0, 4.0)   # clip panel magnification steps
DF_LIMITS = (-2.0, 8.0)           # noise units, fixed
RAW_PCT = (0.5, 99.9)             # percentiles of sampled frames
# Brightness steps of the raw view: the fraction of the candidate's raw range
# that is shown as white, darkest first.  A pixel at position p of the range
# (0 = black, 1 = white) is drawn at p / fraction; black never moves.  The
# steps are a factor of about 0.8 apart and do not wrap round.
# Set from a measurement on six sessions (2026-12-11: 4 vCA1, 1 DG AL, 1 BLA,
# 764 cells).  The brightest pixel of a cell's largest transient sits at
# 0.53 to 1.00 of the range (session medians), so no one step fits them all:
#   1.25  brightest pixel clipped to white in 1 to 15% of a session's cells
#         (4 to 54% on the full range)
#   0.5   brightest pixel of the typical cell at or just above white in the two
#         sessions whose cells sit lowest in the range
# The old steps were 1.0 / 0.65 / 0.4, picked without a measurement; at 0.4
# the mean of the largest transient was clipped in 34 to 81% of the cells.
BRIGHT_PRESETS = (1.25, 1.0, 0.8, 0.65, 0.5)
BRIGHT_DEFAULT = 1                # the step a window opens on: the full range

# clip around a transient, in FRAMES (the stored frame rate is not trusted)
CLIP_PRE = 10
CLIP_POST = 16
ZOOM_HALF = 90                    # zoomed trace: frames either side of the peak
SNIP_PRE = 6                      # event gallery snippet
SNIP_POST = 30
GALLERY_N = 6
PLAY_FPS = 12


def colormap(name: str):
    """matplotlib colormap for one of CMAP_NAMES."""
    import matplotlib
    return matplotlib.colormaps[{"gray": "gray", "fire": "inferno",
                                 "viridis": "viridis"}[name]]


def pick_style(i: int):
    """(colour, line style) of the i-th picked cell (0-based)."""
    return (PICK_COLOURS[i % len(PICK_COLOURS)],
            PICK_LINES[(i // len(PICK_COLOURS)) % len(PICK_LINES)])


def raw_limits(lo: float, hi: float, preset: int = BRIGHT_DEFAULT):
    """Fixed raw-view limits for one brightness step (index into BRIGHT_PRESETS)."""
    f = BRIGHT_PRESETS[min(max(int(preset), 0), len(BRIGHT_PRESETS) - 1)]
    hi2 = lo + f * (hi - lo)
    if hi2 <= lo:
        hi2 = lo + 1.0
    return float(lo), float(hi2)
