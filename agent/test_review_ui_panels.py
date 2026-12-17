"""
Drawing tests for the review window (agent/review_ui/panels.py, model.py), with an
off-screen Agg figure on a synthetic session in a temp folder.  No window opens.

The point of the display rule is that nothing is rescaled per frame, so the
main assertions are about colour limits staying put.

Run:  <PYTHON_EXE> agent/test_review_ui_panels.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402

AGENT = Path(__file__).resolve().parent
sys.path.insert(0, str(AGENT))

from review_ui import display as D, synth  # noqa: E402
from review_ui.model import ReviewModel  # noqa: E402
from review_ui.movie import Movie, compute_movie_stats  # noqa: E402
from review_ui.panels import Panels  # noqa: E402
from review_ui.session_files import load_session  # noqa: E402

fails = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        fails.append(msg)


with tempfile.TemporaryDirectory() as td:
    cells = [{"r": 30, "c": 40, "onsets": list(range(60, 1100, 110)), "amp": 5.0},
             {"r": 32, "c": 45, "onsets": list(range(100, 1100, 190)), "amp": 4.0},
             {"r": 90, "c": 120, "onsets": [40, 45, 50, 330], "amp": 6.0},
             {"r": 70, "c": 30, "onsets": [], "amp": 0.0},
             {"r": 110, "c": 60, "onsets": [500, 800], "amp": 7.0}]
    sd, truth = synth.make_session(td, d1=128, d2=160, T=1200, cells=cells, auto_rejected=(3,))
    before = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in sd.iterdir()}
    sess = load_session(sd)
    mv = Movie(sd)
    ms = compute_movie_stats(mv, n_pairs=150)
    model = ReviewModel(sess)
    model.attach_movie_stats(ms)

    print("model")
    check(sess.K == 4 and sess.cand_no.tolist() == [1, 2, 3, 5], "4 of 5 candidates shown, numbered 1 2 3 5")
    check(len(model.events[0]["peaks"]) == 10, f"cell 1: 10 events injected, {len(model.events[0]['peaks'])} found")
    check(np.isfinite(model.dff_scale).all(), "every shown cell has a display dF/F baseline")
    check(model.tab["occupancy"][2] <= 0.2, "the early-burst cell has events in at most 2 of 10 blocks")
    t0 = model.stats_text(0)
    check("EVENTS" in t0 and "STABILITY" in t0 and "#2" in t0, "side text names the overlapping neighbour #2")
    check(all(ord(ch) < 128 for ch in t0), "side text is ASCII")
    side = 2 * model.half_crop + 1
    check(all((b[1] - b[0], b[3] - b[2]) == (side, side) for b in model.crop_box),
          "crop windows all have the same size (shifted at the border, not shrunk)")
    print("outlines on top of each other")
    mid = (31.0, 42.5)                      # midway between cells 1 and 2, which overlap
    check(model.cells_at(*mid) == [0, 1], f"a point midway between cells 1 and 2 is inside both outlines: {model.cells_at(*mid)}")
    check(model.cells_at(30.0, 36.5) == [0] and model.cells_at(32.0, 46.5) == [1],
          "a point on the far side of either cell is inside that outline only")
    check(model.cells_at(31.5, 43.5) == [1, 0], "hits come nearest centre first")
    check(model.cells_at(5.0, 5.0) == [] and model.cells_at(-3.0, 900.0) == [],
          "a point in the open field, or outside the frame, is inside no outline")
    st0 = model.stacked[0]
    check([e["j"] for e in st0] == [1] and [e["j"] for e in model.stacked[1]] == [0]
          and model.stacked[2] == [] and model.stacked[3] == [],
          "cells 1 and 2 are each other's only stacked outline; the two far cells have none")
    a, b = model.outline_px[0], model.outline_px[1]
    share = np.intersect1d(a, b).size / min(a.size, b.size)
    got = st0[0]["share"] if st0 else float("nan")
    check(abs(got - share) < 1e-12 and 0.10 <= share < 1.0,
          f"the shared area is {100 * share:.0f}% of the smaller outline ({a.size} and {b.size} px)")
    line = model.stacked_line(0)
    check(line.startswith(f"#1 outline lies on 1 other: #2 {100 * share:.0f}% r ")
          and "trace correlation" in line and "(" not in line.split("[")[0] and model.stacked_line(2) == "",
          f"text for cell 1: {line}")
    check(all(ord(ch) < 128 for ch in line), "that text is ASCII")

    print("peak-to-noise image")
    small = truth["pnr"]
    check(sess.pnr is not None and sess.pnr.shape == (sess.d1, sess.d2) and sess.pnr_factor == 2,
          f"pnr.mat ({small.shape[0]} x {small.shape[1]}) is read as a {sess.d1} x {sess.d2} image, factor 2")
    rr_, cc_ = np.mgrid[0:sess.d1, 0:sess.d2]
    check(np.allclose(sess.pnr, small[rr_ // 2, cc_ // 2]),
          "each pnr.mat pixel fills its own 2 x 2 block, unchanged (no interpolation, no shift, no transpose)")
    check(not any("pnr" in n for n in sess.notes), "no note about pnr.mat when it fits the frame")

    model.mark(0, D.DELETE)
    model.mark(1, D.KEEP)
    check(f"#2 {100 * share:.0f}% r " in model.stacked_line(0) and "(keep)" in model.stacked_line(0).split("[")[0],
          "the text names the other candidate's mark once it has one")
    check(model.counts() == {"keep": 1, "delete": 1, "motion": 0, "undecided": 2}, "marks are counted")
    check(model.undo() == 1 and model.counts()["keep"] == 0, "undo takes back the last mark")

    print("panels")
    fig = Figure(figsize=(13.5, 9.9), dpi=80)
    FigureCanvasAgg(fig)
    P = Panels(fig, model, ms)
    for k in range(sess.K):
        model.ensure_box_lim(k, ms)
        P.show_neuron(k)
        clip = model.clip_window(k, 0)
        P.set_clip(clip, mv.frames(clip[0], clip[1]), "test")
        lims = set()
        for i in range(len(P.clip_disp)):
            P.show_frame(i)
            lims.add((P.im_clip.get_clim(), P.im_ctx.get_clim()))
        check(len(lims) == 1, f"cell {k}: raw limits identical on all {len(P.clip_disp)} frames of the clip")
    P.show_neuron(0)
    model.ensure_box_lim(0, ms)
    clip = model.clip_window(0, 0)
    P.set_clip(clip, mv.frames(clip[0], clip[1]), "test")
    raw_lim = P.im_clip.get_clim()
    P.set_view("df")
    check(P.im_clip.get_clim() == D.DF_LIMITS and P.im_ctx.get_clim() == D.DF_LIMITS,
          "dF view: limits are the fixed -2..8 for crop and context")
    pk_i = clip[2] - clip[0]
    z_peak = float(P.clip_disp[pk_i].max())
    z_pre = float(np.abs(P.clip_disp[0]).max())
    check(z_peak > 8 and z_pre < 6, f"dF view: the cell stands out at the peak ({z_peak:.0f} sd) and not before ({z_pre:.1f} sd)")
    P.set_view("raw")
    check(P.im_clip.get_clim() == raw_lim, "back to raw: same limits as before")
    n_steps = len(D.BRIGHT_PRESETS)
    check(D.BRIGHT_PRESETS[D.BRIGHT_DEFAULT] == 1.0 and P.preset == D.BRIGHT_DEFAULT,
          "brightness: the panels open on the full raw range")
    check(list(D.BRIGHT_PRESETS) == sorted(D.BRIGHT_PRESETS, reverse=True)
          and 0 < D.BRIGHT_DEFAULT < n_steps - 1,
          f"brightness steps run darkest to brightest, with a step either side of the default: {D.BRIGHT_PRESETS}")
    span = raw_lim[1] - raw_lim[0]
    check(P.step_preset(+1), "one step brighter is taken")
    lim2 = P.im_clip.get_clim()
    check(lim2[0] == raw_lim[0] and lim2[1] < raw_lim[1] and P.im_ctx.get_clim() == lim2,
          "one step brighter lowers the white point only, crop and context alike")
    P.step_preset(-1)
    check(P.im_clip.get_clim() == raw_lim, "and one step back: the same limits as before")
    P.step_preset(-1)
    lim3 = P.im_clip.get_clim()
    check(lim3[0] == raw_lim[0] and lim3[1] > raw_lim[1], "one step darker raises the white point only")
    while P.step_preset(-1):
        pass
    lim_dark = P.im_clip.get_clim()
    check(P.preset == 0 and not P.step_preset(-1) and P.im_clip.get_clim() == lim_dark,
          "the darkest step is an end: no wrap-round to the brightest")
    while P.step_preset(+1):
        pass
    lim_bright = P.im_clip.get_clim()
    check(P.preset == n_steps - 1 and not P.step_preset(+1) and P.im_clip.get_clim() == lim_bright,
          "the brightest step is an end: no wrap-round to the darkest")
    check(abs((lim_dark[1] - lim_dark[0]) - D.BRIGHT_PRESETS[0] * span) < 1e-6 * span
          and abs((lim_bright[1] - lim_bright[0]) - D.BRIGHT_PRESETS[-1] * span) < 1e-6 * span,
          f"white sits at the step's fraction of the range ({D.BRIGHT_PRESETS[0]:g} and {D.BRIGHT_PRESETS[-1]:g})")
    while P.preset > D.BRIGHT_DEFAULT:
        P.step_preset(-1)
    check(P.im_clip.get_clim() == raw_lim, "back on the default step: the limits the candidate opened with")

    print("layout, colour maps, zoom")
    y_zoom, y_gal, y_tr, y_strip = (a.get_position() for a in (P.ax_zoom, P.ax_gal2, P.ax_trace, P.ax_strip))
    check(y_zoom.y0 > y_tr.y1 and y_gal.y0 > y_tr.y1 and y_tr.y0 > y_strip.y1,
          "the transient row (zoomed trace, gallery) sits above the whole-session trace and its strip")
    check(y_zoom.height > y_tr.height, "the transient row is taller than the whole-session trace")
    lim_before = (P.im_clip.get_clim(), P.im_ctx.get_clim(), P.im_sig.get_clim())
    seen = [P.im_clip.get_cmap().name]
    for _ in range(len(D.CMAP_NAMES) - 1):
        P.cycle_cmap(+1)
        seen.append(P.im_clip.get_cmap().name)
        check(len({im.get_cmap().name for im in (P.im_clip, P.im_ctx, P.im_fp, P.im_sig)}) == 1
              and P.im_fov.get_cmap().name == "gray" and P.im_strip.get_cmap().name == "gray",
              f"{P.cmap}: the four cell panels share the map; field of view and strip stay grey")
        lut = P.im_clip.get_cmap()(np.linspace(0, 1, 64))[:, :3]
        lum = lut @ np.array([0.2126, 0.7152, 0.0722])
        check(bool((np.diff(lum) > 0).all()), f"{P.cmap}: brightness rises all the way (no rainbow)")
    check(len(set(seen)) == len(D.CMAP_NAMES), f"{len(D.CMAP_NAMES)} different maps: {seen}")
    check((P.im_clip.get_clim(), P.im_ctx.get_clim(), P.im_sig.get_clim()) == lim_before,
          "changing the map moves no colour limit")
    check(P.cur_clip.get_color() == D.CMAP_OUTLINE[P.cmap] and P.cur_fov.get_color() == D.COL_CURRENT,
          "the current outline takes the map's contrast colour on the cell panels only")
    P.cycle_cmap(+1)
    check(P.cmap == "gray" and P.im_clip.get_cmap().name == "gray", "the cycle comes back to grey")
    P.cycle_cmap(-1)
    check(P.cmap == D.CMAP_NAMES[-1], "stepping back from grey gives the last map")
    P.cycle_cmap(+1)

    def width(ax):
        return abs(ax.get_xlim()[1] - ax.get_xlim()[0]), abs(ax.get_ylim()[1] - ax.get_ylim()[0])

    def inside(k):
        r0, r1, c0, c1 = model.crop_box[k]
        (xa, xb), (yb, ya) = P.ax_clip.get_xlim(), P.ax_clip.get_ylim()
        cen = model.cents[k]
        return (xa >= c0 - 0.5 - 1e-9 and xb <= c1 - 0.5 + 1e-9 and ya >= r0 - 0.5 - 1e-9
                and yb <= r1 - 0.5 + 1e-9 and xa < cen[1] < xb and ya < cen[0] < yb)

    w1 = width(P.ax_clip)
    ctx1, fp1 = width(P.ax_ctx), width(P.ax_fp)
    check(w1 == (side, side) and not P.set_zoom(-1), f"zoom x1 shows the whole {side} px crop and cannot go wider")
    for step in range(1, len(D.CLIP_ZOOMS)):
        check(P.set_zoom(+1), f"zoom step {step} accepted")
        w = width(P.ax_clip)
        check(abs(w[0] - side / D.CLIP_ZOOMS[step]) < 1e-6 and abs(w[0] - w[1]) < 1e-6 and inside(0),
              f"x{D.CLIP_ZOOMS[step]:g}: {w[0]:.1f} px square, inside the crop, cell 1's centre in view")
    check(not P.set_zoom(+1) and P.zoom == len(D.CLIP_ZOOMS) - 1, "zoom stops at the closest level")
    check(width(P.ax_ctx) == ctx1 and width(P.ax_fp) == fp1, "zoom leaves the context and footprint panels alone")
    for k in range(sess.K):                 # cells near the border: the view is shifted, not shrunk
        P.show_neuron(k)
        w = width(P.ax_clip)
        check(abs(w[0] - side / D.CLIP_ZOOMS[-1]) < 1e-6 and inside(k),
              f"cell {k}: the zoom level is kept on moving on and the cell is in view")
    P.set_zoom(-(len(D.CLIP_ZOOMS) - 1))
    check(width(P.ax_clip) == (side, side), "zooming back out restores the full crop")
    P.show_neuron(0)
    P.set_clip(clip, mv.frames(clip[0], clip[1]), "test")

    print("trace units")
    box3 = np.ones(3) / 3
    ev0 = model.events[0]
    check(P.units == "sd" and D.TRACE_UNITS[0] == "sd", "the trace axis starts in noise SD")
    y_sd = np.asarray(P.ln_raw.get_ydata(), np.float64)
    z_axis = np.convolve(y_sd, box3, mode="same")[ev0["peaks"]]
    # the plotted curve is float32 (the traces are stored that way), the detector
    # works in float64: agreement to 1e-4 sd is agreement
    check(np.allclose(z_axis, ev0["z"], rtol=0, atol=1e-4),
          f"noise SD: every event of cell 1 reads its detector height on the axis "
          f"(largest {z_axis.max():.1f} sd, largest difference {np.abs(z_axis - ev0['z']).max():.1e})")
    check("noise SD" in P.ax_trace.get_title(loc="left") and "noise SD" in P.ax_gal1.get_title(loc="left"),
          "noise SD: named in the titles of the whole-session trace and the gallery")
    zoom_lim_sd = P.ax_zoom.get_ylim()
    P.cycle_units(+1)
    y_dff = np.asarray(P.ln_raw.get_ydata(), np.float64)
    check(P.units == "dff" and np.allclose(y_dff, 100.0 * model.dff_scale[0] * sess.C_raw[0]),
          "next unit: display dF/F in percent, C_raw times the cell's dF/F scale")
    check("dF/F" in P.ax_gal2.get_title(loc="left") and P.ax_zoom.get_ylim() != zoom_lim_sd,
          "dF/F: gallery title and zoomed-trace limits follow the unit")
    P.cycle_units(+1)
    y_mat = np.asarray(P.ln_raw.get_ydata(), np.float64)
    amax = float(sess.footprints[0].max())
    check(P.units == "matlab" and np.allclose(y_mat, amax * sess.C_raw[0])
          and np.allclose(np.asarray(P.ln_c.get_ydata(), np.float64), amax * sess.C[0]),
          f"next unit: what the MATLAB viewers plot, C_raw and C times max(A) = {amax:.3g}")
    check(np.allclose(np.asarray(P.zm_raw.get_ydata(), np.float64), y_mat),
          "the zoomed trace is in the same unit as the whole-session trace")
    marks_before, counts_before = model.marks.copy(), dict(model.counts())
    n_ev_before = [len(e["peaks"]) for e in model.events]
    P.cycle_units(+1)
    check(P.units == "sd" and np.allclose(np.asarray(P.ln_raw.get_ydata(), np.float64), y_sd),
          "the cycle comes back to noise SD with the same curve")
    P.cycle_units(-1)
    check(P.units == "matlab", "stepping back from noise SD gives the MATLAB units")
    P.cycle_units(+1)
    check((model.marks == marks_before).all() and model.counts() == counts_before
          and [len(e["peaks"]) for e in model.events] == n_ev_before and P.clip == clip,
          "changing the unit changes no mark, no event count and not the clip")
    keep_scale = model.dff_scale[1]
    model.dff_scale[1] = np.nan             # a cell without a dF/F baseline
    P.units = "dff"
    P.show_neuron(1)
    check(np.allclose(np.asarray(P.ln_raw.get_ydata(), np.float64), float(sess.footprints[1].max()) * sess.C_raw[1])
          and "no dF/F baseline" in P.ax_trace.get_title(loc="left"),
          "a cell without a dF/F baseline falls back to the MATLAB units and says so")
    model.dff_scale[1] = keep_scale
    P.units = "sd"
    P.show_neuron(0)
    P.set_clip(clip, mv.frames(clip[0], clip[1]), "test")

    print("panel under the footprint")
    check(P.sig_mode == "cn" and "Cn" in P.ax_sig.get_title(loc="left"), "with a Cn.mat it shows Cn")
    lims, same = set(), True
    for k in range(sess.K):
        P.show_neuron(k)
        r0, r1, c0, c1 = model.crop_box[k]
        same = same and np.array_equal(np.asarray(P.im_sig.get_array()), sess.Cn[r0:r1, c0:c1])
        lims.add(P.im_sig.get_clim())
    check(same, "it is the Cn image cut at each cell's crop window, unchanged")
    P.bg_mode = "cn"
    P._set_fov_image()
    check(len(lims) == 1 and lims.pop() == P.im_fov.get_clim(),
          "one Cn scale for every cell, the same as the field-of-view Cn map")
    res_before = dict(model.eta)
    P.show_eta(0, failed=True)
    check(P.txt_sig.get_text() == "" and model.eta == res_before, "event-image messages stay off the Cn panel")
    check(P.sig_modes == ["cn", "pnr"], "the session offers Cn and peak-to-noise")
    cn_clim = P.im_sig.get_clim()
    check(P.toggle_sig() == "pnr" and "PNR" in P.ax_sig.get_title(loc="left")
          and "1/2 res" in P.ax_sig.get_title(loc="left"), "toggle: the panel shows PNR and says it is half resolution")
    lims, same = set(), True
    for k in range(sess.K):
        P.show_neuron(k)
        r0, r1, c0, c1 = model.crop_box[k]
        same = same and np.array_equal(np.asarray(P.im_sig.get_array()), sess.pnr[r0:r1, c0:c1])
        lims.add(P.im_sig.get_clim())
    check(same and len(lims) == 1 and lims.pop() != cn_clim,
          "PNR: cut at each cell's crop window, one scale for every cell, its own limits")
    check(P.im_fov.get_clim() == cn_clim, "the field-of-view Cn map keeps its scale")
    check(P.toggle_sig() == "cn" and P.im_sig.get_clim() == cn_clim and "Cn" in P.ax_sig.get_title(loc="left"),
          "toggle again: back to Cn with the Cn scale")
    import dataclasses
    sess_np = dataclasses.replace(sess, Cn=None)
    fig_np = Figure(figsize=(13.5, 9.9), dpi=80)
    FigureCanvasAgg(fig_np)
    model_np = ReviewModel(sess_np)
    model_np.attach_movie_stats(ms)
    P_np = Panels(fig_np, model_np, ms)
    check(P_np.sig_modes == ["pnr"] and P_np.sig_mode == "pnr" and P_np.toggle_sig() is None,
          "without a Cn.mat the panel shows PNR and there is nothing to toggle to")
    sess_nc = dataclasses.replace(sess, Cn=None, pnr=None)
    model_nc = ReviewModel(sess_nc)
    model_nc.attach_movie_stats(ms)
    fig_nc = Figure(figsize=(13.5, 9.9), dpi=80)
    FigureCanvasAgg(fig_nc)
    P_nc = Panels(fig_nc, model_nc, ms)
    model_nc.ensure_box_lim(0, ms)
    P_nc.show_neuron(0)
    check(P_nc.sig_mode == "eta" and P_nc.toggle_sig() is None
          and "event image" in P_nc.ax_sig.get_title(loc="left")
          and P_nc.txt_sig.get_text() == "computing ..." and P_nc.im_sig.get_clim() == D.DF_LIMITS
          and P_nc.bg_mode == "mean",
          "with neither Cn.mat nor pnr.mat it falls back to the event image (fixed -2..8) and the mean image")
    model_nc.store_eta(model_nc.compute_eta(0, mv, ms))
    P_nc.show_eta(0)
    check(P_nc.txt_sig.get_text() == "" and float(np.asarray(P_nc.im_sig.get_array()).max()) > 8,
          "fallback: the event image is drawn once it has been computed")
    P_nc.set_clip(clip, mv.frames(clip[0], clip[1]), "test")
    fig_nc.canvas.draw()
    check(True, "fallback: a full draw raises nothing")
    P.show_neuron(0)
    P.set_clip(clip, mv.frames(clip[0], clip[1]), "test")

    res = model.compute_eta(0, mv, ms)
    model.store_eta(res)
    P.show_eta(0)
    check(res is not None and res["r"] > 0.7, f"event image of cell 1 matches its footprint (r {res['r']:.2f})")
    dist = (0.01 + 0.001 * np.random.default_rng(3).normal(size=sess.T)).astype(np.float32)
    dist[300:303] += 0.2
    check(not P.ax_zoom_f.get_visible(), "the whole-field axis stays hidden until the scan has run")
    field_axis_before, ylim_before = P.ax_trace_f.get_visible(), P.ax_trace.get_ylim()
    model.set_disturbance(dist)
    P.set_field_z(model.field_z)
    row = np.asarray(P.im_strip.get_array())[3]
    check(P.im_strip.get_array().shape == (4, 600) and float(row.max()) == 1.0
          and float(np.median(row)) < 0.2,
          "strip has 4 rows; the whole-field row is white at the injected change and dark elsewhere")
    check(P.ax_zoom_f.get_visible() and len(P.zm_field.get_xdata()) == sess.T,
          "the whole-field score is drawn under the zoomed trace")
    # ... and along the whole session, in a band of its own above the trace and its marks
    from review_ui.panels import FIELD_BAND_TOP, TRACE_FIELD_BINS, field_modes
    from review_ui.stats import FIELD_Z
    fig.canvas.draw()
    zf = np.clip(np.asarray(model.field_z, float), 0, None)
    yb = np.asarray(P.ln_field.get_ydata(), float)
    lo_t, hi_t = P._trace_span
    span = hi_t - lo_t

    def ypx(ax, y):
        return float(ax.transData.transform((0.0, y))[1])

    zero_px, full_px = ypx(P.ax_trace_f, 0.0), ypx(P.ax_trace_f, FIELD_BAND_TOP * FIELD_Z)
    marks_px, peak_px = ypx(P.ax_trace, hi_t + 0.13 * span), ypx(P.ax_trace, hi_t)
    check(not field_axis_before and P.ax_trace_f.get_visible()
          and len(yb) == min(sess.T, TRACE_FIELD_BINS) and abs(float(yb.max()) - float(zf.max())) < 1e-4,
          "the whole-field score is drawn on the whole-session trace too, hidden until the scan "
          "has run; the injected change of three frames keeps its full height")
    check(zero_px > marks_px > peak_px and abs(full_px - P.ax_trace.get_window_extent().y1) < 1.0,
          f"its zero line lies above the transient marks, which lie above the trace's peak "
          f"({zero_px:.0f} > {marks_px:.0f} > {peak_px:.0f} px); its full scale ends at the top of the panel")
    check(P.ax_trace.get_ylim()[1] > ylim_before[1] and P.ax_trace.get_ylim()[0] == ylim_before[0]
          and "whole-field change" in P.ax_trace.get_title(loc="left"),
          "the panel gained room at the top for it, nothing moved at the bottom; the title names it")
    # a session with more frames than the line has points: one frame must not get lost
    z_long = np.ones(5 * TRACE_FIELD_BINS + 7, np.float32)
    z_long[2 * TRACE_FIELD_BINS + 3] = 30.0
    P.set_field_z(z_long)
    yl = np.asarray(P.ln_field.get_ydata(), float)
    check(len(yl) == TRACE_FIELD_BINS and float(yl.max()) == 30.0 and int((yl > 1.5).sum()) == 1
          and float(np.median(yl)) == 1.0,
          f"with {len(z_long)} frames on {TRACE_FIELD_BINS} points a jump of ONE frame keeps its full "
          f"height: each point is the largest value of its stretch, not the mean")
    P.set_field_z(model.field_z)
    # the standard-deviation image of the field (key i)
    import dataclasses
    chk = ms.sample.astype(np.float64).std(axis=0)
    check(ms.std_img.shape == (sess.d1, sess.d2) and ms.std_img.dtype == np.float32
          and float(np.abs(chk - ms.std_img).max()) < 1e-3,
          "the movie statistics hold the standard deviation of the sampled frames, pixel by pixel")
    modes = field_modes(sess, ms)
    start = P.bg_mode

    def cycle_to(mode):
        """Step the field image until it shows `mode`; False when it never does."""
        for _ in range(len(modes) + 2):
            if P.bg_mode == mode:
                return True
            P.cycle_background()
        return P.bg_mode == mode

    seen = []
    for _ in range(len(modes)):
        P.cycle_background()
        seen.append(P.bg_mode)
    check(modes == ["cn", "mean", "max", "std"] and seen[-1] == start and sorted(seen) == sorted(modes),
          f"key i steps through {modes} and comes back to where it started")
    at_std = cycle_to("std")
    lim_std = P.im_fov.get_clim()
    check(at_std and np.array_equal(np.asarray(P.im_fov.get_array()), ms.std_img)
          and "standard deviation" in P.ax_fov.get_title(loc="left")
          and lim_std[0] >= 0 and lim_std[1] <= float(ms.std_img.max()) + 1e-6 and lim_std[1] > lim_std[0],
          f"the field then shows that image on limits of its own ({lim_std[0]:.1f}..{lim_std[1]:.1f})")
    check(field_modes(sess, dataclasses.replace(ms, std_img=None)) == ["cn", "mean", "max"],
          "movie statistics without that image leave the step out")
    cycle_to(start)
    P.update_marks()
    P.cycle_background()
    P.toggle_contours()
    P.toggle_contours()
    P.show_frame(pk_i)
    out = Path(td) / "snap.png"
    P.snapshot(out, dpi=80)
    check(out.is_file() and out.stat().st_size > 20000, f"snapshot written ({out.stat().st_size} bytes)")
    check(all(a.get_animated() for a in P.animated), "animated artists are animated again after the snapshot")
    P.show_neuron(2)                      # the silent-ish cell and the gallery with few events
    clip = model.clip_window(2, 0)
    model.ensure_box_lim(2, ms)
    P.set_clip(clip, mv.frames(clip[0], clip[1]), "test")
    fig.canvas.draw()
    check(True, "a full draw of every panel raises nothing")
    mv.close()
    after = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in sd.iterdir()}
    check(before == after, "nothing in the session folder was created or modified")

print(f"\nRESULT: {'ALL PASS' if not fails else str(len(fails)) + ' FAILURE(S)'}")
sys.exit(1 if fails else 0)
