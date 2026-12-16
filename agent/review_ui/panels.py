"""
panels.py -- everything that is drawn, on a plain matplotlib Figure.

No Tk in here: the same code draws into the window (app.py) and into an
off-screen Agg figure (tests, snapshots).  The figure is built ONCE; moving to
another candidate or another frame only updates artists.  Everything that
changes during playback is an animated artist, so a frame costs one blit.

Layout
  top     FOV | clip (crop) | context clip | footprint over event image
  middle  zoomed trace | event gallery (largest, spread over the session)
  bottom  whole-session trace, with a 4-row strip under it
The transient row sits directly under the images because that is where the
looking is done; the whole session is the overview underneath.
"""
from __future__ import annotations

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle

from . import contours as _contours
from . import display as D
from .movie import to_noise_units
from .stats import FIELD_Z

STRIP_COLS = 600
# The whole-session trace.  With hi - lo = R of the trace shown: S sits in a
# band of TRACE_BAND * R under the trace, the panel ends TRACE_FOOT bands below
# lo, and TRACE_HEAD * R above hi (room for the event and transient marks).
# With the whole-field line the head is TRACE_HEAD_FIELD * R, and the line's
# zero sits FIELD_BASE * R above hi, clear of the marks.  The line has an axis
# of its own; FIELD_BAND_YLIM is the y range that puts its zero there and
# FIELD_BAND_TOP x FIELD_Z at the top edge, whatever cell is shown.
TRACE_BAND, TRACE_FOOT = 0.12, 1.15
TRACE_HEAD, TRACE_HEAD_FIELD, FIELD_BASE = 0.20, 0.46, 0.22
FIELD_BAND_TOP = 3.0
TRACE_FIELD_BINS = 1200
_f0 = (1 + TRACE_BAND * TRACE_FOOT + FIELD_BASE) / (1 + TRACE_BAND * TRACE_FOOT + TRACE_HEAD_FIELD)
FIELD_BAND_YLIM = (-_f0 * FIELD_BAND_TOP * FIELD_Z / (1 - _f0), FIELD_BAND_TOP * FIELD_Z)
STRIP_ROWS = ("baseline", "noise", "events", "field")


def _style(ax, image=False):
    ax.set_facecolor(D.AX_BG)
    for sp in ax.spines.values():
        sp.set_color(D.GRID)
        sp.set_linewidth(0.8)
    if image:
        ax.set_xticks([])
        ax.set_yticks([])
    else:
        ax.tick_params(colors=D.FG_DIM, labelsize=7, length=2.5, width=0.6)


def _title(ax, text):
    ax.set_title(text, loc="left", fontsize=8.5, color=D.FG, pad=3)


def _xy(con):
    """(row, col) contour -> (x, y) vertices."""
    return np.column_stack([con[:, 1], con[:, 0]])


def outline_xy(model, k: int):
    """Outline of cell k as (x, y) vertices; a point at its centre when the
    footprint has no usable contour."""
    con = model.contours[k]
    if con is None or len(con) < 3:
        c = model.cents[k] if np.isfinite(model.cents[k]).all() else (0.0, 0.0)
        return np.array([[c[1], c[0]], [c[1], c[0]]])
    return _xy(con)


def field_modes(sess, ms) -> list:
    """The field-of-view backgrounds key i steps through, in order."""
    order = (["cn"] if sess.Cn is not None else []) + ["mean", "max"]
    if getattr(ms, "std_img", None) is not None:
        order.append("std")
    return order


def field_image(sess, ms, mode: str, preset: int):
    """(image, lo, hi, name) of the field-of-view background: the correlation
    image on its own fixed limits, or the mean / max of the sampled frames on
    the raw limits of the brightness step, or their standard deviation (where
    the movie changes: active cells stand out, a steady bright structure does
    not) on limits of its own that the brightness step scales as well."""
    if mode == "cn" and sess.Cn is not None:
        lo, hi = (float(v) for v in np.nanpercentile(sess.Cn, (1, 99.8)))
        return sess.Cn, lo, hi, "correlation image (Cn)"
    if mode == "std" and getattr(ms, "std_img", None) is not None:
        img = ms.std_img
        lo, hi = D.raw_limits(*(float(v) for v in np.percentile(img, (1.0, 99.9))), preset)
        return img, lo, hi, "standard deviation of sampled frames"
    if mode == "max":
        img = ms.max_img
        lo, hi = D.raw_limits(ms.lo, float(np.percentile(img, 99.9)), preset)
        return img, lo, hi, "max of sampled frames"
    img = ms.mean_img
    lo, hi = D.raw_limits(*(float(v) for v in np.percentile(img, (0.5, 99.9))), preset)
    return img, lo, hi, "mean image"


class FieldZoom:
    """Zoom of the field-of-view panel, shared by the review panels and the
    merge screen.  Needs self.ax_fov, self.sess and self.m."""

    def fov_span(self):
        """(width, height) in pixels of what the field-of-view panel shows."""
        x0, x1 = sorted(self.ax_fov.get_xlim())
        y0, y1 = sorted(self.ax_fov.get_ylim())
        return x1 - x0, y1 - y0

    def _fov_set(self, x0: float, y0: float, w: float) -> None:
        d1, d2 = self.sess.d1, self.sess.d2
        w = float(np.clip(w, min(D.FOV_MIN_PX, d2), d2))
        h = w * d1 / d2
        x0 = float(np.clip(x0, -0.5, d2 - 0.5 - w))
        y0 = float(np.clip(y0, -0.5, d1 - 0.5 - h))
        self.ax_fov.set_xlim(x0, x0 + w)
        self.ax_fov.set_ylim(y0 + h, y0)

    def fov_zoom(self, step: int, x=None, y=None) -> bool:
        """Zoom in (+1) or out (-1) by D.FOV_ZOOM.  The point (x, y) -- where
        the mouse is; default the middle of the view -- stays where it is on
        screen.  Never beyond the frame, never closer than D.FOV_MIN_PX.
        True when the view changed."""
        d2 = self.sess.d2
        x0, x1 = sorted(self.ax_fov.get_xlim())
        y0, y1 = sorted(self.ax_fov.get_ylim())
        w, h = x1 - x0, y1 - y0
        nw = float(np.clip(w / D.FOV_ZOOM if step > 0 else w * D.FOV_ZOOM,
                           min(D.FOV_MIN_PX, d2), d2))
        if abs(nw - w) < 1e-6:
            return False
        if x is None or y is None:
            x, y = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        fx, fy = (x - x0) / w, (y - y0) / h
        self._fov_set(x - fx * nw, y - fy * nw * h / w, nw)
        return True

    def fov_box(self, xa: float, xb: float, ya: float, yb: float) -> bool:
        """Zoom in to a box dragged on the field: the view becomes the smallest
        one of the frame's shape that holds the whole box, centred on it."""
        d1, d2 = self.sess.d1, self.sess.d2
        w0 = self.fov_span()[0]
        w = max(abs(xb - xa), abs(yb - ya) * d2 / d1)
        self._fov_set((xa + xb) / 2.0 - w / 2.0, (ya + yb) / 2.0 - w * d1 / d2 / 2.0, w)
        return abs(self.fov_span()[0] - w0) > 1e-6

    def fov_reset(self) -> bool:
        """Show the whole field again.  True when the view changed."""
        if self.fov_span()[0] >= self.sess.d2 - 1e-6:
            return False
        self._fov_set(-0.5, -0.5, float(self.sess.d2))
        return True

    def fov_follow(self, k: int) -> None:
        """A zoomed-in field of view stays where the reviewer put it; only
        when the shown cell's centre is outside it does it move (same zoom)
        to put that cell in the middle."""
        w, h = self.fov_span()
        cen = self.m.cents[k]
        if w >= self.sess.d2 - 1e-6 or not np.isfinite(cen).all():
            return
        x0 = min(self.ax_fov.get_xlim())
        y0 = min(self.ax_fov.get_ylim())
        if not (x0 <= cen[1] <= x0 + w and y0 <= cen[0] <= y0 + h):
            self._fov_set(float(cen[1]) - w / 2.0, float(cen[0]) - h / 2.0, w)


class Panels(FieldZoom):
    def __init__(self, fig, model, mstats):
        self.fig = fig
        self.m = model
        self.sess = model.sess
        self.ms = mstats
        self.view = "raw"            # 'raw' or 'df'
        self.cmap = D.CMAP_NAMES[0]  # colour map of the cell panels
        self.zoom = 0                # index into D.CLIP_ZOOMS (clip panel)
        self._clip_name = ""
        self._zoom_label = ""
        self.units = D.TRACE_UNITS[0]    # y axis of the trace panels
        # Panel under the footprint: Cn at the cell or the peak-to-noise image
        # (toggle_sig), each on ONE scale for the whole session so a weak cell
        # looks weak; the event image when the session has neither file.
        self._sig_img = {}                      # mode -> (d1, d2) image
        self._sig_lim = {"eta": D.DF_LIMITS}    # mode -> fixed limits
        for mode, img in (("cn", self.sess.Cn), ("pnr", self.sess.pnr)):
            if img is not None:
                lo, hi = (float(v) for v in np.nanpercentile(img, (1, 99.8)))
                self._sig_img[mode] = img
                self._sig_lim[mode] = (lo, hi if hi > lo else lo + 1.0)
        self.sig_modes = [m for m in ("cn", "pnr") if m in self._sig_img] or ["eta"]
        self.sig_mode = self.sig_modes[0]
        self.preset = D.BRIGHT_DEFAULT
        self.bg_mode = "cn" if self.sess.Cn is not None else "mean"
        self.show_contours = True
        self.k = 0
        self.clip = None             # (start, stop, peak, onset)
        self.ref = "peak"
        self.clip_disp = None
        self.ctx_disp = None
        self._raw_clip = None
        self._strip_field = None
        self._build()

    def _seg_of(self, k: int):
        return outline_xy(self.m, k)

    # ------------------------------------------------------------------ build
    def _build(self):
        fig, sess, m = self.fig, self.sess, self.m
        fig.set_facecolor(D.FIG_BG)
        gs = fig.add_gridspec(3, 1, height_ratios=[3.4, 2.45, 1.75],
                              left=0.04, right=0.992, top=0.965, bottom=0.05, hspace=0.19)
        # whole-session trace and its strip: one block, no gap between them
        low = gs[2].subgridspec(2, 1, height_ratios=[1.3, 0.42], hspace=0.07)
        top = gs[0].subgridspec(1, 4, width_ratios=[1.28, 1.0, 1.0, 0.56], wspace=0.05)
        self.ax_fov = fig.add_subplot(top[0])
        self.ax_clip = fig.add_subplot(top[1])
        self.ax_ctx = fig.add_subplot(top[2])
        right = top[3].subgridspec(2, 1, hspace=0.17)
        self.ax_fp = fig.add_subplot(right[0])
        self.ax_sig = fig.add_subplot(right[1])
        self.ax_trace = fig.add_subplot(low[0])
        self.ax_strip = fig.add_subplot(low[1], sharex=self.ax_trace)
        bot = gs[1].subgridspec(1, 2, width_ratios=[1.0, 1.35], wspace=0.12)
        self.ax_zoom = fig.add_subplot(bot[0])
        gal = bot[1].subgridspec(2, 1, hspace=0.2)
        self.ax_gal1 = fig.add_subplot(gal[0])
        self.ax_gal2 = fig.add_subplot(gal[1], sharey=self.ax_gal1)
        for ax in (self.ax_fov, self.ax_clip, self.ax_ctx, self.ax_fp, self.ax_sig):
            _style(ax, image=True)
        for ax in (self.ax_trace, self.ax_strip, self.ax_zoom, self.ax_gal1, self.ax_gal2):
            _style(ax)

        # contours of every candidate, in full-frame (x, y)
        self._segs = [self._seg_of(k) for k in range(sess.K)]
        cols = self._mark_colours()

        # FOV
        self.im_fov = self.ax_fov.imshow(np.zeros((sess.d1, sess.d2), np.float32),
                                         cmap=D.CMAP, vmin=0, vmax=1, origin="upper",
                                         interpolation="nearest")
        self.lc_fov = LineCollection(self._segs, colors=cols, linewidths=0.7)
        self.ax_fov.add_collection(self.lc_fov)
        (self.cur_fov,) = self.ax_fov.plot([], [], color=D.COL_CURRENT, lw=1.7)
        self.rect_ctx = Rectangle((0, 0), 1, 1, fill=False, ec=D.FG, lw=0.7, ls=":")
        self.ax_fov.add_patch(self.rect_ctx)
        # extra outlines: the parts split off cells in this pass
        self.lc_extra_fov = LineCollection([], colors=D.COL_EXTRA, linewidths=1.2)
        self.ax_fov.add_collection(self.lc_extra_fov)
        self.ax_fov.set_xlim(-0.5, sess.d2 - 0.5)
        self.ax_fov.set_ylim(sess.d1 - 0.5, -0.5)
        self._set_fov_image()

        # clip (crop) and context: animated
        hc, hx = 2 * m.half_crop + 1, 2 * m.half_ctx + 1
        self.im_clip = self.ax_clip.imshow(np.zeros((hc, hc), np.float32), cmap=D.CMAP,
                                           vmin=0, vmax=1, origin="upper",
                                           interpolation="nearest", animated=True)
        (self.cur_clip,) = self.ax_clip.plot([], [], color=D.COL_CURRENT, lw=1.2, animated=True)
        self.lc_extra_clip = LineCollection([], colors=D.COL_EXTRA, linewidths=1.1, animated=True)
        self.ax_clip.add_collection(self.lc_extra_clip)
        # the outline being drawn by hand for a split or a trim
        (self.ln_lasso,) = self.ax_clip.plot([], [], color=D.COL_LASSO, lw=1.4, ls="--",
                                             animated=True)
        self.txt_clip = self.ax_clip.text(0.02, 0.025, "", transform=self.ax_clip.transAxes,
                                          color=D.FG, fontsize=9, family="monospace",
                                          animated=True,
                                          bbox=dict(facecolor="#000000", alpha=0.6,
                                                    edgecolor="none", pad=2.5))
        self.im_ctx = self.ax_ctx.imshow(np.zeros((hx, hx), np.float32), cmap=D.CMAP,
                                         vmin=0, vmax=1, origin="upper",
                                         interpolation="nearest", animated=True)
        self.lc_ctx = LineCollection(self._segs, colors=cols, linewidths=0.8, animated=True)
        self.ax_ctx.add_collection(self.lc_ctx)
        (self.cur_ctx,) = self.ax_ctx.plot([], [], color=D.COL_CURRENT, lw=1.3, animated=True)
        self.lc_extra_ctx = LineCollection([], colors=D.COL_EXTRA, linewidths=1.1, animated=True)
        self.ax_ctx.add_collection(self.lc_extra_ctx)

        # footprint and event-triggered image
        self.im_fp = self.ax_fp.imshow(np.zeros((hc, hc), np.float32), cmap=D.CMAP, vmin=0,
                                       vmax=1, origin="upper", interpolation="nearest")
        (self.cur_fp,) = self.ax_fp.plot([], [], color=D.COL_CURRENT, lw=1.0)
        self.lc_extra_fp = LineCollection([], colors=D.COL_EXTRA, linewidths=1.0)
        self.ax_fp.add_collection(self.lc_extra_fp)
        (self.ln_pend_fp,) = self.ax_fp.plot([], [], color=D.COL_LASSO, lw=1.1, ls="--")
        self._fp_note = ""
        sig_lim = self._sig_lim[self.sig_mode]
        self.im_sig = self.ax_sig.imshow(np.zeros((hc, hc), np.float32), cmap=D.CMAP,
                                         vmin=sig_lim[0], vmax=sig_lim[1],
                                         origin="upper", interpolation="nearest")
        (self.cur_sig,) = self.ax_sig.plot([], [], color=D.COL_CURRENT, lw=1.0)
        self.txt_sig = self.ax_sig.text(0.5, 0.5, "", transform=self.ax_sig.transAxes,
                                        color=D.FG_DIM, fontsize=8, ha="center", va="center")
        _title(self.ax_fp, "footprint")
        self._sig_title()

        # whole-session trace
        ax = self.ax_trace
        (self.ln_raw,) = ax.plot([], [], color=D.COL_RAW, lw=0.6)
        (self.ln_c,) = ax.plot([], [], color=D.COL_C, lw=0.9)
        (self.ln_s,) = ax.plot([], [], color=D.COL_S, lw=0.6)
        (self.mk_ev,) = ax.plot([], [], ls="none", marker="|", ms=5, mew=0.9, color=D.COL_EVENT)
        (self.mk_tr,) = ax.plot([], [], ls="none", marker="v", ms=5, mfc="none",
                                mec=D.FG, mew=0.8)
        (self.mk_cur,) = ax.plot([], [], ls="none", marker="v", ms=7, mfc=D.COL_CURRENT,
                                 mec=D.COL_CURRENT)
        self.span_trace = Rectangle((0, 0), 1, 1, transform=ax.get_xaxis_transform(),
                                    fc=D.COL_SPAN, ec="none", alpha=0.16)
        ax.add_patch(self.span_trace)
        self.cur_trace = ax.axvline(0, color=D.COL_CURRENT, lw=0.9, animated=True)
        ax.axhline(0, color=D.GRID, lw=0.6)
        ax.set_xlim(0, sess.T)
        ax.tick_params(labelbottom=False)
        # whole-field change score along the whole session, in a band of its own
        # above the trace and its marks (right-hand axis, the scale of the zoomed
        # trace's line): the trace, S and the marks keep the rest of the panel
        axf = self.ax_trace_f = ax.twinx()
        axf.patch.set_visible(False)
        for sp in axf.spines.values():
            sp.set_visible(False)
        (self.ln_field,) = axf.plot([], [], color=D.COL_DELETE, lw=0.8, alpha=0.95)
        axf.axhline(FIELD_Z, color=D.COL_DELETE, lw=0.5, ls=":", alpha=0.7)
        axf.axhline(0, color=D.COL_DELETE, lw=0.4, alpha=0.35)
        axf.set_ylim(*FIELD_BAND_YLIM)
        axf.set_yticks([])               # the panel ends at the figure's edge: no room for numbers
        axf.tick_params(labelbottom=False, bottom=False)
        self._field_fill = None
        axf.set_visible(False)
        self._trace_span = None          # (lo, hi) of the trace shown, for the y limits

        # strip under the trace
        ax = self.ax_strip
        self.im_strip = ax.imshow(np.zeros((len(STRIP_ROWS), STRIP_COLS), np.float32),
                                  aspect="auto", cmap=D.CMAP, vmin=0, vmax=1,
                                  extent=(0, sess.T, len(STRIP_ROWS), 0),
                                  interpolation="nearest")
        ax.set_yticks(np.arange(len(STRIP_ROWS)) + 0.5)
        ax.set_yticklabels(STRIP_ROWS, fontsize=6.5, color=D.FG_DIM)
        ax.set_xlabel("frame", fontsize=7.5, color=D.FG_DIM, labelpad=1)

        # zoomed trace
        ax = self.ax_zoom
        (self.zm_raw,) = ax.plot([], [], color=D.COL_RAW, lw=0.9)
        (self.zm_c,) = ax.plot([], [], color=D.COL_C, lw=1.4)
        self._zoom_win = (0, 1)
        self.span_zoom = Rectangle((0, 0), 1, 1, transform=ax.get_xaxis_transform(),
                                   fc=D.COL_SPAN, ec="none", alpha=0.10)
        ax.add_patch(self.span_zoom)
        self.cur_zoom = ax.axvline(0, color=D.COL_CURRENT, lw=1.0, animated=True)
        ax.axhline(0, color=D.GRID, lw=0.6)
        ax.set_xlabel("frame", fontsize=7.5, color=D.FG_DIM, labelpad=1)
        # whole-field change score on its own fixed scale (right axis), so a
        # transient can be checked against what the whole field did at that time
        axf = self.ax_zoom_f = ax.twinx()
        axf.patch.set_visible(False)
        for sp in axf.spines.values():
            sp.set_visible(False)
        (self.zm_field,) = axf.plot([], [], color=D.COL_DELETE, lw=0.9, alpha=0.9)
        axf.axhline(FIELD_Z, color=D.COL_DELETE, lw=0.5, ls=":", alpha=0.7)
        axf.set_ylim(0, 5 * FIELD_Z)
        axf.set_yticks([0, FIELD_Z, 2 * FIELD_Z])
        axf.tick_params(colors=D.COL_DELETE, labelsize=6.5, length=2, width=0.5)
        axf.set_visible(False)

        # event gallery
        self._gal = []
        for ax, name in ((self.ax_gal1, "largest events"),
                         (self.ax_gal2, "events spread over the session")):
            (raw,) = ax.plot([], [], color=D.COL_RAW, lw=0.8)
            (den,) = ax.plot([], [], color=D.COL_C, lw=1.3)
            ax.axhline(0, color=D.GRID, lw=0.6)
            labels = [ax.text(0, 0.97, "", transform=ax.get_xaxis_transform(), color=D.FG_DIM,
                              fontsize=6.5, ha="center", va="top") for _ in range(D.GALLERY_N)]
            none = ax.text(0.5, 0.5, "", transform=ax.transAxes, color=D.FG_DIM, fontsize=8.5,
                           ha="center", va="center")
            ax.set_xticks([])
            self._gal.append({"ax": ax, "raw": raw, "den": den, "labels": labels,
                              "none": none, "name": name})
        self._snip_w = D.SNIP_PRE + D.SNIP_POST + 1
        self._snip_gap = 6
        w = D.GALLERY_N * (self._snip_w + self._snip_gap)
        self.ax_gal1.set_xlim(-self._snip_gap / 2, w - self._snip_gap / 2)
        self.ax_gal2.set_xlim(-self._snip_gap / 2, w - self._snip_gap / 2)

        self.animated = [self.im_clip, self.cur_clip, self.lc_extra_clip, self.ln_lasso,
                         self.txt_clip, self.im_ctx, self.lc_ctx, self.lc_extra_ctx,
                         self.cur_ctx, self.cur_trace, self.cur_zoom]

    # ---------------------------------------------------------------- colours
    def _mark_colours(self):
        return [D.DECISION_COLOURS[int(c)] for c in self.m.marks]

    def update_marks(self):
        cols = self._mark_colours()
        self.lc_fov.set_colors(cols)
        self.lc_ctx.set_colors(cols)

    def _set_fov_image(self):
        img, lo, hi, name = field_image(self.sess, self.ms, self.bg_mode, self.preset)
        self.im_fov.set_data(img)
        self.im_fov.set_clim(lo, hi if hi > lo else lo + 1)
        _title(self.ax_fov, f"field of view - {name}")

    def cycle_background(self):
        order = field_modes(self.sess, self.ms)
        self.bg_mode = order[(order.index(self.bg_mode) + 1) % len(order)]
        self._set_fov_image()

    def toggle_contours(self):
        self.show_contours = not self.show_contours
        for a in (self.lc_fov, self.lc_ctx, self.cur_fov, self.cur_clip, self.cur_ctx,
                  self.cur_fp, self.cur_sig):
            a.set_visible(self.show_contours)

    def adopt(self, old):
        """Take over the display choices of the Panels of the neuron set shown
        before, so view, colour map, zoom, units ... survive a new pass."""
        self.view, self.preset, self.zoom, self.units = old.view, old.preset, old.zoom, old.units
        if old.bg_mode in field_modes(self.sess, self.ms):
            self.bg_mode = old.bg_mode
        while self.cmap != old.cmap:
            self.cycle_cmap(+1)
        if old.sig_mode in self.sig_modes:
            while self.sig_mode != old.sig_mode:
                self.toggle_sig()
        if not old.show_contours:
            self.toggle_contours()
        self._set_fov_image()

    def cycle_cmap(self, step: int = 1):
        """Next colour map on the cell panels (clip, context, footprint, Cn at
        the cell).  Limits do not move.  The field-of-view map and the strip stay
        grey: the decision colours of the outlines are chosen for a grey ground."""
        names = D.CMAP_NAMES
        self.cmap = names[(names.index(self.cmap) + step) % len(names)]
        cm = D.colormap(self.cmap)
        for im in (self.im_clip, self.im_ctx, self.im_fp, self.im_sig):
            im.set_cmap(cm)
        for ln in (self.cur_clip, self.cur_ctx, self.cur_fp, self.cur_sig):
            ln.set_color(D.CMAP_OUTLINE[self.cmap])
        self._clip_title()

    # ------------------------------------------------------------- clip zoom
    def clip_view(self, k: int):
        """(row_lo, row_hi, col_lo, col_hi) axis limits of the clip panel at the
        current zoom: a window around the cell's centre, D.CLIP_ZOOMS times
        smaller than the crop and shifted (not shrunk) to stay inside it."""
        r0, r1, c0, c1 = self.m.crop_box[k]
        f = D.CLIP_ZOOMS[self.zoom]
        cen = self.m.cents[k]
        if not np.isfinite(cen).all():
            cen = ((r0 + r1 - 1) / 2.0, (c0 + c1 - 1) / 2.0)
        out = []
        for c, lo, hi in ((cen[0], r0, r1), (cen[1], c0, c1)):
            h = (hi - lo) / 2.0 / f           # half the visible width, pixel edges included
            mid = float(np.clip(c, lo - 0.5 + h, hi - 0.5 - h))
            out += [mid - h, mid + h]
        return tuple(out)

    def _apply_zoom(self):
        rl, rh, cl, ch = self.clip_view(self.k)
        self.ax_clip.set_xlim(cl, ch)
        self.ax_clip.set_ylim(rh, rl)

    def set_zoom(self, step: int) -> bool:
        """Zoom the clip panel in (+1) or out (-1); True when the level changed.
        The level is kept from candidate to candidate."""
        z = int(np.clip(self.zoom + step, 0, len(D.CLIP_ZOOMS) - 1))
        if z == self.zoom:
            return False
        self.zoom = z
        self._apply_zoom()
        self._clip_title()
        return True

    def _clip_title(self):
        rl, rh, _, _ = self.clip_view(self.k)
        f = D.CLIP_ZOOMS[self.zoom]
        zoom = f" (x{f:g})" if self.zoom else ""
        cmap = "" if self.cmap == D.CMAP_NAMES[0] else f", {self.cmap}"
        _title(self.ax_clip, f"clip {rh - rl:.0f} px{zoom} - {self._clip_name}{cmap}")

    # ---------------------------------------------------------------- neuron
    def _scale(self, k):
        """(factor, offset, unit label): what is plotted is
        (trace - offset) * factor, in the units chosen with cycle_units."""
        u, note = self.units, ""
        if u == "dff":
            s = self.m.dff_scale[k]
            if np.isfinite(s):
                return 100.0 * float(s), 0.0, "display dF/F (%)"
            u, note = "matlab", ", no dF/F baseline for this cell"
        if u == "sd":
            ev = self.m.events[k]
            return 1.0 / float(ev["sigma"]), float(ev["base"]), "noise SD above the trace median"
        return (float(self.sess.footprints[k].max()), 0.0,
                "MATLAB viewer units (trace x max A)" + note)

    def cycle_units(self, step: int = 1):
        """Next y-axis unit for the whole-session trace, the zoomed trace and
        the gallery.  Only the axis changes; no statistic depends on it."""
        u = D.TRACE_UNITS
        self.units = u[(u.index(self.units) + step) % len(u)]
        self.show_neuron(self.k)
        if self.clip is not None:
            self.set_clip(self.clip, self._raw_clip, self._zoom_label, self.ref)

    def show_neuron(self, k: int):
        """Everything that depends on the candidate but not on the frame."""
        sess, m = self.sess, self.m
        self.k = k
        seg = self._segs[k]
        for ln in (self.cur_fov, self.cur_clip, self.cur_ctx, self.cur_fp, self.cur_sig):
            ln.set_data(seg[:, 0], seg[:, 1])

        r0, r1, c0, c1 = m.ctx_box[k]
        self.rect_ctx.set_bounds(c0 - 0.5, r0 - 0.5, c1 - c0, r1 - r0)
        self.im_ctx.set_extent((c0 - 0.5, c1 - 0.5, r1 - 0.5, r0 - 0.5))
        self.ax_ctx.set_xlim(c0 - 0.5, c1 - 0.5)
        self.ax_ctx.set_ylim(r1 - 0.5, r0 - 0.5)

        r0, r1, c0, c1 = m.crop_box[k]
        ext = (c0 - 0.5, c1 - 0.5, r1 - 0.5, r0 - 0.5)
        for im, ax in ((self.im_clip, self.ax_clip), (self.im_fp, self.ax_fp),
                       (self.im_sig, self.ax_sig)):
            im.set_extent(ext)
            ax.set_xlim(c0 - 0.5, c1 - 0.5)
            ax.set_ylim(r1 - 0.5, r0 - 0.5)
        self._apply_zoom()
        self.show_footprint(k)
        # footprint and event image: same data window as the clip, shown tighter
        f0, f1, g0, g1 = m.fp_box[k]
        for ax in (self.ax_fp, self.ax_sig):
            ax.set_xlim(g0 - 0.5, g1 - 0.5)
            ax.set_ylim(f1 - 0.5, f0 - 0.5)
        self._set_sig_image(k)
        self.show_eta(k)

        # traces
        f, off, unit = self._scale(k)
        t = np.arange(sess.T)
        raw = (sess.C_raw[k] - off) * f
        den = (sess.C[k] - off) * f
        self.ln_raw.set_data(t, raw)
        self.ln_c.set_data(t, den)
        lo, hi = float(min(raw.min(), 0.0)), float(max(raw.max(), den.max(), 1e-6))
        band = 0.12 * (hi - lo)
        s = sess.S[k]
        smax = float(s.max())
        self.ln_s.set_data(t, lo - band + (s / smax * band * 0.9 if smax > 0 else 0 * s))
        ev = m.events[k]
        self.mk_ev.set_data(ev["peaks"], np.full(len(ev["peaks"]), hi + 0.04 * (hi - lo)))
        peaks, _ = m.transients[k]
        self.mk_tr.set_data(peaks, np.full(len(peaks), hi + 0.13 * (hi - lo)))
        self._trace_span = (lo, hi)
        self._trace_ylim()
        self._trace_title_text = (
            f"whole session, {sess.T} frames - {unit}    grey C_raw, blue C, "
            f"orange S, | qualified events ({len(ev['peaks'])}), v clip transients")
        self._trace_title()
        self.zm_raw.set_data(t, raw)
        self.zm_c.set_data(t, den)
        self._update_strip(k)
        self._update_gallery(k, raw, den, unit)

    def _sig_title(self):
        lo, hi = self._sig_lim[self.sig_mode]
        if self.sig_mode == "cn":
            text = f"Cn, fixed {lo:.2f}..{hi:.2f}"
        elif self.sig_mode == "pnr":
            f = self.sess.pnr_factor
            text = f"PNR, fixed {lo:.0f}..{hi:.0f}" + (f" (1/{f} res)" if f > 1 else "")
        else:
            text = "event image (dF, noise units)"
        _title(self.ax_sig, text)

    def _set_sig_image(self, k: int):
        img = self._sig_img.get(self.sig_mode)
        if img is not None:
            r0, r1, c0, c1 = self.m.crop_box[k]
            self.im_sig.set_data(img[r0:r1, c0:c1])

    def toggle_sig(self):
        """Next image under the footprint: Cn <-> peak-to-noise.  Returns the
        new mode, or None when the session has only one of them (or neither)."""
        if len(self.sig_modes) < 2:
            return None
        i = self.sig_modes.index(self.sig_mode)
        self.sig_mode = self.sig_modes[(i + 1) % len(self.sig_modes)]
        self.im_sig.set_clim(*self._sig_lim[self.sig_mode])
        self._sig_title()
        self._set_sig_image(self.k)
        return self.sig_mode

    def show_eta(self, k: int, failed: bool = False):
        """Event-triggered image of cell k.  Drawn only when the panel under
        the footprint has neither Cn nor PNR to show (sig_mode 'eta'); otherwise
        it is still computed, for the footprint-match numbers in the side text."""
        if self.sig_mode != "eta":
            return
        res = self.m.eta.get(k)
        if res is None:
            self.im_sig.set_data(np.zeros_like(self.im_sig.get_array()))
            self.txt_sig.set_text("no usable event" if failed else "computing ...")
        else:
            self.im_sig.set_data(res["img"])
            self.txt_sig.set_text("")

    def _update_strip(self, k: int):
        b = self.m.blocks[k]
        sig = self.m.events[k]["sigma"] or 1.0
        nb = len(b["baseline"])
        rep = int(np.ceil(STRIP_COLS / nb))

        def wide(v):
            return np.repeat(np.asarray(v, np.float32), rep)[:STRIP_COLS]

        # baseline: mid grey = session median, full scale = +-5 noise sd
        base = np.clip(0.5 + (b["baseline"] - np.nanmedian(b["baseline"])) / sig / 10.0, 0, 1)
        # noise: block noise / session noise; 0.5 -> black, 2.0 -> white
        noise = np.clip((b["noise"] / sig - 0.5) / 1.5, 0, 1)
        n = b["n_events"].astype(np.float32)
        ev = n / n.max() if n.max() > 0 else n
        field = self._strip_field if self._strip_field is not None else np.zeros(STRIP_COLS)
        img = np.vstack([wide(np.nan_to_num(base, nan=0.5)), wide(np.nan_to_num(noise)),
                         wide(ev), field]).astype(np.float32)
        self.im_strip.set_data(img)

    def _trace_ylim(self):
        """y limits of the whole-session trace: S in a band under the trace,
        the marks above it, and -- once the whole-field score is there -- a
        band for its line above the marks (FIELD_BAND_YLIM puts the line's zero
        at the bottom of that band)."""
        if self._trace_span is None:
            return
        lo, hi = self._trace_span
        band = TRACE_BAND * (hi - lo)
        head = TRACE_HEAD_FIELD if self.ax_trace_f.get_visible() else TRACE_HEAD
        self.ax_trace.set_ylim(lo - band * TRACE_FOOT, hi + head * (hi - lo))

    def _trace_title(self):
        extra = ("    top: whole-field change (dotted = its threshold)"
                 if self.ax_trace_f.get_visible() else "")
        _title(self.ax_trace, getattr(self, "_trace_title_text", "") + extra)

    def set_field_z(self, z):
        """Whole-field change score per frame (stats.field_change_z): the 'field'
        row of the strip (white at 2 x FIELD_Z and above), the line in the
        zoomed trace, and the line in the band at the top of the whole-session
        trace.  Same for every cell."""
        z = np.clip(np.asarray(z, np.float32), 0, None)
        T = len(z)
        edges = np.linspace(0, T, STRIP_COLS + 1).astype(np.int64)
        binned = np.array([z[a:max(e, a + 1)].max() for a, e in zip(edges[:-1], edges[1:])])
        self._strip_field = np.clip(binned / (2 * FIELD_Z), 0, 1).astype(np.float32)
        self.zm_field.set_data(np.arange(T), z)
        self.ax_zoom_f.set_visible(True)
        # the whole session has more frames than the panel has pixels: the
        # largest value of each stretch is drawn, so a jump of one frame stays
        n = int(min(T, TRACE_FIELD_BINS))
        e2 = np.linspace(0, T, n + 1).astype(np.int64)
        top = np.array([z[a:max(e, a + 1)].max() for a, e in zip(e2[:-1], e2[1:])])
        xs = (e2[:-1] + e2[1:]) / 2.0
        self.ln_field.set_data(xs, top)
        if self._field_fill is not None:
            self._field_fill.remove()
        self._field_fill = self.ax_trace_f.fill_between(xs, 0, top, color=D.COL_DELETE,
                                                        alpha=0.30, lw=0)
        self.ax_trace_f.set_visible(True)
        self._trace_ylim()
        self._trace_title()
        self._zoom_title()
        self._update_strip(self.k)

    def _update_gallery(self, k: int, raw_tr, den_tr, unit: str):
        """raw_tr, den_tr: C_raw and C of cell k, already in the plotted units."""
        sess, m = self.sess, self.m
        ev = m.events[k]
        largest, spread = m.gallery(k)
        w, gap = self._snip_w, self._snip_gap
        ymin, ymax = 0.0, 1e-6
        for g, idx in zip(self._gal, (largest, spread)):
            xs, yr, yd = [], [], []
            for slot in range(D.GALLERY_N):
                lab = g["labels"][slot]
                if slot >= len(idx):
                    lab.set_text("")
                    continue
                e = idx[slot]
                on, pk = int(ev["onsets"][e]), int(ev["peaks"][e])
                a, b = on - D.SNIP_PRE, on + D.SNIP_POST + 1
                seg_r = np.full(w, np.nan)
                seg_d = np.full(w, np.nan)
                aa, bb = max(a, 0), min(b, sess.T)
                seg_r[aa - a:bb - a] = raw_tr[aa:bb]
                seg_d[aa - a:bb - a] = den_tr[aa:bb]
                x0 = slot * (w + gap)
                xs.append(np.r_[x0 + np.arange(w), np.nan])
                yr.append(np.r_[seg_r, np.nan])
                yd.append(np.r_[seg_d, np.nan])
                ymin = min(ymin, float(np.nanmin(seg_r)))
                ymax = max(ymax, float(np.nanmax(seg_r)), float(np.nanmax(seg_d)))
                lab.set_position((x0 + w / 2, 0.97))
                lab.set_text(f"fr {pk}  {ev['z'][e]:.0f} sd")
            if xs:
                g["raw"].set_data(np.concatenate(xs), np.concatenate(yr))
                g["den"].set_data(np.concatenate(xs), np.concatenate(yd))
                g["none"].set_text("")
            else:
                g["raw"].set_data([], [])
                g["den"].set_data([], [])
                g["none"].set_text("no shape-qualified events")
            _title(g["ax"], f"{g['name']} - {unit}, {w} frames each")
        pad = 0.08 * (ymax - ymin)
        self.ax_gal1.set_ylim(ymin - pad, ymax + 3 * pad)

    # ------------------------------------------------------- splits and trims
    def show_footprint(self, k: int, extra=None, note: str = ""):
        """The footprint panel of cell k: the footprint as the edits of this
        pass leave it.  extra = (kind, mask): preview of one more split or
        trim, with the part that would be split off outlined (dashed).  note
        goes into the panel's title."""
        m = self.m
        r0, r1, c0, c1 = m.crop_box[k]
        crop = m.current_fp(k, extra)[r0:r1, c0:c1]
        self.im_fp.set_data(crop)
        self.im_fp.set_clim(0, float(crop.max()) or 1.0)
        pend = np.zeros((0, 2))
        seg = self._segs[k]
        if extra is not None:
            con = _contours.footprint_contour(m.current_fp(k, extra))
            seg = _xy(con) if con is not None and len(con) >= 3 else np.zeros((0, 2))
            if extra[0] == "split":
                con = _contours.footprint_contour(m.split_parts(k, extra)[-1])
                if con is not None and len(con) >= 3:
                    pend = _xy(con)
        self.cur_fp.set_data(seg[:, 0], seg[:, 1])
        self.ln_pend_fp.set_data(pend[:, 0], pend[:, 1])
        self._fp_note = note or m.edit_text(k)
        _title(self.ax_fp, "footprint" + (f" - {self._fp_note}" if self._fp_note else ""))

    def set_extra_outlines(self, segs):
        """Outlines of the parts split off cells in this pass, in the 'extra'
        colour, on the field of view, the clip, the context and the footprint
        panel: (x, y) vertex arrays."""
        segs = [sg for sg in segs if sg is not None and len(sg) >= 2]
        for lc in (self.lc_extra_fov, self.lc_extra_clip, self.lc_extra_ctx, self.lc_extra_fp):
            lc.set_segments(segs)

    def refresh_edits(self, k: int):
        """After a split or a trim of cell k was accepted or undone: its
        outline everywhere, the outlines of every part split off in this pass,
        and its footprint panel."""
        m = self.m
        self._segs[k] = self._seg_of(k)
        self.lc_fov.set_segments(self._segs)
        self.lc_ctx.set_segments(self._segs)
        self.set_extra_outlines([_xy(c) for lst in m.part_contours.values() for c in lst
                                 if c is not None and len(c) >= 3])
        if k == self.k:
            seg = self._segs[k]
            for ln in (self.cur_fov, self.cur_clip, self.cur_ctx, self.cur_sig):
                ln.set_data(seg[:, 0], seg[:, 1])
            self.show_footprint(k)

    def set_lasso(self, xs, ys):
        """The hand-drawn outline on the clip panel (animated); empty to clear."""
        self.ln_lasso.set_data(list(xs), list(ys))

    # ------------------------------------------------------------------ clip
    def set_clip(self, clip, frames, label: str, ref: str = "peak"):
        """clip = (start, stop, peak, onset); frames (n, d1, d2) raw; label is
        the zoom panel's title (which transient, or a clicked frame); ref names
        the frame the on-image counter is relative to."""
        sess = self.sess
        self.clip = clip
        self.ref = ref
        self._raw_clip = frames
        start, stop, pk, on = clip
        for span in (self.span_trace, self.span_zoom):
            span.set_bounds(start, 0, stop - start, 1)
        a, b = max(0, pk - D.ZOOM_HALF), min(sess.T, pk + D.ZOOM_HALF + 1)
        self.ax_zoom.set_xlim(a, b - 1)
        self._zoom_win = (a, b)
        self._fit_zoom()
        self._zoom_label = label
        self._zoom_title()
        ys = np.asarray(self.mk_tr.get_ydata())
        self.mk_cur.set_data([pk], [float(ys[0]) if ys.size else 0.0])
        self._convert()

    def _fit_zoom(self):
        """y limits of the zoomed trace from what is drawn in its window."""
        a, b = self._zoom_win
        lo, hi = 0.0, 1e-6
        for ln in (self.zm_raw, self.zm_c):
            y = np.asarray(ln.get_ydata(), np.float64)[a:b]
            if y.size:
                lo, hi = min(lo, float(y.min())), max(hi, float(y.max()))
        self.ax_zoom.set_ylim(lo - 0.06 * (hi - lo), hi + 0.1 * (hi - lo))

    def _zoom_title(self):
        """Title of the zoomed trace; names the whole-field line once the scan
        has delivered it (the scan can finish after the clip was set)."""
        if self.clip is None:
            return
        start, stop = self.clip[0], self.clip[1]
        extra = "   orange: whole-field change" if self.ax_zoom_f.get_visible() else ""
        _title(self.ax_zoom, f"{self._zoom_label}   clip {start}-{stop - 1}{extra}")

    def _convert(self):
        """Raw clip -> what is drawn, for the current view.  Limits are fixed
        for the candidate; no frame is ever stretched to its own range."""
        if self._raw_clip is None:
            return
        k, m, ms = self.k, self.m, self.ms
        fr = self._raw_clip
        r0, r1, c0, c1 = m.crop_box[k]
        R0, R1, C0, C1 = m.ctx_box[k]
        if self.view == "df":
            self.clip_disp = to_noise_units(fr[:, r0:r1, c0:c1], ms.baseline[r0:r1, c0:c1],
                                            ms.noise[r0:r1, c0:c1])
            self.ctx_disp = to_noise_units(fr[:, R0:R1, C0:C1], ms.baseline[R0:R1, C0:C1],
                                           ms.noise[R0:R1, C0:C1])
            lim = D.DF_LIMITS
            name = "dF, noise units, fixed -2..8"
        else:
            self.clip_disp = fr[:, r0:r1, c0:c1]
            self.ctx_disp = fr[:, R0:R1, C0:C1]
            lim = D.raw_limits(*m.box_lim[k], self.preset)
            name = f"raw, fixed {lim[0]:.0f}..{lim[1]:.0f}"
        self.im_clip.set_clim(*lim)
        self.im_ctx.set_clim(*lim)
        self._clip_name = name
        self._clip_title()
        _title(self.ax_ctx, "context - neighbours outlined")

    def set_view(self, view: str):
        self.view = view
        self._convert()

    def step_preset(self, step: int) -> bool:
        """One brightness step brighter (+1) or darker (-1): the raw clip and
        context, and the mean / max field image.  True when the step changed;
        the steps do not wrap round, so each end stays where it is."""
        p = int(np.clip(self.preset + step, 0, len(D.BRIGHT_PRESETS) - 1))
        if p == self.preset:
            return False
        self.preset = p
        self._set_fov_image()
        self._convert()
        return True

    def show_frame(self, i: int):
        """Animated artists only."""
        if self.clip_disp is None or len(self.clip_disp) == 0:
            return
        i = int(np.clip(i, 0, len(self.clip_disp) - 1))
        start, stop, pk, on = self.clip
        self.im_clip.set_data(self.clip_disp[i])
        self.im_ctx.set_data(self.ctx_disp[i])
        fno = start + i
        self.cur_trace.set_xdata([fno, fno])
        self.cur_zoom.set_xdata([fno, fno])
        self.txt_clip.set_text(f"frame {fno}  {self.ref}{fno - pk:+d}")

    def draw_animated(self):
        for a in self.animated:
            a.axes.draw_artist(a)

    def snapshot(self, path, dpi=100):
        """Save the figure including the animated artists (off-screen use)."""
        for a in self.animated:
            a.set_animated(False)
        try:
            self.fig.savefig(str(path), dpi=dpi, facecolor=self.fig.get_facecolor())
        finally:
            for a in self.animated:
                a.set_animated(True)
