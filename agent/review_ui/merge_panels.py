"""
merge_panels.py -- the screen of the merge step.

Laid out like the MATLAB merge figure (cnmfe_manual_merge.m), and for the same
reason: deciding that several components are ONE cell needs the field to pick
them on, their shapes, their traces, and what the merged neuron would look
like -- not the clip, the event gallery and the statistics a keep / delete
decision needs.

    +----------------------------------+--------------+--------------+
    |                                  | picked cells | merged       |
    |  FIELD: every outline            | (one colour  | footprint    |
    |    click         pick            |  each)       | (preview)    |
    |    right-click   unpick          +--------------+--------------+
    |    mouse wheel   zoom            | traces of the picked cells  |
    |                                  +-----------------------------+
    |                                  | merged trace (preview)      |
    +----------------------------------+-----------------------------+

Everything here is a preview: MATLAB computes the merged neuron when the step
is finished (review_engine/AcornReviewUI.m).

No Tk in here.  The class offers the few things app.ViewerApp calls on its
panels whatever they are (show_frame, draw_animated, set_field_z, adopt ...),
so the window can swap this screen in for a merge step and the review panels
back in for the next pass.
"""
from __future__ import annotations

import numpy as np
from matplotlib import patheffects as pe
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb

from . import display as D
from .panels import FieldZoom, _style, _title, field_image, field_modes, outline_xy
from .stats import noise_sigma

MAX_TRACES = 9            # picked cells whose traces are drawn (3 colours x 3 line styles)
# A dark edge under a coloured outline, so that it reads on a bright patch of
# the field as well as on a dark one.
DARK_EDGE = [pe.Stroke(linewidth=4.8, foreground="#000000", alpha=0.85), pe.Normal()]
HOVER_EDGE = [pe.Stroke(linewidth=4.2, foreground="#000000", alpha=0.85), pe.Normal()]
THIN_EDGE = [pe.Stroke(linewidth=2.0, foreground="#000000", alpha=0.55), pe.Normal()]
ALPHA_OVERLAID = 0.6      # picked traces on one zero line: the one on top must not hide the rest
# Stacked traces: the distance between two zero lines is the largest peak among
# the picked traces plus this much (noise SD), so that no peak of a trace runs
# into the trace above it; never less than STACK_MIN_STEP.
STACK_CLEAR = 4.0
STACK_MIN_STEP = 8.0
HINT = "click cells on the field to pick them"


class MergePanels(FieldZoom):
    def __init__(self, fig, model, mstats):
        self.fig = fig
        self.m = model
        self.sess = model.sess
        self.ms = mstats
        # display choices of the review panels, kept so the next pass gets them back (adopt)
        self.view, self.preset, self.zoom, self.units = "raw", D.BRIGHT_DEFAULT, 0, D.TRACE_UNITS[0]
        self.cmap, self.sig_mode = D.CMAP_NAMES[0], None
        self.bg_mode = "cn" if self.sess.Cn is not None else "mean"
        self.show_contours = True    # the review panels' choice, carried; not used here
        self.show_others = True      # outlines of the cells that are not picked
        self.stacked = False         # picked traces: one zero line (False) or one each (True)
        self._hover = ()             # cells whose outline is lit up under the mouse
        # what app.ViewerApp looks at on any panels
        self.clip_disp = None
        self.ax_clip = None
        self._build()

    # ------------------------------------------------------------------ build
    def _build(self):
        fig, sess = self.fig, self.sess
        fig.set_facecolor(D.FIG_BG)
        gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1.0], left=0.012, right=0.99,
                              top=0.962, bottom=0.055, wspace=0.07)
        self.ax_fov = fig.add_subplot(gs[0])
        right = gs[1].subgridspec(3, 1, height_ratios=[1.2, 1.0, 1.0], hspace=0.24)
        top = right[0].subgridspec(1, 2, wspace=0.06)
        self.ax_sel = fig.add_subplot(top[0])
        self.ax_mrg = fig.add_subplot(top[1])
        self.ax_tr = fig.add_subplot(right[1])
        self.ax_mtr = fig.add_subplot(right[2], sharex=self.ax_tr)
        for ax in (self.ax_fov, self.ax_sel, self.ax_mrg):
            _style(ax, image=True)
        for ax in (self.ax_tr, self.ax_mtr):
            _style(ax)

        # the field: every outline; grouped cells light, picked cells in their colour
        self.im_fov = self.ax_fov.imshow(np.zeros((sess.d1, sess.d2), np.float32), cmap=D.CMAP,
                                         vmin=0, vmax=1, origin="upper",
                                         interpolation="nearest")
        self._segs = [outline_xy(self.m, k) for k in range(sess.K)]
        self.lc_all = LineCollection(self._segs, colors=D.COL_UNDECIDED, linewidths=0.8,
                                     path_effects=THIN_EDGE)
        self.ax_fov.add_collection(self.lc_all)
        self.lc_pick = LineCollection([], linewidths=2.4, path_effects=DARK_EDGE)
        self.ax_fov.add_collection(self.lc_pick)
        # the outline(s) under the mouse, with their numbers: drawn on top of the
        # finished picture (animated), so moving the mouse costs no full redraw
        self.lc_hover = LineCollection([], colors=D.COL_CURRENT, linewidths=1.8,
                                       path_effects=HOVER_EDGE, animated=True, zorder=6)
        self.ax_fov.add_collection(self.lc_hover)
        self.txt_hover = self.ax_fov.text(
            0, 0, "", color=D.COL_CURRENT, fontsize=9, ha="left", va="bottom", animated=True,
            zorder=7, clip_on=True,
            bbox=dict(facecolor="#000000", alpha=0.7, edgecolor="none", pad=1.5))
        (self.dots,) = self.ax_fov.plot([], [], ls="none", marker="o", ms=5, mfc=D.COL_DOT,
                                        mec="#000000", mew=0.8, zorder=5)
        self.ax_fov.set_xlim(-0.5, sess.d2 - 0.5)
        self.ax_fov.set_ylim(sess.d1 - 0.5, -0.5)
        self._set_fov_image()

        # picked cells and merged footprint: one window for both
        blank = np.zeros((8, 8, 3), np.float32)
        self.im_sel = self.ax_sel.imshow(blank, origin="upper", interpolation="nearest")
        self.im_mrg = self.ax_mrg.imshow(blank[..., 0], cmap=D.CMAP, vmin=0, vmax=1,
                                         origin="upper", interpolation="nearest")
        self.lc_sel = LineCollection([], linewidths=1.0)
        self.ax_sel.add_collection(self.lc_sel)
        self.lc_mrg = LineCollection([], linewidths=0.8, alpha=0.8)
        self.ax_mrg.add_collection(self.lc_mrg)
        self.txt_sel = self.ax_sel.text(0.5, 0.5, HINT, transform=self.ax_sel.transAxes,
                                        color=D.FG_DIM, fontsize=9, ha="center", va="center",
                                        wrap=True)
        self.txt_mrg = self.ax_mrg.text(0.5, 0.5, "", transform=self.ax_mrg.transAxes,
                                        color=D.FG_DIM, fontsize=9, ha="center", va="center")
        self._labels = []
        _title(self.ax_sel, "picked cells")
        _title(self.ax_mrg, "merged footprint (preview)")

        # traces: each picked cell in noise SD of its own trace, and the merged preview
        # the survivor (the first pick) is drawn on top, later picks under it
        self.ln_tr = [self.ax_tr.plot([], [], lw=0.8, alpha=ALPHA_OVERLAID,
                                      zorder=3 + MAX_TRACES - i)[0] for i in range(MAX_TRACES)]
        # stacked view: a zero line and the cell's number for every picked trace
        self.base_tr = [self.ax_tr.axhline(0, color=D.GRID, lw=0.5, visible=False)
                        for _ in range(MAX_TRACES)]
        self.lbl_tr = [self.ax_tr.text(0.004, 0, "", transform=self.ax_tr.get_yaxis_transform(),
                                       fontsize=7, ha="left", va="bottom", visible=False,
                                       zorder=30,
                                       bbox=dict(facecolor="#000000", alpha=0.5,
                                                 edgecolor="none", pad=0.8))
                       for _ in range(MAX_TRACES)]
        (self.ln_mtr,) = self.ax_mtr.plot([], [], color=D.COL_LASSO, lw=0.7)
        for ax in (self.ax_tr, self.ax_mtr):
            ax.axhline(0, color=D.GRID, lw=0.6)
            ax.set_xlim(0, sess.T)
            ax.set_ylim(-3, 10)
        self.ax_tr.tick_params(labelbottom=False)
        self.ax_mtr.set_xlabel("frame", fontsize=7.5, color=D.FG_DIM, labelpad=1)
        _title(self.ax_tr, "picked traces (noise SD above own median)")
        _title(self.ax_mtr, "merged trace (preview) - noise SD above its median")
        self.animated = [self.lc_hover, self.txt_hover]     # the only things drawn between full draws

    # ------------------------------------------------------------------ field
    def _set_fov_image(self):
        img, lo, hi, name = field_image(self.sess, self.ms, self.bg_mode, self.preset)
        self.im_fov.set_data(img)
        self.im_fov.set_clim(lo, hi if hi > lo else lo + 1)
        _title(self.ax_fov, f"field - {name}    click: pick   right-click: unpick   "
                            f"mouse wheel: zoom   a: all of it")

    def cycle_background(self):
        order = field_modes(self.sess, self.ms)
        self.bg_mode = order[(order.index(self.bg_mode) + 1) % len(order)]
        self._set_fov_image()

    def toggle_contours(self):
        """The outlines of the cells that are not picked, on / off (the picked
        ones stay)."""
        self.show_others = not self.show_others
        self.lc_all.set_visible(self.show_others)

    def set_hover(self, cells) -> bool:
        """Light up the outlines of these cells (the ones under the mouse) and
        write their numbers next to the first one.  True when that changed
        what is shown; the caller then blits, no full redraw is needed."""
        cells = tuple(int(k) for k in cells)
        if cells == self._hover:
            return False
        self._hover = cells
        self.lc_hover.set_segments([self._segs[k] for k in cells])
        if cells:
            seg = np.asarray(self._segs[cells[0]], np.float64).reshape(-1, 2)
            names = "  ".join(f"#{int(self.sess.cand_no[k])}" for k in cells[:6])
            more = f"  +{len(cells) - 6}" if len(cells) > 6 else ""
            if seg.size:
                self.txt_hover.set_position((float(seg[:, 0].max()) + 2.0, float(seg[:, 1].min())))
            self.txt_hover.set_text(names + more)
        else:
            self.txt_hover.set_text("")
        return True

    def step_preset(self, step: int) -> bool:
        """Brightness step of the mean / max field image (as on the review panels)."""
        p = int(np.clip(self.preset + step, 0, len(D.BRIGHT_PRESETS) - 1))
        if p == self.preset:
            return False
        self.preset = p
        self._set_fov_image()
        return True

    def fov_show_cells(self, cells):
        """Bring the given cells into view: when one of them is outside the
        view, or the whole field is shown, zoom to a window around them."""
        rr, cc = np.nonzero(np.any(self.m.masks[list(cells)], axis=0))
        if rr.size == 0:
            return
        x0, x1 = sorted(self.ax_fov.get_xlim())
        y0, y1 = sorted(self.ax_fov.get_ylim())
        inside = x0 <= cc.min() and cc.max() <= x1 and y0 <= rr.min() and rr.max() <= y1
        if inside and (x1 - x0) < self.sess.d2 - 1e-6:
            return
        size = max(float(np.ptp(cc)), float(np.ptp(rr))) + 1.0
        half = max(3.0 * size, 60.0) / 2.0
        mid_c, mid_r = (cc.min() + cc.max()) / 2.0, (rr.min() + rr.max()) / 2.0
        self.fov_box(mid_c - half, mid_c + half, mid_r - half, mid_r + half)

    # ----------------------------------------------------------------- picks
    def show_picks(self, cells, styles, grouped=(), dots=(), merged=None, merged_trace=None):
        """Everything that depends on the picks.
        cells: the picked cells in pick order; styles: one (colour, line style)
        each.  grouped: cells in groups already made (drawn light on the
        field).  dots: where the clicks landed, [(x, y), ...].  merged /
        merged_trace: the preview of the merged neuron (model.merge_preview),
        or None with fewer than two picks."""
        m, sess = self.m, self.sess
        cells = list(cells)
        done = set(int(k) for k in grouped)
        self.lc_all.set_colors([D.COL_GROUPED if k in done else D.COL_UNDECIDED
                                for k in range(sess.K)])
        self.lc_all.set_linewidths([1.2 if k in done else 0.8 for k in range(sess.K)])
        self.lc_pick.set_segments([self._segs[k] for k in cells])
        self.lc_pick.set_colors([s[0] for s in styles] or [D.COL_UNDECIDED])
        self.lc_pick.set_linestyles([s[1] for s in styles] or ["-"])
        self.dots.set_data([q[0] for q in dots], [q[1] for q in dots])

        for t in self._labels:
            t.remove()
        self._labels = []
        if cells:
            rr, cc = np.nonzero(np.any(m.masks[cells], axis=0))
            if rr.size == 0:
                rr, cc = np.array([0, sess.d1 - 1]), np.array([0, sess.d2 - 1])
            half = max(12, (int(np.ptp(rr)) + 1) // 2 + 6, (int(np.ptp(cc)) + 1) // 2 + 6)
            mid_r = (int(rr.min()) + int(rr.max())) // 2
            mid_c = (int(cc.min()) + int(cc.max())) // 2
            r0, r1 = max(0, mid_r - half), min(sess.d1, mid_r + half + 1)
            c0, c1 = max(0, mid_c - half), min(sess.d2, mid_c + half + 1)
            ext = (c0 - 0.5, c1 - 0.5, r1 - 0.5, r0 - 0.5)
            rgb = np.zeros((r1 - r0, c1 - c0, 3), np.float32)
            for k, (col, _ls) in zip(cells, styles):
                fp = sess.footprints[k][r0:r1, c0:c1]
                rgb += (fp / (float(fp.max()) or 1.0))[..., None] * np.asarray(to_rgb(col),
                                                                              np.float32)
            self.im_sel.set_data(np.clip(rgb, 0.0, 1.0))
            segs = [self._segs[k] for k in cells]
            for lc in (self.lc_sel, self.lc_mrg):
                lc.set_segments(segs)
                lc.set_colors([s[0] for s in styles])
                lc.set_linestyles([s[1] for s in styles])
            placed = []
            apart = 0.2 * max(r1 - r0, c1 - c0)           # about the width of a number
            for k, (col, _ls) in zip(cells, styles):
                cen = m.cents[k]
                if not np.isfinite(cen).all() or any(
                        np.hypot(cen[0] - q[0], cen[1] - q[1]) < apart for q in placed):
                    continue                              # stacked cells share a centre
                placed.append((float(cen[0]), float(cen[1])))
                self._labels.append(self.ax_sel.text(
                    float(cen[1]), float(cen[0]), f"#{int(sess.cand_no[k])}", color=col,
                    fontsize=8, ha="center", va="center", clip_on=True,
                    bbox=dict(facecolor="#000000", alpha=0.55, edgecolor="none", pad=1.0)))
            if merged is not None:
                crop = np.asarray(merged)[r0:r1, c0:c1]
                self.im_mrg.set_data(crop)
                self.im_mrg.set_clim(0, float(crop.max()) or 1.0)
            else:
                self.im_mrg.set_data(np.zeros((r1 - r0, c1 - c0), np.float32))
            for im, ax in ((self.im_sel, self.ax_sel), (self.im_mrg, self.ax_mrg)):
                im.set_extent(ext)
                ax.set_xlim(c0 - 0.5, c1 - 0.5)
                ax.set_ylim(r1 - 0.5, r0 - 0.5)
        else:
            self.im_sel.set_data(np.zeros((8, 8, 3), np.float32))
            self.im_mrg.set_data(np.zeros((8, 8), np.float32))
            for lc in (self.lc_sel, self.lc_mrg):
                lc.set_segments([])
        self.txt_sel.set_text("" if cells else HINT)
        self.txt_mrg.set_text("" if merged is not None else
                              ("pick a second cell" if len(cells) == 1 else ""))
        if merged is None:
            self.lc_mrg.set_segments([])
        _title(self.ax_sel, f"picked cells ({len(cells)})" if cells else "picked cells")

        # traces: all on one zero line (overlaid; alpha lets the ones underneath
        # show through), or each on a zero line of its own, the first pick on top
        # (stacked): events that happen together then stand one above the other
        t = np.arange(sess.T)
        shown = cells[:MAX_TRACES]
        ys = []
        for k in shown:
            ev = m.events[k]
            ys.append((sess.C_raw[k] - float(ev["base"])) / float(ev["sigma"]))
        stacked = self.stacked and len(ys) > 1
        step = 0.0
        if stacked:
            step = max(STACK_MIN_STEP, max(float(y.max()) for y in ys) + STACK_CLEAR)
        lo, hi = -3.0, 10.0
        for i, ln in enumerate(self.ln_tr):
            base, lbl = self.base_tr[i], self.lbl_tr[i]
            if i < len(ys):
                off = -i * step
                ln.set_data(t, ys[i] + off)
                ln.set_color(styles[i][0])
                ln.set_linestyle(styles[i][1] if not stacked else "-")
                ln.set_alpha(1.0 if stacked else ALPHA_OVERLAID)
                lo = min(lo, float(ys[i].min()) + off, off - 3.0)
                hi = max(hi, float(ys[i].max()) + off)
                base.set_ydata([off, off])
                base.set_visible(stacked)
                lbl.set_position((0.004, off))
                lbl.set_text(f"#{int(sess.cand_no[shown[i]])}")
                lbl.set_color(styles[i][0])
                lbl.set_visible(stacked)
            else:
                ln.set_data([], [])
                base.set_visible(False)
                lbl.set_visible(False)
        self.ax_tr.set_ylim(lo, hi * 1.05 if hi > 0 else hi + 1.0)
        more = f"   (the first {MAX_TRACES} of {len(cells)})" if len(cells) > MAX_TRACES else ""
        how = ("" if len(ys) < 2 else
               " - stacked, first on top; t: overlay" if stacked else
               " - overlaid; t: stack")
        _title(self.ax_tr, "picked traces (noise SD above own median)" + how + more)
        if merged_trace is not None:
            y = np.asarray(merged_trace, np.float64)
            sd = noise_sigma(y)
            y = (y - float(np.median(y))) / (sd if sd > 0 else 1.0)
            self.ln_mtr.set_data(t, y)
            self.ax_mtr.set_ylim(min(-3.0, float(y.min())), max(10.0, float(y.max())) * 1.05)
        else:
            self.ln_mtr.set_data([], [])
            self.ax_mtr.set_ylim(-3, 10)

    # ------------------------------------------------------------- time zoom
    def time_zoom(self, step: int, x=None) -> bool:
        """Zoom the two trace panels in time (+1 in, -1 out; factor 2) around
        frame x.  True when the view changed."""
        T = float(self.sess.T)
        a, b = self.ax_tr.get_xlim()
        w = b - a
        nw = float(np.clip(w / 2.0 if step > 0 else w * 2.0, min(100.0, T), T))
        if abs(nw - w) < 1e-6:
            return False
        if x is None:
            x = (a + b) / 2.0
        na = float(np.clip(x - (x - a) / w * nw, 0.0, T - nw))
        self.ax_tr.set_xlim(na, na + nw)
        return True

    def time_reset(self) -> bool:
        a, b = self.ax_tr.get_xlim()
        if a <= 0 and b >= self.sess.T:
            return False
        self.ax_tr.set_xlim(0, self.sess.T)
        return True

    # -------------------------------------------- what any panels have to offer
    def adopt(self, old):
        """Keep the display choices of the panels shown before, so they come
        back with the next pass; the field image and its brightness apply here."""
        for name in ("view", "preset", "zoom", "units", "cmap", "sig_mode", "show_contours"):
            if hasattr(old, name):
                setattr(self, name, getattr(old, name))
        mode = getattr(old, "bg_mode", self.bg_mode)
        if mode in field_modes(self.sess, self.ms):
            self.bg_mode = mode
        self._set_fov_image()

    def update_marks(self):
        pass

    def set_field_z(self, z):
        pass

    def show_eta(self, k, failed=False):
        pass

    def show_frame(self, i):
        pass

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
