"""
Statistics tests for the review window (agent/review_ui/stats.py, contours.py,
session_files.py), on synthetic traces and a synthetic session in a temp folder.

Run:  <PYTHON_EXE> agent/test_review_ui_stats.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

AGENT = Path(__file__).resolve().parent
sys.path.insert(0, str(AGENT))

import features  # noqa: E402
from review_ui import contours, synth  # noqa: E402
from review_ui import stats as S  # noqa: E402
from review_ui.movie import Movie, compute_movie_stats, to_noise_units  # noqa: E402
from review_ui.session_files import load_session, review_rows  # noqa: E402

fails = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        fails.append(msg)


rng = np.random.default_rng(1)

print("find_trace_transients (port of the MATLAB function)")
c = np.zeros(140)
for pk, h in ((20, 5.0), (60, 9.0), (65, 4.0), (100, 3.0)):
    c[pk - 3:pk + 1] = np.linspace(h / 4, h, 4)          # rise over 4 frames
    c[pk + 1:pk + 4] = [h * 0.6, h * 0.3, h * 0.1]
peaks, onsets = S.find_trace_transients(c, 5, 10)
check(peaks.tolist() == [60, 20, 100], f"highest first, the peak 5 frames from a higher one is skipped: {peaks.tolist()}")
check(onsets.tolist() == [57, 17, 97], f"onset = first rising frame above 10% of the peak: {onsets.tolist()}")
p1, o1 = S.find_trace_transients(np.zeros(50))
check(p1.tolist() == [0] and o1.tolist() == [0], "flat trace -> its maximum as one pseudo peak")
p2, _ = S.find_trace_transients(c, 2, 10)
check(p2.tolist() == [60, 20], "k limits the number returned")

print("clip_transients (what n / N step through): the k highest first, then every other event")
T = 4000
ons = list(range(100, 3900, 150))                       # 26 events, far more than 8
amps = np.linspace(3.0, 9.0, len(ons))
x = np.zeros(T)
for o, a in zip(ons, amps):
    x += synth.calcium_trace(T, [o], amp=float(a))
den = x.copy()                                          # the denoised trace: the clean one
raw = x + np.random.default_rng(7).normal(0, 0.3, T)
ev = S.distinct_events(S.detect_events(raw))
pk8, on8 = S.find_trace_transients(den, 8, 10)
pk, on = S.clip_transients(den, ev, 8, 10)
check(len(ev["peaks"]) >= 20, f"(set-up) the trace has many qualified events: {len(ev['peaks'])}")
check(pk[:8].tolist() == pk8.tolist() and on[:8].tolist() == on8.tolist(),
      "the first 8 are the 8 highest peaks of the denoised trace, as before")
check(len(pk) > 8 and all(min(abs(int(p) - int(q)) for q in pk) < 10 for p in ev["peaks"]),
      f"every qualified event can be reached: {len(pk)} transients for {len(ev['peaks'])} events")
extra = pk[8:].tolist()
z_of = {int(p): float(z) for p, z in zip(ev["peaks"], ev["z"])}
check(all(p in z_of for p in extra) and all(min(abs(p - int(q)) for q in pk8) >= 10 for p in extra)
      and len(set(extra)) == len(extra),
      "the ones added are events not among the first 8, each once")
check([z_of[p] for p in extra] == sorted((z_of[p] for p in extra), reverse=True),
      "the added events come largest first")
check(all(int(o) <= int(p) for p, o in zip(pk, on)), "every transient has its onset at or before its peak")
quiet = np.random.default_rng(8).normal(0, 0.3, T)
ev0 = S.distinct_events(S.detect_events(quiet))
pq, _ = S.clip_transients(quiet, ev0, 8, 10)
check(len(ev0["peaks"]) == 0 and len(pq) == 8,
      "a trace with no qualified event still gets its 8 highest peaks, as before")

print("event detector agrees with features.event_features_b")
ok_rate, ok_z = True, True
for seed in range(6):
    r = np.random.default_rng(seed)
    T = 3000
    x = synth.calcium_trace(T, sorted(r.choice(np.arange(50, T - 80), 8 + seed, replace=False)),
                            amp=4.0 + seed) + r.normal(0, 0.5, T)
    ev = S.detect_events(x)
    ref = features.event_features_b(x)
    ok_rate &= abs(len(ev["peaks"]) / T * 1000.0 - ref[0]) < 1e-9
    ok_z &= (len(ev["z"]) == 0 and ref[1] == 0.0) or abs(float(np.median(ev["z"])) - ref[1]) < 1e-9
check(ok_rate, "event count matches ev_rate on 6 synthetic traces")
check(ok_z, "median peak z matches ev_snr on 6 synthetic traces")

print("distinct events (what the reviewer is shown)")
# one transient with a small pre-bump: the smoothed trace goes above the
# detection threshold at frame 99, drops back to baseline for frames 103-104,
# and goes above again at 105 -- two crossings 6 frames apart, and the highest
# point within 15 frames of either is the same peak
x = np.zeros(400)
x[100:102] = 4.3
x[106:111] = [6.0, 9.0, 12.0, 11.0, 9.0]
x[111:150] = 7.0 * np.exp(-np.arange(39) / 10.0)
x = x + np.random.default_rng(5).normal(0, 0.25, 400)
ev = S.detect_events(x)
dv = S.distinct_events(ev)
check(len(ev["peaks"]) >= 2 and len(set(ev["peaks"].tolist())) == 1,
      f"the detector counts {len(ev['peaks'])} crossings, all with the same peak (frame {int(ev['peaks'][0])})")
check(len(dv["peaks"]) == 1 and dv["n_crossings"] == len(ev["peaks"]) and dv["onsets"][0] == ev["onsets"].min(),
      "distinct_events keeps one event, at its earliest onset, and remembers the crossing count")
e0 = S.distinct_events(S.detect_events(np.zeros(100)))
check(len(e0["peaks"]) == 0 and e0["n_crossings"] == 0, "no events stays no events")

print("noise and stability")
x = rng.normal(0, 2.0, 20000)
check(abs(S.noise_sigma(x) - 2.0) < 0.1, f"noise_sigma of white noise sd 2 = {S.noise_sigma(x):.3f}")
check(S.noise_sigma(np.zeros(100)) == 1.0, "constant trace -> fallback 1.0, never 0")
T = 5000
flat = rng.normal(0, 1.0, T)
b0 = S.block_stats(flat, [])
check(b0["wander"] < 1.0, f"flat baseline: wander {b0['wander']:.2f} noise sd")
drift = flat + np.linspace(0, 12.0, T)
b1 = S.block_stats(drift, [])
check(9.0 < b1["wander"] < 13.0, f"12-sd drift injected: wander {b1['wander']:.1f} noise sd")
ev_one = np.array([100, 150, 220, 300, 410])                # all in block 0
b2 = S.block_stats(flat, ev_one)
check(b2["occupancy"] == 0.1 and b2["top_share"] == 1.0,
      "events confined to one block: occupancy 0.1, busiest block 100%")
ev_all = np.arange(250, T, 500)
b3 = S.block_stats(flat, ev_all)
check(b3["occupancy"] == 1.0 and abs(b3["top_share"] - 0.1) < 1e-9,
      "one event per block: occupancy 1.0, busiest block 10%")
# max/min over ten blocks is biased upward by sampling noise in each block's
# estimate, so this is checked on blocks long enough (6000 frames) to be tight
loud = rng.normal(0, 1.0, 60000)
loud[48000:] *= 3.0
b4 = S.block_stats(loud, [])
check(2.7 < b4["noise_ratio"] < 3.3, f"noise tripled in the last fifth: max/min {b4['noise_ratio']:.2f}")
b5 = S.block_stats(rng.normal(0, 1.0, 60000), [])
check(b5["noise_ratio"] < 1.15, f"stationary noise: max/min {b5['noise_ratio']:.2f}")
check(np.isnan(S.block_stats(flat, [])["top_share"]), "no events -> busiest-block share is nan, not 0")

print("percentiles")
pr = S.percentile_ranks([3.0, np.nan, 1.0, 2.0])
check(np.isnan(pr[1]) and pr[0] == 100.0 and abs(pr[2] - 100 / 3) < 1e-9, "nan stays nan and is not counted")

print("review-set rows")
check(review_rows(6, [1, 4]).tolist() == [0, 2, 3, 5], "review set = not auto-rejected, ascending")

with tempfile.TemporaryDirectory() as td:
    print("session loading")
    sd, truth = synth.make_session(td, d1=48, d2=72, T=1500, auto_rejected=(3,),
                                   cells=[{"r": 12, "c": 16, "onsets": list(range(60, 1400, 130)), "amp": 5.0},
                                          {"r": 14, "c": 22, "onsets": list(range(100, 1400, 210)), "amp": 4.0},
                                          {"r": 34, "c": 52, "onsets": [40, 45, 50, 330], "amp": 6.0},
                                          # wider than the rest: unambiguously the most diffuse
                                          {"r": 30, "c": 40, "onsets": [], "amp": 0.0, "sr": 5.0, "sc": 6.5}])
    before = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in sd.iterdir()}
    sess = load_session(sd)
    check(sess.layout == "pending" and sess.K == 3 and sess.n_files == 4 and sess.n_auto == 1,
          "pending layout: 4 candidates, 1 auto-rejected, 3 shown")
    check(sess.cand_no.tolist() == [1, 2, 3], "numbers shown are the all-candidate numbers")
    check(np.allclose(sess.footprints, truth["footprints"][:3]), "footprints of the review set")
    check(sess.A_all.shape == (4, 48 * 72), "A_all keeps every component for the dF/F baseline")

    print("display dF/F baseline")
    mv = Movie(sd)
    ms = compute_movie_stats(mv, n_pairs=200)
    A_hat, nA = S.unit_footprints(sess.A_all)
    f0 = S.compute_f0(A_hat, nA, sess.C_raw_all[:, ms.sample_idx], ms.sample)
    a_hat = np.asarray(A_hat.todense())
    expect = a_hat @ truth["background"].ravel()
    rel = np.abs(f0 - expect) / expect
    check(rel.max() < 0.02, f"F0 = footprint-weighted background, worst error {100 * rel.max():.2f}%")
    # what extract_DF_F.m does with the same inputs (three-argument call)
    Y = ms.sample.reshape(len(ms.sample_idx), -1).T.astype(float)
    C = nA[:, None] * sess.C_raw_all[:, ms.sample_idx].astype(float)
    i_bg = int(np.argmin((a_hat ** 6).sum(axis=1)))
    non_bg = np.ones(4, bool)
    non_bg[i_bg] = False
    Yf = a_hat @ Y - (a_hat @ a_hat[non_bg].T) @ C[non_bg]
    Df = np.median(Yf, axis=1)
    check(i_bg == 3, f"the wide cell is the one extract_DF_F takes for background (row {i_bg})")
    # The two formulas differ only by (a_k' a_i) * C_i, i the 'background' cell:
    # identical for cells that do not overlap it.  compute_f0 projects in single
    # precision, hence 1e-5 and not machine epsilon.
    far = [k for k in range(4) if k != i_bg and abs((a_hat[k] * a_hat[i_bg]).sum()) < 1e-9]
    check(len(far) >= 1 and np.allclose(f0[far], Df[far], rtol=1e-5),
          f"equals extract_DF_F's Df for cells that do not overlap its 'background' cell ({far})")
    check(S.zeroed_by_save(A_hat) == i_bg, f"zeroed_by_save names the cell MATLAB would zero (row {i_bg})")
    check(np.all(f0 > 0), "every cell gets a positive baseline, none is zeroed")

    print("dF view is in noise units")
    blank = np.tile(truth["background"], (40, 1, 1)) + rng.normal(0, 2.0, (40, 48, 72))
    z = to_noise_units(blank, ms.baseline, ms.noise)
    sdz = float(z[:, 4:-4, 4:-4].std())
    check(0.7 < sdz < 1.3, f"pure-noise frames have SD {sdz:.2f} in the dF view (1.0 expected)")
    check(ms.hi > ms.lo and ms.sample.dtype == np.uint8, "raw limits and an 8-bit sample")

    print("neighbours")
    masks = S.overlap_masks(truth["footprints"])
    cents = S.centroids(truth["footprints"])
    check(np.allclose(cents[0], [12, 16], atol=0.05), f"centroid (row, col) of cell 0: {cents[0].round(2).tolist()}")
    nb = S.neighbour_table(cents, masks, truth["C_raw"], max_dist=1e9)
    ref = features.pairwise_overlap(truth["footprints"])
    ok = all(abs(e["overlap"] - ref[i, e["j"]]) < 1e-12 for i in range(4) for e in nb[i])
    check(ok and all(len(nb[i]) == 3 for i in range(4)), "overlap equals features.pairwise_overlap for every pair")
    check(nb[0][0]["j"] == 1 and nb[0][0]["overlap"] > 0.3, "nearest neighbour of cell 0 is the overlapping cell 1")
    dup = np.vstack([truth["C_raw"][0], truth["C_raw"][0] + rng.normal(0, 0.05, 1500)])
    nb2 = S.neighbour_table(cents[:2], masks[:2], dup)
    check(nb2[0][0]["merge"] is True, "overlapping pair with the same trace is flagged as a merge hint")
    check(nb[0][0]["merge"] is False, "overlapping pair with different traces is not")

    print("contour")
    fp = truth["footprints"][0]
    con = contours.footprint_contour(fp)
    from matplotlib.path import Path as MplPath
    rr, cc = np.mgrid[0:48, 0:72]
    inside = MplPath(con).contains_points(np.column_stack([rr.ravel(), cc.ravel()])).reshape(48, 72)
    frac = float((fp[inside] ** 2).sum() / (fp ** 2).sum())
    check(0.70 < frac < 0.90, f"the contour encloses {100 * frac:.0f}% of the footprint energy (80% rule)")
    check(contours.footprint_contour(np.zeros((48, 72))) is None, "empty footprint -> no contour, no exception")

    print("event image and whole-field measure")
    ev = S.detect_events(sess.C_raw[0])
    eta, n = S.event_triggered_image(mv, ev["peaks"], ev["onsets"], (0, 48, 0, 72))
    ag = S.footprint_agreement(eta, sess.footprints[0])
    check(ag["r"] > 0.8 and ag["shift"] < 1.5, f"cell 0: footprint match r {ag['r']:.2f}, centre shift {ag['shift']:.1f} px")
    ag_wrong = S.footprint_agreement(eta, sess.footprints[2])
    check(not (ag_wrong["r"] > 0.3), f"another cell's footprint does not match it (r {ag_wrong['r']:.2f})")
    # whole-field change: a slow rise of the disturbance must NOT score, a jump must
    dist = 0.01 + 0.002 * rng.normal(size=1500) + np.linspace(0, 0.05, 1500)
    dist[[59, 60, 61, 700]] += 0.2
    fz = S.field_change_z(dist)
    check(fz[60] > S.FIELD_Z and fz[700] > S.FIELD_Z, f"a jump scores high ({fz[60]:.0f}, {fz[700]:.0f})")
    quiet = np.ones(1500, bool)
    quiet[[59, 60, 61, 700]] = False
    check(float(np.abs(fz[quiet]).max()) < S.FIELD_Z and abs(float(np.median(fz[1300:]))) < 1.0,
          "a slow drift of the whole field does not: the running median removes it")
    share, hit = S.field_coincidence(np.array([60, 190, 320]), fz)
    check(hit == 1 and abs(share - 1 / 3) < 1e-9, "one of three events coincides with a whole-field change")
    check(np.isnan(S.field_coincidence(np.array([], int), fz)[0]), "no events -> nan")
    # chance level: onsets 57..62 and 698..701 are the ones whose window holds a jump
    every = np.array([S.field_coincidence(np.array([o]), fz)[1] for o in range(1500)])
    check(abs(S.field_chance(fz) - every.mean()) < 1e-12 and int(every.sum()) == 10,
          f"chance level = share of all possible onsets that would count ({int(every.sum())} of 1500)")
    mv.close()

    after = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in sd.iterdir()}
    check(before == after, "nothing in the session folder was created or modified")

print(f"\nRESULT: {'ALL PASS' if not fails else str(len(fails)) + ' FAILURE(S)'}")
sys.exit(1 if fails else 0)
