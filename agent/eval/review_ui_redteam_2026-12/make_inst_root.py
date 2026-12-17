"""Red team 2026-12: build an INSTRUMENTED scratch copy of an engine root.

Reads <src_root> (a scratch engine root: CNMFe_final_save.m + ca_source_extraction
+ cnmfe_scripts + cvx + deconvolveCa [+ review_engine]) and writes a copy to
<out_root>, which must not exist.  Three MATLAB files of the COPY get print
statements; nothing in the repo is touched and no number changes:

  deconvolveCa/functions/estimate_time_constant.m
      prints "[rng] ..." every time one of its three randn branches draws
      (same draws, same order, same sizes as the original lines 62-64)
  ca_source_extraction/@Sources2D/Sources2D.m
      delete():    prints "[delete] K=<columns before> idx=<columns removed>"
      orderROIs(): prints "[order] <srt>"

Optionally (--real-merge-setup) the merge-figure double in
cnmfe_scripts/cnmfe_manual_merge.m gets the real script's own set-up statements
back (estCenter, get_contours, overlapA -- the last one draws randi), so that the
MATLAB front end consumes the random numbers the real figure consumes.

Usage: make_inst_root.py <src_root> <out_root> [--real-merge-setup]
"""
import shutil
import sys
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
real_setup = "--real-merge-setup" in sys.argv[3:]
if out.exists():
    raise SystemExit(f"{out} exists; give a new folder")
if "CNMF_E_LEGACY_BIANE_CLAUDE" in str(out.resolve()) or str(out.resolve()).startswith("D:"):
    raise SystemExit("out_root has to be a scratch folder, not the repo and not D:")
shutil.copytree(src, out)


def patch(rel, old, new, count=1):
    p = out / rel
    s = p.read_text(encoding="utf-8", errors="replace")
    n = s.count(old)
    assert n == count, (rel, old[:60], n, count)
    p.write_text(s.replace(old, new), encoding="utf-8")


patch("deconvolveCa/functions/estimate_time_constant.m",
      """if ~isreal(rg); rg = real(rg) + .001*randn(size(rg)); end
rg(rg>1) = 0.95 + 0.001*randn(size(rg(rg>1)));
rg(rg<0) = 0.15 + 0.001*randn(size(rg(rg<0)));
""",
      """if ~isreal(rg); acorn_r = randn(size(rg)); fprintf('[rng] complex n=%d first=%.10g\\n', numel(acorn_r), acorn_r(1)); rg = real(rg) + .001*acorn_r; end
acorn_r = randn(size(rg(rg>1))); if ~isempty(acorn_r); fprintf('[rng] gt1 n=%d first=%.10g\\n', numel(acorn_r), acorn_r(1)); end
rg(rg>1) = 0.95 + 0.001*acorn_r;
acorn_r = randn(size(rg(rg<0))); if ~isempty(acorn_r); fprintf('[rng] lt0 n=%d first=%.10g\\n', numel(acorn_r), acorn_r(1)); end
rg(rg<0) = 0.15 + 0.001*acorn_r;
""")
patch("ca_source_extraction/@Sources2D/Sources2D.m",
      """        function delete(obj, ind)
            obj.A(:, ind) = [];
""",
      """        function delete(obj, ind)
            if islogical(ind); acorn_idx = find(ind); else; acorn_idx = ind; end
            fprintf('[delete] K=%d idx=%s\\n', size(obj.A, 2), mat2str(acorn_idx(:)'));
            obj.A(:, ind) = [];
""")
patch("ca_source_extraction/@Sources2D/Sources2D.m",
      """            obj.P.kernel_pars = obj.P.kernel_pars(srt, :);
""",
      """            obj.P.kernel_pars = obj.P.kernel_pars(srt, :);
            fprintf('[order] %s\\n', mat2str(srt(:)'));
""")
if real_setup:
    patch("cnmfe_scripts/cnmfe_manual_merge.m",
          """ind_del = false(K, 1);
IDs = [];
""",
          """ind_del = false(K, 1);
Coor = neuron.get_contours();
[img, col0, AA] = neuron.overlapA([], 0.1);
fprintf('[double] real set-up statements run: overlapA drew %d random colours\\n', numel(col0));
IDs = [];
""")
print("instrumented copy written:", out, "(real merge set-up: %s)" % real_setup)
