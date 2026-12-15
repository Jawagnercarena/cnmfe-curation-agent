function make_mini_session_ns(src_dir, out_dir, engine_root, r0, c0, n1, n2, t0, T)
% Red team 2026-12, scratch tool.  READ-ONLY on src_dir.  As
% review_engine/dev_tools/make_mini_session.m, but the window is n1 rows x n2
% columns (NOT square), so that a transposed mask or image cannot have the
% right shape.  out_dir must not exist yet.
addpath(genpath(fullfile(engine_root, 'ca_source_extraction')));
addpath(genpath(fullfile(engine_root, 'cnmfe_scripts')));
if isfolder(out_dir); error('mini:exists', 'out_dir already exists: %s', out_dir); end
[~, src_nm] = fileparts(src_dir);
[~, name] = fileparts(out_dir);
d = load(fullfile(src_dir, 'review_neuron.mat'));
src = d.neuron;
Cn = d.Cn;
d1 = src.options.d1; d2 = src.options.d2;
rows = r0 + (0:n1-1); cols = c0 + (0:n2-1); frames = t0 + (0:T-1);
A3 = reshape(full(src.A), d1, d2, []);
e_in = squeeze(sum(sum(A3(rows, cols, :).^2, 1), 2));
e_all = squeeze(sum(sum(A3.^2, 1), 2));
keep = find(e_in ./ max(e_all, eps) >= 0.95);
fprintf('%d of %d neurons have >= 95%% of their energy inside the window\n', numel(keep), size(A3, 3));
neuron = src.copy();
neuron.A = reshape(A3(rows, cols, keep), n1 * n2, []);
neuron.C = src.C(keep, frames);
neuron.C_raw = src.C_raw(keep, frames);
neuron.S = src.S(keep, frames);
neuron.P.kernel_pars = src.P.kernel_pars(keep, :);
sn = reshape(src.P.sn, d1, d2);
neuron.P.sn = reshape(sn(rows, cols), [], 1);
neuron.options.d1 = n1;
neuron.options.d2 = n2;
neuron.options.name = fullfile(out_dir, [name '.mat']);
neuron.Coor = []; neuron.Df = []; neuron.C_df = [];
Cn = Cn(rows, cols);
mkdir(out_dir);
save(fullfile(out_dir, 'review_neuron.mat'), 'neuron', 'Cn');
save(fullfile(out_dir, 'Cn.mat'), 'Cn');
m = matfile(fullfile(src_dir, [src_nm '.mat']));
Y = m.Y(rows, cols, frames);
Ysiz = [n1; n2; T];
save(fullfile(out_dir, [name '.mat']), 'Y', 'Ysiz', '-v7.3');
A = sparse(neuron.A); C = neuron.C; C_raw = neuron.C_raw; S = neuron.S; kept = keep; %#ok<NASGU>
save(fullfile(out_dir, 'mini_truth.mat'), 'A', 'C', 'C_raw', 'S', 'kept', 'rows', 'cols', 'frames', '-v7');
fprintf('mini session written: %s (%d neurons, %d x %d x %d, movie class %s)\n', out_dir, numel(keep), n1, n2, T, class(Y));
% Geometry of the first pass, computed HERE in MATLAB's own row / column terms
% (ind2sub on the columns of A, after the script's orderROIs('mean')): the
% bounding box of each neuron and where its weight sits.  Nothing of the Python
% side (orient.py) is involved.
neuron.orderROIs('mean');
fprintf('[box] pos rmin rmax cmin cmax npix (1-based, inclusive; frame %d rows x %d cols)\n', n1, n2);
for k = 1:size(neuron.A, 2)
    [rr, cc] = ind2sub([n1, n2], find(neuron.A(:, k) > 0));
    fprintf('[box] %d %d %d %d %d %d\n', k, min(rr), max(rr), min(cc), max(cc), numel(rr));
end
end
