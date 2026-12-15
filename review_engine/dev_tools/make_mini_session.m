function make_mini_session(src_dir, out_dir, engine_root, r0, c0, n, t0, T)
% Scratch tool.  READ-ONLY on src_dir.  Writes a small pending session (a spatial
% window of n x n pixels from row r0 / column c0, T frames from frame t0) into
% out_dir, which must not exist yet.
addpath(genpath(fullfile(engine_root, 'ca_source_extraction')));
addpath(genpath(fullfile(engine_root, 'cnmfe_scripts')));
if isfolder(out_dir); error('mini:exists', 'out_dir already exists: %s', out_dir); end
[~, src_nm] = fileparts(src_dir);
[~, name] = fileparts(out_dir);
d = load(fullfile(src_dir, 'review_neuron.mat'));
src = d.neuron;
Cn = d.Cn;
d1 = src.options.d1; d2 = src.options.d2;
rows = r0 + (0:n-1); cols = c0 + (0:n-1); frames = t0 + (0:T-1);
A3 = reshape(full(src.A), d1, d2, []);
e_in = squeeze(sum(sum(A3(rows, cols, :).^2, 1), 2));
e_all = squeeze(sum(sum(A3.^2, 1), 2));
keep = find(e_in ./ max(e_all, eps) >= 0.95);
fprintf('%d of %d neurons have >= 95%% of their energy inside the window\n', numel(keep), size(A3, 3));
neuron = src.copy();
neuron.A = reshape(A3(rows, cols, keep), n * n, []);
neuron.C = src.C(keep, frames);
neuron.C_raw = src.C_raw(keep, frames);
neuron.S = src.S(keep, frames);
neuron.P.kernel_pars = src.P.kernel_pars(keep, :);
sn = reshape(src.P.sn, d1, d2);
neuron.P.sn = reshape(sn(rows, cols), [], 1);
neuron.options.d1 = n;
neuron.options.d2 = n;
neuron.options.name = fullfile(out_dir, [name '.mat']);
neuron.Coor = []; neuron.Df = []; neuron.C_df = [];
Cn = Cn(rows, cols);
mkdir(out_dir);
save(fullfile(out_dir, 'review_neuron.mat'), 'neuron', 'Cn');
save(fullfile(out_dir, 'Cn.mat'), 'Cn');
m = matfile(fullfile(src_dir, [src_nm '.mat']));
Y = m.Y(rows, cols, frames);
Ysiz = [n; n; T];
save(fullfile(out_dir, [name '.mat']), 'Y', 'Ysiz', '-v7.3');
A = sparse(neuron.A); C = neuron.C; C_raw = neuron.C_raw; S = neuron.S; kept = keep; %#ok<NASGU>
save(fullfile(out_dir, 'mini_truth.mat'), 'A', 'C', 'C_raw', 'S', 'kept', 'rows', 'cols', 'frames', '-v7');
fprintf('mini session written: %s (%d neurons, %d x %d x %d, movie class %s)\n', out_dir, numel(keep), n, n, T, class(Y));
end
