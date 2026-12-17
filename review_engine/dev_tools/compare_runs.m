function compare_runs(dir_a, dir_b, engine_root, label)
% Scratch tool: compare the saved outputs of two review runs.  Read-only.
addpath(genpath(fullfile(engine_root, 'ca_source_extraction')));
fprintf('\n=== %s ===\n  A: %s\n  B: %s\n', label, dir_a, dir_b);
na = load(fullfile(dir_a, 'neuron.mat')); nb = load(fullfile(dir_b, 'neuron.mat'));
a = na.neuron; b = nb.neuron;
fprintf('final neurons: %d vs %d\n', size(a.A, 2), size(b.A, 2));
p = properties(a);
n_eq = 0; diff_props = {};
for i = 1:numel(p)
    if isequaln(a.(p{i}), b.(p{i}))
        n_eq = n_eq + 1;
    else
        diff_props{end+1} = p{i}; %#ok<AGROW>
    end
end
fprintf('neuron.mat: %d of %d properties isequaln; different: %s\n', n_eq, numel(p), strjoin(diff_props, ', '));
names = {'A', 'C', 'C_raw', 'S', 'C_df'};
for i = 1:numel(names)
    x = full(a.(names{i})); y = full(b.(names{i}));
    if isequal(size(x), size(y))
        fprintf('  %-6s max |diff| %.3g (max |value| %.3g)\n', names{i}, max(abs(x(:) - y(:))), max(abs(x(:))));
    else
        fprintf('  %-6s sizes differ: %s vs %s\n', names{i}, mat2str(size(x)), mat2str(size(y)));
    end
end
if ismember('P', diff_props)
    f = fieldnames(a.P);
    for i = 1:numel(f)
        if ~isfield(b.P, f{i}) || ~isequaln(a.P.(f{i}), b.P.(f{i})); fprintf('  P.%s differs\n', f{i}); end
    end
end
if ismember('options', diff_props)
    f = fieldnames(a.options);
    for i = 1:numel(f)
        if ~isfield(b.options, f{i}) || ~isequaln(a.options.(f{i}), b.options.(f{i}))
            v1 = a.options.(f{i}); if ~ischar(v1); v1 = mat2str(v1); end
            v2 = b.options.(f{i}); if ~ischar(v2); v2 = mat2str(v2); end
            fprintf('  options.%s differs: %s | %s\n', f{i}, v1, v2);
        end
    end
end
la = load(fullfile(dir_a, 'labels.mat')); lb = load(fullfile(dir_b, 'labels.mat'));
fprintf('labels.mat: labels equal %d (kept %d vs %d of %d); motion_delete equal %d (%d vs %d)\n', ...
    isequal(la.labels, lb.labels), sum(la.labels), sum(lb.labels), numel(la.labels), ...
    isequal(la.motion_delete, lb.motion_delete), sum(la.motion_delete), sum(lb.motion_delete));
others = {'spatial_footprints.mat', 'Coor.mat', 'Cn.mat'};
for i = 1:numel(others)
    xa = load(fullfile(dir_a, others{i})); xb = load(fullfile(dir_b, others{i}));
    fprintf('%s: isequaln %d\n', others{i}, isequaln(xa, xb));
end
txt = {'A.txt', 'C.txt', 'C_raw.txt', 'S.txt', 'C_df.txt', 'Cnn.txt'};
for i = 1:numel(txt)
    fa = dir(fullfile(dir_a, txt{i})); fb = dir(fullfile(dir_b, txt{i}));
    same = fa.bytes == fb.bytes;
    if same
        ia = fopen(fullfile(dir_a, txt{i})); ib = fopen(fullfile(dir_b, txt{i}));
        da = fread(ia, inf, '*uint8'); db = fread(ib, inf, '*uint8'); fclose(ia); fclose(ib);
        same = isequal(da, db);
    end
    fprintf('%s: byte-identical %d (%d bytes)\n', txt{i}, same, fa.bytes);
end
pa = dir(fullfile(dir_a, '*_neurons', '*.png')); pb = dir(fullfile(dir_b, '*_neurons', '*.png'));
fprintf('per-neuron images: %d vs %d\n', numel(pa), numel(pb));
ma = fileread(fullfile(dir_a, 'review_meta.txt')); mb = fileread(fullfile(dir_b, 'review_meta.txt'));
fprintf('review_meta.txt A: %s\n', meta_line(ma));
fprintf('review_meta.txt B: %s\n', meta_line(mb));
end

function s = meta_line(text)
% review_meta.txt on one line, WITHOUT its machine field.  The logs this tool
% writes are kept as records in a public repository, and the name of the
% machine a review ran on has no place there.
lines = regexp(strtrim(text), '\r?\n', 'split');
lines = lines(cellfun(@isempty, regexp(lines, '^\s*machine\s*:', 'once')));
s = strjoin(lines, ' | ');
end
