function inspect_neuron(src_dir, engine_root)
addpath(genpath(fullfile(engine_root, 'ca_source_extraction')));
addpath(genpath(fullfile(engine_root, 'cnmfe_scripts')));
d = load(fullfile(src_dir, 'review_neuron.mat'));
neuron = d.neuron;
fprintf('class %s; Cn in file %s\n', class(neuron), mat2str(size(d.Cn)));
p = properties(neuron);
for i = 1:numel(p)
    v = neuron.(p{i});
    fprintf('  %-10s %-10s %s sparse=%d\n', p{i}, class(v), mat2str(size(v)), issparse(v));
end
f = fieldnames(neuron.P);
for i = 1:numel(f)
    v = neuron.P.(f{i});
    fprintf('  P.%-14s %-8s %s\n', f{i}, class(v), mat2str(size(v)));
end
o = neuron.options;
keys = {'d1','d2','ssub','tsub','gSig','gSiz','bSiz','dist','search_method','name','min_corr','min_pnr','deconv_flag','nk','bd','spatial_algorithm','min_pixel','merge_thr'};
for i = 1:numel(keys)
    if isfield(o, keys{i})
        v = o.(keys{i});
        if ischar(v); fprintf('  options.%s = %s\n', keys{i}, v); else; fprintf('  options.%s = %s\n', keys{i}, mat2str(v)); end
    end
end
fprintf('Fs %g; kernel class %s\n', neuron.Fs, class(neuron.kernel));
m = matfile(fullfile(src_dir, 'AVG5x-TSeries-091526-pnb106-235um-4z-000.mat'));
info = whos(m);
for i = 1:numel(info); fprintf('  movie var %s %s %s\n', info(i).name, info(i).class, mat2str(info(i).size)); end
end
