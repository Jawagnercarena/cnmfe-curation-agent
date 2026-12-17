function compare_merge_logs(dir_a, dir_b, engine_root)
% Scratch tool: the merge_log_*.mat files two review runs wrote (the set before
% each merge step and which columns were merged away), in the order written.
% Read-only.
addpath(genpath(fullfile(engine_root, 'ca_source_extraction')));
la = dir(fullfile(dir_a, 'merge_log_*.mat'));
lb = dir(fullfile(dir_b, 'merge_log_*.mat'));
[~, ia] = sort([la.datenum]); la = la(ia);
[~, ib] = sort([lb.datenum]); lb = lb(ib);
fprintf('merge logs: %d vs %d\n', numel(la), numel(lb));
for i = 1:min(numel(la), numel(lb))
    a = load(fullfile(dir_a, la(i).name));
    b = load(fullfile(dir_b, lb(i).name));
    fprintf('  log %d: ind_del equal %d (%d merged away of %d); set before the merge: A equal %d, C_raw equal %d\n', ...
        i, isequal(a.ind_del, b.ind_del), sum(a.ind_del), numel(a.ind_del), ...
        isequal(a.neuron_bk.A, b.neuron_bk.A), isequal(a.neuron_bk.C_raw, b.neuron_bk.C_raw));
end
end
