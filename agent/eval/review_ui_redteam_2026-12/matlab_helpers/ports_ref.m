function ports_ref(sd, root, out_file)
% Red team 2026-12: MATLAB's own answers for three things the window ports.
% Read-only on sd; writes out_file (scratch).
addpath(genpath(fullfile(root, 'ca_source_extraction')));
d = load(fullfile(sd, 'review_neuron.mat'));
n = d.neuron;
K = size(n.A, 2);
peaks = cell(K, 1); onsets = cell(K, 1);
for k = 1:K
    [peaks{k}, onsets{k}] = find_trace_transients(full(n.C(k, :)), 5, 10);
end
Coor = n.get_contours(0.8);
A = sparse(double(n.A)); C = full(n.C); C_raw = full(n.C_raw); %#ok<NASGU>
d1 = n.options.d1; d2 = n.options.d2; %#ok<NASGU>
ctr = n.estCenter(); %#ok<NASGU>
save(out_file, 'peaks', 'onsets', 'Coor', 'A', 'C', 'C_raw', 'd1', 'd2', 'ctr', '-v7');
fprintf('ports_ref: %d neurons written to %s\n', K, out_file);
end
