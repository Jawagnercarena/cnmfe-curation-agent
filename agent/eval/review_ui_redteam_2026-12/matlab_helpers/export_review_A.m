function export_review_A(sd, root, out_file)
% Red team 2026-12.  READ-ONLY on sd: the footprints of review_neuron.mat as a
% plain sparse matrix, in the file's own column order.
addpath(genpath(fullfile(root, 'ca_source_extraction')));
d = load(fullfile(sd, 'review_neuron.mat'));
A = sparse(double(d.neuron.A)); d1 = d.neuron.options.d1; d2 = d.neuron.options.d2; %#ok<NASGU>
save(out_file, 'A', 'd1', 'd2', '-v7');
fprintf('export_review_A: %d columns\n', size(A, 2));
end
