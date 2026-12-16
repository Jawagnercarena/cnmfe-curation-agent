function export_halfway(halfway_dir, session_dir, engine_root, out_file)
% Second real pass: the record of the MATLAB review in progress, as plain arrays
% that Python can read (the checkpoint holds a Sources2D object).  Read-only on
% halfway_dir and session_dir; writes out_file only, which must not exist.
%   halfway_dir  the copies of review_checkpoint.mat and merge_log_*.mat
%   session_dir  a copy of the session (for review_neuron.mat: the review set in
%                the order the script numbers it, A_review_init)
% Saved (-v7): A_review (pixels x N_review), A_ck, C_raw_ck, motion_fp, step,
% N_review_ck, a_checksum_ck, d1, d2, and per merge log i: merge_name_i,
% A_bk_i (the set before that merge step), ind_del_i.
if isfile(out_file); error('export:exists', '%s exists', out_file); end
addpath(genpath(fullfile(engine_root, 'ca_source_extraction')));
ck = load(fullfile(halfway_dir, 'review_checkpoint.mat'));
rn = load(fullfile(session_dir, 'review_neuron.mat'), 'neuron');
A_review = sparse(double(full(rn.neuron.A))); %#ok<NASGU>
A_ck = sparse(double(full(ck.neuron.A))); %#ok<NASGU>
C_raw_ck = single(full(ck.neuron.C_raw)); %#ok<NASGU>
motion_fp = sparse(double(full(ck.motion_delete_fp))); %#ok<NASGU>
step = ck.step; %#ok<NASGU>
N_review_ck = ck.fingerprint.N_review; %#ok<NASGU>
a_checksum_ck = ck.fingerprint.a_checksum; %#ok<NASGU>
a_checksum_review = full(sum(rn.neuron.A(:))); %#ok<NASGU>
d1 = rn.neuron.options.d1; %#ok<NASGU>
d2 = rn.neuron.options.d2; %#ok<NASGU>
vars = {'A_review', 'A_ck', 'C_raw_ck', 'motion_fp', 'step', 'N_review_ck', ...
    'a_checksum_ck', 'a_checksum_review', 'd1', 'd2'};
logs = dir(fullfile(halfway_dir, 'merge_log_*.mat'));
S = struct();
for i = 1:numel(logs)
    ml = load(fullfile(halfway_dir, logs(i).name));
    S.(sprintf('merge_name_%d', i)) = logs(i).name;
    S.(sprintf('A_bk_%d', i)) = sparse(double(full(ml.neuron_bk.A)));
    S.(sprintf('ind_del_%d', i)) = double(ml.ind_del(:));
end
n_merge_logs = numel(logs); %#ok<NASGU>
vars{end+1} = 'n_merge_logs';
save(out_file, vars{:}, '-v7');
if ~isempty(fieldnames(S))
    save(out_file, '-struct', 'S', '-append');
end
fprintf('exported: step %d, %d neurons in the checkpoint, %d motion tag(s), review set %d, %d merge log(s)\n', ...
    ck.step, size(ck.neuron.A, 2), size(ck.motion_delete_fp, 2), size(rn.neuron.A, 2), numel(logs));
fprintf('fingerprint N_review %d, checksum %.6f; review_neuron.mat checksum %.6f\n', ...
    ck.fingerprint.N_review, ck.fingerprint.a_checksum, full(sum(rn.neuron.A(:))));
end
