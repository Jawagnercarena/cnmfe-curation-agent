function look_vs_saved(session_dir, engine_root)
% Scratch tool: is the neuron set that went to the review window with the LAST
% 'Final Check' question (the final look, AcornReviewUI.final_look) the set
% that was saved?  Read-only.  Compares state_<seq>.mat of that question with
% neuron.mat and spatial_footprints.mat of the finished review in session_dir.
% The state file holds A as a double sparse matrix and C, C_raw, S as single,
% so the saved traces are compared after the same conversion.
addpath(genpath(fullfile(engine_root, 'ca_source_extraction')));
d = fullfile(session_dir, '.review_ui');
listing = dir(fullfile(d, 'req_*.json'));
last = 0;
n_look = 0;
for i = 1:numel(listing)
    req = jsondecode(fileread(fullfile(d, listing(i).name)));
    if isfield(req, 'look') && isequal(req.look, true)
        n_look = n_look + 1;
        last = max(last, req.seq);
    end
end
fprintf('\n=== look_vs_saved: %s ===\n', session_dir);
fprintf('questions that came with a final look: %d; the last is request %d\n', n_look, last);
if last == 0
    fprintf('RESULT: NO FINAL LOOK IN THIS FOLDER\n');
    return;
end
req = jsondecode(fileread(fullfile(d, sprintf('req_%04d.json', last))));
st = load(fullfile(d, sprintf('state_%04d.mat', last)));
s = load(fullfile(session_dir, 'neuron.mat'));
n = s.neuron;
sf = load(fullfile(session_dir, 'spatial_footprints.mat'));
K = size(n.A, 2);
ok_n = req.n == K && size(st.A, 2) == K;
ok_A = isequal(sparse(double(n.A)), st.A);
ok_C = isequal(single(full(n.C)), st.C);
ok_Cr = isequal(single(full(n.C_raw)), st.C_raw);
ok_S = isequal(single(full(n.S)), st.S);
fp = zeros(size(st.A, 2), st.d1, st.d2);
for k = 1:size(st.A, 2)
    fp(k, :, :) = reshape(full(st.A(:, k)), st.d1, st.d2);
end
ok_fp = isequal(fp, sf.spatial_footprints);
fprintf('neurons: the look has %d (its request says %d), saved %d -> equal %d\n', ...
    size(st.A, 2), req.n, K, ok_n);
fprintf('A equal %d | C equal %d | C_raw equal %d | S equal %d | spatial_footprints.mat equal %d\n', ...
    ok_A, ok_C, ok_Cr, ok_S, ok_fp);
fprintf('ids in the look: %s\n', mat2str(st.ids(:)'));
fprintf('lowest similarity in the look: %.3f; %d neuron(s) below 0.60\n', ...
    min(st.sim), sum(st.sim < 0.60));
if ok_n && ok_A && ok_C && ok_Cr && ok_S && ok_fp
    fprintf('RESULT: THE LAST FINAL LOOK IS THE SAVED SET\n');
else
    fprintf('RESULT: DIFFERENT\n');
end
end
