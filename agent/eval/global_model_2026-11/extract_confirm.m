function extract_confirm(repo_root, list_file)
% extract_confirm -- review-set candidate data (C_raw full, A sparse, Cn, dims)
% out of review_neuron.mat for the confirmation sessions of CONFIRM_3ODOR.md.
%
% Same variables and file format as ../algo_bakeoff_2026-09/extract_backfill.m,
% but with explicit paths: each line of list_file is
%     <session dir>|<output .mat>
% so the output goes to this experiment's own folder and the shared
% .feature_expansion store is left alone.  Skips an output that exists.
% Reads review_neuron.mat (and Cn.mat when the review file carries no Cn).
% Never writes into a session dir and never changes an existing file; the only
% move is its own temporary file into place once the save is complete.
%
% Usage (batch):  matlab -batch "cd('<this dir>'); extract_confirm('<repo root>', '<list file>')"
addpath(genpath(fullfile(repo_root, 'ca_source_extraction')));
fid = fopen(list_file, 'r');
if fid < 0; error('cannot open %s', list_file); end
pairs = {};
while true
    ln = fgetl(fid);
    if ~ischar(ln); break; end
    ln = strtrim(ln);
    if ~isempty(ln); pairs{end+1} = ln; end %#ok<AGROW>
end
fclose(fid);
fprintf('[confirm] extracting %d sessions\n', numel(pairs));

n_ok = 0; n_skip = 0; n_fail = 0;
for i = 1:numel(pairs)
    parts = strsplit(pairs{i}, '|');
    if numel(parts) ~= 2
        n_fail = n_fail + 1;
        fprintf(2, 'FAILED line %d: expected <session dir>|<output .mat>\n', i);
        continue;
    end
    sdir = parts{1}; outname = parts{2};
    if exist(outname, 'file'); n_skip = n_skip + 1; continue; end
    try
        t0 = tic;
        rn = load(fullfile(sdir, 'review_neuron.mat'));
        C_raw = full(rn.neuron.C_raw);
        A = sparse(rn.neuron.A);
        if isfield(rn, 'Cn'); Cn = rn.Cn; else; cnl = load(fullfile(sdir, 'Cn.mat')); Cn = cnl.Cn; end
        d1 = size(Cn, 1); d2 = size(Cn, 2);
        if size(A, 1) ~= d1 * d2
            error('A rows %d ~= d1*d2 %d', size(A, 1), d1 * d2);
        end
        tmpname = [outname '.partial.mat'];
        save(tmpname, 'C_raw', 'A', 'Cn', 'd1', 'd2', '-v7');
        movefile(tmpname, outname);
        n_ok = n_ok + 1;
        fprintf('OK %s: N=%d T=%d (%.0f s)\n', sdir, size(C_raw, 1), size(C_raw, 2), toc(t0));
    catch err
        n_fail = n_fail + 1;
        fprintf(2, 'FAILED %s: %s\n', sdir, err.message);
    end
end
fprintf('[confirm] done: %d ok, %d skipped, %d failed\n', n_ok, n_skip, n_fail);
end
