function check_engine_paths(engine_root)
% Second real pass, pre-flight: put the engine copy's folders on the MATLAB path
% the way CNMFe_final_save.m does (plus review_engine, as the window path does)
% and say where the functions the review runs resolve.  Every one must resolve
% FIRST inside engine_root: the legacy checkout is on the saved MATLAB path and
% can shadow functions.  Read-only; changes the path of this MATLAB only.
addpath(genpath(fullfile(engine_root, 'ca_source_extraction')));
addpath(genpath(fullfile(engine_root, 'cnmfe_scripts')));
cvx_dirs = strsplit(genpath(fullfile(engine_root, 'cvx')), pathsep);
cvx_dirs = cvx_dirs(~cellfun(@isempty, cvx_dirs));
addpath(strjoin(cvx_dirs(~endsWith(cvx_dirs, [filesep 'narginchk_'])), pathsep));
addpath(genpath(fullfile(engine_root, 'deconvolveCa')));
addpath(fullfile(engine_root, 'review_engine'));
names = {'AcornReviewUI', 'updateTemporal_endoscope', 'updateSpatial_endoscope', ...
    'viewNeurons', 'viewNeuronsVideo', 'rebuild_movie_mat', 'extract_DF_F', ...
    'cnmfe_quick_merge', 'cnmfe_merge_neighbors', 'cnmfe_update_BG', 'Sources2D'};
root_norm = lower(strrep(engine_root, '/', filesep));
n_ok = 0;
for i = 1:numel(names)
    w = which('-all', names{i});
    if isempty(w)
        fprintf('%-26s NOT FOUND\n', names{i});
        continue;
    end
    first_in = strncmp(lower(w{1}), root_norm, numel(root_norm));
    n_ok = n_ok + first_in;
    fprintf('%-26s first inside the engine copy: %d  (%d on the path)\n', names{i}, first_in, numel(w));
    for j = 1:numel(w)
        fprintf('      %s\n', w{j});
    end
end
fprintf('RESULT: %d of %d resolve first inside %s\n', n_ok, numel(names), engine_root);
fprintf('MATLAB %s\n', version);
end
