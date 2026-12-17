classdef AcornReviewUI < handle
% AcornReviewUI -- the MATLAB end of the Python review window (agent/review_ui/).
%
% CNMFe_final_save.m creates one of these when it is started by the window
% (base variable REVIEW_UI set, under matlab -batch).  The script keeps its
% step sequence, its updates, its checkpoints and its save.  Wherever it would
% open a dialog or a viewer it calls ask / pass / merge here instead; each
% writes a request into <session>/.review_ui/, waits for the window's reply
% file, and applies the reply with the same statements the MATLAB viewers use.
% File formats: agent/review_ui/protocol.py.
%
% Nothing here runs when REVIEW_UI is not set; the MATLAB dialogs and viewers
% are then used exactly as before.

    properties
        folder          % <session>/.review_ui
        token           % must match lock.json written by the window
        seq = 0;        % number of the last request written
        ids = [];       % K x 1, id of each column of neuron.A
        sim = [];       % K x 1, lowest footprint similarity to itself across the updates since the last pass
        next_id = 1;    % next id for a neuron that cannot be traced back
        n_review = 0;   % size of the review set (ids 1..n_review are candidates)
        A_ref = [];     % neuron.A at the last sync
        look_seq = 0;   % number of the question the set of the final look was exported for (0: none)
        look_n = 0;     % neurons in that set
        t_start         % datenum when the engine attached
        grace = 600;    % seconds without a window heartbeat before giving up
        poll = 0.25;    % seconds between looks for the reply file
    end

    methods
        function obj = AcornReviewUI(session_dir, token)
            obj.folder = fullfile(session_dir, '.review_ui');
            lock_file = fullfile(obj.folder, 'lock.json');
            if ~isfile(lock_file)
                error('ACORN:noLock', ['REVIEW_UI is set but %s does not exist. This script ' ...
                    'is started by agent/review_gui.py; in an interactive MATLAB, clear ' ...
                    'REVIEW_UI and run it again to use the MATLAB dialogs.'], lock_file);
            end
            lock = jsondecode(fileread(lock_file));
            if ~isfield(lock, 'token') || ~strcmp(char(lock.token), char(token))
                error('ACORN:tokenMismatch', ['REVIEW_UI_TOKEN does not match the review ' ...
                    'window''s lock in %s (a stale REVIEW_UI variable, or a second engine ' ...
                    'on this session).'], obj.folder);
            end
            obj.token = char(token);
            obj.t_start = now;
            g = str2double(getenv('ACORN_REVIEW_GRACE'));
            if ~isnan(g) && g > 0; obj.grace = g; end
            listing = dir(fullfile(obj.folder, 'req_*.json'));
            for i = 1:numel(listing)
                n = sscanf(listing(i).name, 'req_%d.json');
                if ~isempty(n); obj.seq = max(obj.seq, n(1)); end
            end
            info = struct('schema', 1, 'pid', feature('getpid'), ...
                'release', version('-release'), 'token', obj.token, ...
                'started', datestr(obj.t_start, 'yyyy-mm-dd HH:MM:SS'));
            AcornReviewUI.write_text(fullfile(obj.folder, 'engine.json'), jsonencode(info));
            obj.heartbeat();
            fprintf('  [review window] engine attached (pid %d); requests continue at %d.\n', ...
                info.pid, obj.seq + 1);
        end

        function begin(obj, neuron)
            % The review set as loaded from review_neuron.mat: ids 1..N in its order.
            K = size(neuron.A, 2);
            obj.ids = (1:K)';
            obj.sim = ones(K, 1);
            obj.n_review = K;
            obj.next_id = K + 1;
            obj.A_ref = neuron.A;
        end

        function sync(obj, neuron)
            % Carry the ids over to the neuron set as it is now.  Sources2D has no
            % ids.  Between two calls exactly one of two things has happened:
            %   - the set was re-ordered and/or shortened with the footprints
            %     untouched (orderROIs, a delete): every column still has an
            %     identical partner, so match those;
            %   - an update block ran (updateTemporal / quickMerge / updateSpatial /
            %     trimSpatial / compactSpatial / MergeNeighbors).  It changes the
            %     footprints, but it only ever REMOVES columns, it never re-orders
            %     them.  So the ancestor of a column is found by an order-preserving
            %     alignment, not by "most similar": among stacked near-duplicate
            %     candidates the most similar previous footprint is often the
            %     neighbour's.
            % The match gives the cosine similarity between a column and its
            % ancestor; a low value says the update reshaped that footprint.
            % obj.sim keeps, per neuron, the LOWEST such value since the
            % reviewer last went through the set in a pass (pass() sets it
            % back to 1).  It has to be carried here: checkpoint() calls sync
            % right after an update, and the sync of the pass or merge step
            % that follows finds every column unchanged, which on its own
            % would overwrite the value with 1 before the window ever saw it.
            A = neuron.A;
            K = size(A, 2);
            Kr = size(obj.A_ref, 2);
            new_ids = zeros(K, 1);
            new_sim = zeros(K, 1);
            if K > 0 && Kr > 0 && size(obj.A_ref, 1) == size(A, 1)
                nr = sqrt(sum(obj.A_ref.^2, 1)) + 1e-12;
                nc = sqrt(sum(A.^2, 1)) + 1e-12;
                S = full(obj.A_ref' * A);
                S = bsxfun(@rdivide, bsxfun(@rdivide, S, full(nr)'), full(nc));
                if all(max(S, [], 1) > 1 - 1e-9)
                    [new_ids, new_sim] = AcornReviewUI.match_identical(S, obj.ids);
                else
                    [new_ids, new_sim] = AcornReviewUI.match_in_order(S, obj.ids);
                end
            end
            if K > 0 && numel(obj.sim) == numel(obj.ids)
                [had, at] = ismember(new_ids, obj.ids);
                carried = ones(K, 1);
                carried(had) = obj.sim(at(had));
                new_sim = min(new_sim(:), carried);
            end
            for j = find(new_ids == 0)'
                new_ids(j) = obj.next_id;
                obj.next_id = obj.next_id + 1;
            end
            obj.ids = new_ids;
            obj.sim = new_sim;
            obj.A_ref = A;
        end

        function checkpoint(obj, neuron, stage)
            % Called right after the script saved review_checkpoint.mat for
            % `stage`: store the ids that go with exactly that neuron set, so a
            % resumed review shows the same numbers.
            obj.sync(neuron);
            ids = obj.ids; sim = obj.sim; next_id = obj.next_id; %#ok<NASGU,PROP>
            n_review = obj.n_review; %#ok<NASGU,PROP>
            K = size(neuron.A, 2); %#ok<NASGU>
            a_checksum = full(sum(neuron.A(:))); %#ok<NASGU>
            dest = fullfile(obj.folder, sprintf('ids_stage_%d.mat', stage));
            tmp = [dest '.tmp'];
            try
                save(tmp, 'ids', 'sim', 'next_id', 'n_review', 'K', 'a_checksum', 'stage', '-v7');
                movefile(tmp, dest, 'f');
            catch err_ids
                fprintf(2, '  [review window] WARNING: ids for stage %d not stored (%s).\n', ...
                    stage, err_ids.message);
            end
        end

        function resume(obj, neuron, stage)
            % The script has swapped in the checkpointed neuron set of `stage`.
            % Take the ids stored with it; if they are missing or belong to
            % another set, fall back to matching against the original review
            % set (numbers may then be off for reshaped footprints) and say so.
            src = fullfile(obj.folder, sprintf('ids_stage_%d.mat', stage));
            ok = false;
            if isfile(src)
                try
                    st = load(src);
                    chk = full(sum(neuron.A(:)));
                    ok = st.K == size(neuron.A, 2) && st.n_review == obj.n_review ...
                        && abs(st.a_checksum - chk) <= 1e-6 * max(1, abs(chk));
                catch
                    ok = false;
                end
            end
            if ok
                obj.ids = st.ids(:);
                obj.sim = st.sim(:);
                obj.next_id = st.next_id;
                obj.A_ref = neuron.A;
                fprintf('  [review window] resumed with the neuron numbers stored at stage %d.\n', stage);
            else
                fprintf(['  [review window] no stored neuron numbers match the checkpoint of stage %d; ' ...
                    'matching the footprints to the original review set instead.\n'], stage);
                obj.sync(neuron);
            end
        end

        function answer = ask(obj, key, varargin)
            % One questdlg: ask(key, question, title, btn1, btn2[, btn3], default).
            question = varargin{1};
            ttl = varargin{2};
            btns = varargin(3:end-1);
            req = struct('seq', obj.next_seq(), 'kind', 'ask', 'key', key, ...
                'title', ttl, 'text', question, 'default', varargin{end}, ...
                'token', obj.token);
            req.buttons = btns(:)';
            if obj.look_seq == req.seq
                % final_look exported the neuron set under this number: the
                % window shows it with the question.
                req.look = true;
                req.n = obj.look_n;
                req.n_review = obj.n_review;
            end
            obj.look_seq = 0;
            obj.write_request(req);
            fprintf('  [review window] question %d (%s): waiting for the answer...\n', req.seq, key);
            rep = obj.wait_reply(req.seq);
            if ~isfield(rep, 'choice') || ~any(strcmp(char(rep.choice), btns))
                error('ACORN:badReply', 'Reply %d does not name one of the buttons.', req.seq);
            end
            answer = char(rep.choice);
            fprintf('  [review window] answer: %s\n', answer);
        end

        function final_look(obj, neuron)
            % Called right before the 'Final Check' question.  The neuron set
            % at that point is what 'Save now' writes: nothing changes A, C,
            % C_raw or S between that answer and the save.  It comes out of an
            % update and, until now, was never shown.  Export it under the
            % number the question is about to get, so that the window can show
            % it with the question (read-only: the only thing that comes back
            % is the button that was clicked).
            % The reviewer has not gone through this set in a pass, so obj.sim
            % is left as it is: the pass that 'Delete neurons' opens shows the
            % same notice.  The sync below finds every footprint unchanged
            % (the script calls checkpoint, which syncs, after every update)
            % and so changes neither the ids nor the similarities.
            % An empty set is not exported, and an export that fails is a
            % warning: the question is then asked as before, without the set.
            obj.look_seq = 0;
            obj.look_n = 0;
            obj.sync(neuron);
            K = size(neuron.A, 2);
            if K == 0; return; end
            seq = obj.seq + 1;
            try
                obj.export_state(neuron, seq);
                obj.look_seq = seq;
                obj.look_n = K;
                fprintf('  [review window] final look: the %d neuron(s) that would be saved go with question %d.\n', ...
                    K, seq);
            catch err_look
                fprintf(2, ['  [review window] WARNING: the set for the final look was not ' ...
                    'exported (%s); the question is asked without it.\n'], err_look.message);
            end
        end

        function pass(obj, neuron, view)
            % One viewNeurons ('footprint') or viewNeuronsVideo ('video') call.
            obj.sync(neuron);
            K = size(neuron.A, 2);
            seq = obj.next_seq();
            obj.export_state(neuron, seq);
            req = struct('seq', seq, 'kind', 'pass', 'view', view, 'n', K, ...
                'n_review', obj.n_review, 'token', obj.token);
            obj.write_request(req);
            fprintf('  [review window] pass %d (%s, %d neurons): waiting for the reviewer...\n', ...
                seq, view, K);
            rep = obj.wait_reply(seq);
            del_ids = double(rep.del_ids(:));
            motion_ids = double(rep.motion_ids(:));
            if ~all(ismember(del_ids, obj.ids)) || ~all(ismember(motion_ids, del_ids))
                error('ACORN:badReply', ['Reply %d names a neuron that is not in this pass, ' ...
                    'or a motion delete that is not a delete.'], seq);
            end
            ind_del = ismember(obj.ids, del_ids)';
            ind_motion = ismember(obj.ids, motion_ids)';
            % Outlines the reviewer drew for a split or a trim: one pixel
            % column per outline, the splits in the order they were made.
            [split_cols, split_masks] = obj.read_masks(rep, 'split_ids', 'split_px', neuron, seq);
            [trim_cols, trim_masks] = obj.read_masks(rep, 'trim_ids', 'trim_px', neuron, seq);
            AcornReviewUI.apply_pass(neuron, ind_del, ind_motion, split_cols, split_masks, ...
                trim_cols, trim_masks);
            % A split adds its new neuron at the end of the set, with a new id.
            n_new = size(neuron.A, 2) + sum(ind_del) - K;
            new_ids = obj.next_id + (0:n_new-1)';
            obj.next_id = obj.next_id + n_new;
            gone = [ind_del(:); false(n_new, 1)];
            all_ids = [obj.ids(:); new_ids];
            obj.ids = all_ids(~gone);
            % The reviewer has gone through this set, with the similarities
            % exported above: from here on every neuron counts as seen.
            obj.sim = ones(numel(obj.ids), 1);
            obj.A_ref = neuron.A;
            fprintf('  [review window] pass %d applied: %d delete(s), %d of them motion', ...
                seq, sum(ind_del), sum(ind_motion));
            if ~isempty(split_cols) || ~isempty(trim_cols)
                fprintf('; %d split(s) -> %d new neuron(s), %d trim(s)', ...
                    numel(split_cols), n_new, numel(trim_cols));
            end
            fprintf('.\n');
            % An empty footprint never reaches an update.  A split and a trim
            % can together leave a column of neuron.A with nothing in it (a
            % split around everything the trim keeps; a split around nothing).
            % updateTemporal_endoscope skips a neuron whose squared norm is 0
            % (aa(k)==0), leaves its noise level at 0 and then divides by it;
            % the update that follows deletes every neuron.  So whatever the
            % reply said, such a column is removed here, with its id.  The
            % test below is that same condition.  When no column is empty,
            % nothing in this block changes neuron or the ids.
            ind_empty = full(sum(neuron.A.^2, 1)) == 0;
            if any(ind_empty)
                empty_ids = obj.ids(ind_empty);
                neuron.delete(ind_empty);
                obj.ids(ind_empty) = [];
                obj.sim(ind_empty) = [];
                obj.A_ref = neuron.A;
                fprintf(['  [review window] pass %d: %d neuron(s) left with an empty footprint ' ...
                    'by its split / trim, removed before any update: id %s.\n'], ...
                    seq, numel(empty_ids), mat2str(empty_ids(:)'));
            end
        end

        function [neuron_bk, ind_del] = merge(obj, neuron)
            % The manual merge step.  The window sends the groups the reviewer
            % made (the first id of a group is the survivor); they are merged
            % with the statements of cnmfe_manual_merge_merge_neurons.m and the
            % merged-away neurons deleted, as the FINISH button does.  Returns
            % what cnmfe_manual_merge leaves in the workspace: the set before
            % the merge and which of its columns were removed.  No groups
            % leaves the set as it is (FINISH pressed at once).
            K = size(neuron.A, 2);
            obj.sync(neuron);
            seq = obj.next_seq();
            obj.export_state(neuron, seq);
            req = struct('seq', seq, 'kind', 'merge', 'n', K, 'n_review', obj.n_review, ...
                'token', obj.token);
            obj.write_request(req);
            fprintf('  [review window] merge step %d (%d neurons): waiting for the reviewer...\n', ...
                seq, K);
            rep = obj.wait_reply(seq);
            groups = {};
            if isfield(rep, 'n_groups') && rep.n_groups > 0
                lens = double(rep.group_len(:));
                flat = double(rep.group_ids(:));
                if numel(lens) ~= rep.n_groups || sum(lens) ~= numel(flat) || any(lens < 2) ...
                        || numel(unique(flat)) ~= numel(flat) || ~all(ismember(flat, obj.ids))
                    error('ACORN:badReply', ['Reply %d: the merge groups do not fit this ' ...
                        'neuron set (an unknown neuron, a neuron in two groups, or a group ' ...
                        'of one).'], seq);
                end
                at = 0;
                for g = 1:numel(lens)
                    [~, cols] = ismember(flat(at+1:at+lens(g)), obj.ids);
                    groups{g} = cols(:); %#ok<AGROW>
                    at = at + lens(g);
                end
            end
            [neuron_bk, ind_del] = AcornReviewUI.apply_merge(neuron, groups);
            obj.ids(ind_del) = [];
            obj.sim(ind_del) = [];
            obj.A_ref = neuron.A;
            fprintf('  [review window] merge step %d applied: %d group(s), %d neuron(s) merged away.\n', ...
                seq, numel(groups), sum(ind_del));
        end

        function shelve(obj, file)
            % 'Start over': keep the discarded checkpoint instead of deleting it.
            dest = fullfile(obj.folder, sprintf('review_checkpoint_discarded_%s.mat', ...
                datestr(now, 'yyyymmdd_HHMMSS')));
            [ok, msg] = movefile(file, dest, 'f');
            if ~ok; error('ACORN:shelve', 'Could not move the checkpoint aside: %s', msg); end
            fprintf('  [review window] discarded checkpoint kept as %s\n', dest);
        end

        function done(obj, n_final, n_keep, n_motion)
            % The review is saved.  Tells the window; no reply is expected.
            req = struct('seq', obj.next_seq(), 'kind', 'done', 'n_final', n_final, ...
                'n_keep', n_keep, 'n_motion', n_motion, 'token', obj.token);
            obj.write_request(req);
        end
    end

    methods (Static)
        function apply_pass(neuron, ind_del, ind_motion, split_cols, split_masks, trim_cols, trim_masks)
            % What viewNeurons / viewNeuronsVideo do with a pass, in the order
            % they do it and with their statements (viewNeurons.m):
            %   's'  at once, inside the review loop: the part of the footprint
            %        inside the outline becomes a new neuron at the end of the
            %        set with a copy of the traces; the cell keeps the rest
            %   then, after the loop: snapshot the footprints tagged as motion,
            %   't'  keep each trimmed footprint inside its outline only,
            %        and delete.
            % ind_del and ind_motion are logical rows over the columns of
            % neuron.A as the pass started.  split_cols(s) is the column cut by
            % the s-th split and split_masks(:, s) its outline (logical, one
            % row per pixel); trim_cols / trim_masks likewise, one per trimmed
            % column.  A split copies viewNeurons' try / catch as well: there,
            % an error in the middle leaves the statements before it applied.
            global MOTION_DELETE_FP; %#ok<GVMIS>
            if nargin < 4; split_cols = []; split_masks = []; end
            if nargin < 6; trim_cols = []; trim_masks = []; end
            ind = 1:size(neuron.A, 2);
            for s = 1:numel(split_cols)
                m = split_cols(s);
                try
                    tmp_ind = split_masks(:, s);
                    tmpA = neuron.A(:, ind(m));
                    neuron.A(:, end+1) = tmpA.*tmp_ind(:);
                    neuron.C(end+1, :) = neuron.C(ind(m), :);
                    neuron.A(:, ind(m)) = tmpA.*(1-tmp_ind(:));
                    neuron.S(end+1, :) = neuron.S(ind(m), :);
                    neuron.C_raw(end+1, :) = neuron.C_raw(ind(m), :);
                    neuron.P.kernel_pars(end+1, :) = neuron.P.kernel_pars(ind(m), :);
                catch
                    fprintf('the neuron was not split\n');
                end
            end
            if any(ind_motion)
                MOTION_DELETE_FP = [MOTION_DELETE_FP, full(neuron.A(:, ind(ind_motion)))];
            end
            if ~isempty(trim_cols)
                neuron.A(:, ind(trim_cols)) = neuron.A(:, ind(trim_cols)).*trim_masks;
            end
            neuron.delete(ind(ind_del));
        end

        function [neuron_bk, ind_del] = apply_merge(neuron, groups)
            % What the merge figure does (cnmfe_manual_merge.m and its
            % callbacks): back the set up, merge each picked group with the
            % statements of cnmfe_manual_merge_merge_neurons.m, and on FINISH
            % delete the merged-away columns.  groups{g} lists the columns of
            % one group, the survivor first.  Every group is fitted to the
            % backup, as there, so the groups must not share a column.
            neuron_bk = neuron.copy();
            K = size(neuron.A, 2);
            ind_del = false(K, 1);
            for g = 1:numel(groups)
                IDs = groups{g}(:);
                active_pixel = (sum(neuron_bk.A(:,IDs), 2)>0);
                data = neuron_bk.A(active_pixel, IDs)*neuron_bk.C_raw(IDs, :);
                ci = neuron_bk.C_raw(IDs(1), :);
                for miter=1:10
                    ai = data*ci'/(ci*ci');
                    ci = ai'*data/(ai'*ai);
                end
                sn = GetSn(ci);
                neuron.A(active_pixel, IDs(1)) = ai*sn;
                neuron.C_raw(IDs(1), :) = ci/sn;
                neuron.S(IDs(1), :) = ci/sn;
                ind_del(IDs(2:end)) = true;
            end
            neuron.delete(ind_del);
        end

        function [new_ids, new_sim] = match_identical(S, ids)
            % Every current column (columns of S) has an identical previous one
            % (rows of S): one to one, best pairs first.
            [Kr, K] = size(S);
            new_ids = zeros(K, 1);
            new_sim = zeros(K, 1);
            used = false(Kr, 1);
            [vals, order] = sort(S(:), 'descend');
            for t = 1:numel(order)
                if vals(t) <= 1 - 1e-9; break; end
                [i, j] = ind2sub([Kr, K], order(t));
                if used(i) || new_ids(j) > 0; continue; end
                new_ids(j) = ids(i);
                new_sim(j) = vals(t);
                used(i) = true;
            end
        end

        function [new_ids, new_sim] = match_in_order(S, ids)
            % Order-preserving alignment of the current columns (columns of S)
            % to the previous ones (rows of S) with the largest summed
            % similarity.  When there are no more current columns than previous
            % ones, every current column gets an ancestor (an update never adds
            % a column); otherwise the surplus stays unmatched (id 0).
            [Kr, K] = size(S);
            new_ids = zeros(K, 1);
            new_sim = zeros(K, 1);
            must = K <= Kr;
            NEG = -1e9;
            F = zeros(Kr + 1, K + 1);
            B = zeros(Kr + 1, K + 1, 'uint8');
            if must; F(1, 2:end) = NEG; end
            for i = 1:Kr
                for j = 1:K
                    best = F(i, j + 1); b = 1;              % previous column i was removed
                    if ~must && F(i + 1, j) > best          % current column j has no ancestor
                        best = F(i + 1, j); b = 2;
                    end
                    if must || S(i, j) > 1e-9
                        m = F(i, j) + S(i, j);
                        if m >= best; best = m; b = 3; end  % i is the ancestor of j
                    end
                    F(i + 1, j + 1) = best;
                    B(i + 1, j + 1) = b;
                end
            end
            i = Kr; j = K;
            while i > 0 && j > 0
                switch B(i + 1, j + 1)
                    case 3
                        new_ids(j) = ids(i);
                        new_sim(j) = S(i, j);
                        i = i - 1; j = j - 1;
                    case 2
                        j = j - 1;
                    otherwise
                        i = i - 1;
                end
            end
        end

        function write_text(dest, txt)
            % Write to <dest>.tmp, then rename: a reader never sees half a file.
            tmp = [dest '.tmp'];
            fid = fopen(tmp, 'w');
            if fid < 0; error('ACORN:write', 'Cannot write %s', tmp); end
            fwrite(fid, txt);
            fclose(fid);
            [ok, msg] = movefile(tmp, dest, 'f');
            if ~ok; error('ACORN:write', 'Cannot move %s into place: %s', tmp, msg); end
        end

        function age = file_age(file, t_fallback)
            % Seconds since the file was written; since t_fallback when it is missing.
            listing = dir(file);
            if isempty(listing)
                age = (now - t_fallback) * 86400;
            else
                age = (now - listing(1).datenum) * 86400;
            end
        end
    end

    methods (Access = private)
        function seq = next_seq(obj)
            obj.check_abort();
            obj.seq = obj.seq + 1;
            seq = obj.seq;
        end

        function check_abort(obj)
            % abort.flag is how the window stops an engine that is not waiting
            % for a reply (agent/review_ui/engine.py, stop).
            flag = fullfile(obj.folder, 'abort.flag');
            if isfile(flag)
                movefile(flag, fullfile(obj.folder, sprintf('abort_%s.seen', ...
                    datestr(now, 'yyyymmdd_HHMMSS'))), 'f');
                error('ACORN:reviewAborted', ['The review window asked the engine to stop. ' ...
                    'The last checkpoint is on disk.']);
            end
        end

        function write_request(obj, req)
            AcornReviewUI.write_text(fullfile(obj.folder, sprintf('req_%04d.json', req.seq)), ...
                jsonencode(req));
        end

        function export_state(obj, neuron, seq)
            % The neuron set as plain arrays (a Sources2D object cannot be read
            % outside MATLAB).  -v7: readable by scipy, compressed.
            A = sparse(double(neuron.A)); %#ok<NASGU>
            C = single(full(neuron.C)); %#ok<NASGU>
            C_raw = single(full(neuron.C_raw)); %#ok<NASGU>
            S = single(full(neuron.S)); %#ok<NASGU>
            ids = obj.ids(:); %#ok<NASGU,PROP>
            sim = obj.sim(:); %#ok<NASGU,PROP>
            d1 = neuron.options.d1; %#ok<NASGU>
            d2 = neuron.options.d2; %#ok<NASGU>
            dest = fullfile(obj.folder, sprintf('state_%04d.mat', seq));
            tmp = [dest '.tmp'];
            save(tmp, 'A', 'C', 'C_raw', 'S', 'ids', 'sim', 'd1', 'd2', 'seq', '-v7');
            [ok, msg] = movefile(tmp, dest, 'f');
            if ~ok; error('ACORN:write', 'Cannot move %s into place: %s', tmp, msg); end
        end

        function [cols, masks] = read_masks(obj, rep, name_ids, name_px, neuron, seq)
            % Outlines of a pass reply: the columns they belong to and one
            % logical pixel column each.  Empty when the reply has none.
            cols = [];
            masks = [];
            if ~isfield(rep, name_ids) || isempty(rep.(name_ids))
                return;
            end
            ids = double(rep.(name_ids)(:));
            px = rep.(name_px);
            if ~all(ismember(ids, obj.ids)) || size(px, 1) ~= size(neuron.A, 1) ...
                    || size(px, 2) ~= numel(ids)
                error('ACORN:badReply', ['Reply %d: %s names a neuron that is not in this ' ...
                    'pass, or its outlines do not fit the frame.'], seq, name_ids);
            end
            [~, cols] = ismember(ids, obj.ids);
            cols = cols(:)';
            masks = full(px) ~= 0;
        end

        function heartbeat(obj)
            try
                AcornReviewUI.write_text(fullfile(obj.folder, 'engine_alive.txt'), ...
                    sprintf('%s seq %d\n', datestr(now, 'yyyy-mm-dd HH:MM:SS'), obj.seq));
            catch
            end
        end

        function rep = wait_reply(obj, seq)
            % Poll for rep_<seq>.mat.  While waiting: a heartbeat every second,
            % and a look at the window's own heartbeat -- with no window for
            % `grace` seconds the engine stops (its checkpoint stays on disk)
            % instead of holding the movie in memory for nobody.
            rep_file = fullfile(obj.folder, sprintf('rep_%04d.mat', seq));
            alive = fullfile(obj.folder, 'window_alive.txt');
            t_beat = tic;
            while ~isfile(rep_file)
                pause(obj.poll);
                obj.check_abort();
                if toc(t_beat) >= 1
                    t_beat = tic;
                    obj.heartbeat();
                    age = AcornReviewUI.file_age(alive, obj.t_start);
                    if age > obj.grace
                        error('ACORN:windowGone', ['No review window for %.0f s: stopping. ' ...
                            'The last checkpoint is on disk; start the window again to resume.'], age);
                    end
                end
            end
            rep = [];
            for attempt = 1:40
                try
                    rep = load(rep_file);
                    break;
                catch
                    pause(0.1);
                end
            end
            if isempty(rep)
                error('ACORN:badReply', 'Could not read %s', rep_file);
            end
            if isfield(rep, 'abort') && any(rep.abort(:) ~= 0)
                error('ACORN:reviewAborted', ['The review window asked the engine to stop. ' ...
                    'The last checkpoint is on disk.']);
            end
            if ~isfield(rep, 'seq') || rep.seq ~= seq
                error('ACORN:badReply', 'Reply file %s does not answer request %d.', rep_file, seq);
            end
        end
    end
end
