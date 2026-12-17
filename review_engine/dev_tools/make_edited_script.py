"""Build the review-window version of CNMFe_final_save.m WITHOUT touching the live
file: read <repo>/CNMFe_final_save.m, apply the guarded edits, write the result to
<out_root>/CNMFe_final_save.m and a unified diff to <diff_path>.
Usage: make_edited_script.py <repo> <out_root> <diff_path>"""
import difflib
import sys
from pathlib import Path

repo, out_root, diff_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
src = (repo / "CNMFe_final_save.m").read_text(encoding="utf-8", errors="replace")
s = src


def rep(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, (old[:70], n, count)
    s = s.replace(old, new)


# 1. the front-end switch, right after the session_dir check
rep("""           'run_final_review.m, or set session_dir manually before running this script.']);
end
""", """           'run_final_review.m, or set session_dir manually before running this script.']);
end

% Front end.  Run as before (the launcher in the session folder, or by hand) and
% every prompt and viewer below is MATLAB's own.  agent/review_gui.py runs this
% same script under matlab -batch with REVIEW_UI set: the prompts and viewers are
% then shown by the Python review window (review_engine/AcornReviewUI.m), while
% the step sequence, the updates, the checkpoints and the save stay here.
ui = [];
if exist('REVIEW_UI', 'var') && isequal(REVIEW_UI, true)
    addpath(fullfile(repo_root, 'review_engine'));
    ui = AcornReviewUI(session_dir, REVIEW_UI_TOKEN);
end
""")

# 2. the eleven questions: questdlg -> review_ask(ui, key, <same arguments>)
rep("    answer_existing = questdlg( ...", "    answer_existing = review_ask(ui, 'existing_review', ...")
rep("        choice = questdlg( ...", "        choice = review_ask(ui, 'resume', ...")
rep("    answer_update = questdlg( ...", "    answer_update = review_ask(ui, 'intermediate_update', ...")
rep("    answer_merge1 = questdlg('Do you want to run manual merge before video inspection?', ...",
    "    answer_merge1 = review_ask(ui, 'pre_video_merge', 'Do you want to run manual merge before video inspection?', ...")
rep("        answer_video = questdlg('Do you want to do another pass through the video?', ...",
    "        answer_video = review_ask(ui, 'another_video_pass', 'Do you want to do another pass through the video?', ...")
rep("    answer = questdlg('Do you want to run manual merge (for split cells)?', ...",
    "    answer = review_ask(ui, 'manual_merge', 'Do you want to run manual merge (for split cells)?', ...")
# (the set the 'Final Check' question is about goes to the window with it: what
#  'Save now' writes comes out of an update and was never shown before)
rep("    answer_final = questdlg( ...",
    "    if ~isempty(ui); ui.final_look(neuron); end   % the window shows the set 'Save now' would save\n"
    "    answer_final = review_ask(ui, 'final_check', ...")
# the two "video on the updated set?" questions and their "another pass?" follow-ups
old_vid = "        answer_vid = questdlg('Run video inspection on updated set?', ..."
# the deeper-indented one (after a merge) first: the other is a substring of it
rep("    " + old_vid,
    "            answer_vid = review_ask(ui, 'video_after_merge', 'Run video inspection on updated set?', ...")
rep(old_vid, "        answer_vid = review_ask(ui, 'video_after_delete', 'Run video inspection on updated set?', ...")
old_again = "ans_vid2 = questdlg('Another video pass?', 'Video Review', ..."
i1 = s.index(old_again)
i2 = s.index(old_again, i1 + 1)
assert s.count(old_again) == 2
s = (s[:i1] + "ans_vid2 = review_ask(ui, 'another_video_pass_after_delete', 'Another video pass?', 'Video Review', ..."
     + s[i1 + len(old_again):i2]
     + "ans_vid2 = review_ask(ui, 'another_video_pass_after_merge', 'Another video pass?', 'Video Review', ..."
     + s[i2 + len(old_again):])
assert "questdlg(" not in s.replace("questdlg(varargin{:})", ""), "a questdlg call is left"

# 3. the ids start from the review set as loaded
rep("""N_review       = size(A_review_init, 2);
""", """N_review       = size(A_review_init, 2);
if ~isempty(ui); ui.begin(neuron); end   % neuron ids 1..N_review, in this order
""")

# 4. 'Start over': the window path keeps the discarded checkpoint
rep("""        if strcmp(choice, 'Start over')
            delete(checkpoint_file);
""", """        if strcmp(choice, 'Start over')
            if isempty(ui)
                delete(checkpoint_file);
            else
                ui.shelve(checkpoint_file);   % moved under .review_ui/, not deleted
            end
""")

# 5. one movie copy less on the window path
rep("""    bg_neuron_ratio = 1.5;
    cnmfe_update_BG;
end
""", """    bg_neuron_ratio = 1.5;
    cnmfe_update_BG;
end

% Window path only: drop Ybg now.  Nothing below reads it -- its one later use is
% the re-centring just before the save, whose result is never used -- and it is a
% full double copy of the movie held for the whole review.
if ~isempty(ui); clear Ybg; end
""")
rep("""b0 = mean(Y,2) - neuron.A*mean(neuron.C,2);
Ybg = bsxfun(@plus, Ybg, b0 - mean(Ybg, 2));
""", """if isempty(ui)   % on the window path Ybg was cleared after the background step
    b0 = mean(Y,2) - neuron.A*mean(neuron.C,2);
    Ybg = bsxfun(@plus, Ybg, b0 - mean(Ybg, 2));
end
""")

# 6. the five interactive viewer calls (the PNG pass at the end is left alone)
rep("    neuron.viewNeurons([], neuron.C_raw);\n\n    n_after_step1",
    "    review_pass(ui, neuron, 'footprint');\n\n    n_after_step1")
rep("        neuron.viewNeurons([], neuron.C_raw);\n        fprintf('Neurons remaining after deletion",
    "        review_pass(ui, neuron, 'footprint');\n        fprintf('Neurons remaining after deletion")
rep("neuron.viewNeuronsVideo([], neuron.C_raw); n_video_passes = n_video_passes + 1;",
    "review_pass(ui, neuron, 'video'); n_video_passes = n_video_passes + 1;", count=3)

# 7. the three merge sites
# (the deepest-indented site first: the edits below create text that would match it)
rep("""        cnmfe_manual_merge;
        waitfor(fig_merge);
""", """        if isempty(ui)
            cnmfe_manual_merge;
            waitfor(fig_merge);
        else
            [neuron_bk, ind_del] = ui.merge(neuron);
        end
""")
rep("""    cnmfe_manual_merge;
    waitfor(fig_merge);
    % Log merge decisions for pairwise merge classifier training
    if exist('ind_del', 'var') && any(ind_del)
        merge_log_file = fullfile(session_dir, sprintf('merge_log_%s.mat', datestr(now, 'HHMMSS')));
        save(merge_log_file, 'neuron_bk', 'ind_del'); n_merge_logs = n_merge_logs + 1;
        fprintf('Merge log saved: %d neurons merged (%s)\\n', sum(ind_del), merge_log_file);
        % Re-estimate""", """    if isempty(ui)
        cnmfe_manual_merge;
        waitfor(fig_merge);
    else
        [neuron_bk, ind_del] = ui.merge(neuron);
    end
    % Log merge decisions for pairwise merge classifier training
    if exist('ind_del', 'var') && any(ind_del)
        merge_log_file = fullfile(session_dir, sprintf('merge_log_%s.mat', datestr(now, 'HHMMSS')));
        save(merge_log_file, 'neuron_bk', 'ind_del'); n_merge_logs = n_merge_logs + 1;
        fprintf('Merge log saved: %d neurons merged (%s)\\n', sum(ind_del), merge_log_file);
        % Re-estimate""")
rep("""    cnmfe_manual_merge;
    waitfor(fig_merge);   % block until FINISH button closes the figure
""", """    if isempty(ui)
        cnmfe_manual_merge;
        waitfor(fig_merge);   % block until FINISH button closes the figure
    else
        [neuron_bk, ind_del] = ui.merge(neuron);
    end
""")
assert s.count("cnmfe_manual_merge;") == 3 and s.count("ui.merge(neuron)") == 3

# 8. the record says which front end was used; the window is told when it is over
rep("""review_meta.rereview           = double(isfile(fullfile(session_dir, 'REREVIEW_SESSION.txt')));
""", """review_meta.rereview           = double(isfile(fullfile(session_dir, 'REREVIEW_SESSION.txt')));
if ~isempty(ui); review_meta.ui = 'python'; end
""")
rep("""fprintf('You can now close MATLAB or process the next session.\\n');
""", """fprintf('You can now close MATLAB or process the next session.\\n');
if ~isempty(ui); ui.done(number_of_cells, review_meta.n_keep, review_meta.n_motion_tags); end
""")

# 8b. the neuron numbers shown in the window are stored with every checkpoint and
#     taken back on a resume
import re
lines = s.split("\n")
n_ck = 0
for i, line in enumerate(lines):
    m = re.match(r"^(\s*)save_review_checkpoint\(session_dir, review_fingerprint, (\d)\);\s*$", line)
    if m:
        lines[i] = line + "\n" + m.group(1) + f"if ~isempty(ui); ui.checkpoint(neuron, {m.group(2)}); end"
        n_ck += 1
assert n_ck == 7, n_ck      # stages 1 to 7, one call each
s = "\n".join(lines)
rep("""    MOTION_DELETE_FP = ck.motion_delete_fp;
    clear ck;
""", """    MOTION_DELETE_FP = ck.motion_delete_fp;
    clear ck;
    if ~isempty(ui); ui.resume(neuron, resume_stage); end
""")

# 9. the two wrappers
rep("""% -----------------------------------------------------------------------
% Local functions
% -----------------------------------------------------------------------
""", """% -----------------------------------------------------------------------
% Local functions
% -----------------------------------------------------------------------

function answer = review_ask(ui, key, varargin)
% One question to the reviewer.  varargin is exactly what questdlg takes.  With
% no review window (ui empty) it IS questdlg; with one, the same text and
% buttons appear as a card in the window.  key names the call site for the window.
    if isempty(ui)
        answer = questdlg(varargin{:});
    else
        answer = ui.ask(key, varargin{:});
    end
end

function review_pass(ui, neuron, kind)
% One pass over the neurons: the MATLAB viewer (ui empty), or the review window.
% kind is 'footprint' (viewNeurons) or 'video' (viewNeuronsVideo).
    if ~isempty(ui)
        ui.pass(neuron, kind);
    elseif strcmp(kind, 'video')
        neuron.viewNeuronsVideo([], neuron.C_raw);
    else
        neuron.viewNeurons([], neuron.C_raw);
    end
end
""")

assert s.count("neuron.viewNeurons([], neuron.C_raw") == 2          # the PNG pass + the wrapper
assert s.count("neuron.viewNeuronsVideo([], neuron.C_raw)") == 1    # the wrapper
assert all(ord(c) < 128 for line in s.splitlines() for c in line
           if line not in src.splitlines()), "a new line is not ASCII"
out_root.mkdir(parents=True, exist_ok=True)
(out_root / "CNMFe_final_save.m").write_text(s, encoding="utf-8", newline="")
diff = list(difflib.unified_diff(src.splitlines(), s.splitlines(), "a/CNMFe_final_save.m",
                                 "b/CNMFe_final_save.m", lineterm="", n=3))
diff_path.write_text("\n".join(diff) + "\n", encoding="utf-8", newline="")
added = sum(1 for d in diff if d.startswith("+") and not d.startswith("+++"))
removed = sum(1 for d in diff if d.startswith("-") and not d.startswith("---"))
print(f"edited script: {len(src.splitlines())} -> {len(s.splitlines())} lines; diff +{added} -{removed}")
