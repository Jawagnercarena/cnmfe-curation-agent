# The final look before "Save now": what was built and how it was checked (2026-12-15)

Open step 2 of `docs/REVIEW_WINDOW.md`. Read that page first; this is the record
of the check, with its logs in `logs/`.

## What changed

- `review_engine/AcornReviewUI.m`: new method `final_look`, and `ask` attaches
  `look`, `n`, `n_review` to the question that follows it.
- `review_engine/dev_tools/make_edited_script.py`: one more line in the script
  edit, before the "Final Check" question
  (`if ~isempty(ui); ui.final_look(neuron); end`). The tracked diff
  `review_engine/CNMFe_final_save_review_ui.diff` is the tool's new output.
  The live `CNMFe_final_save.m` is untouched (`DB2039FD8BC2816E`).
- `agent/review_ui/review_app.py`: the set is loaded behind the "Final Check"
  card; the card gets a note and a button "Look at them first"; mode `look`.
- `agent/review_ui/fake_engine.py`, `protocol.py` (text only): the same on the
  stand-in side.
- Tests: `agent/test_review_ui_window.py` (+17 checks), `test_review_ui_protocol.py` (+2).
- New tools: `review_engine/dev_tools/look_vs_saved.m`, `spec_look.json`.

SHA-256, first 16: edited script `B1D4A1C7CAB91C34` (before `2A028EF6DBEE59E7`),
diff `BD0D9CECB715A611` (before `D920CB934236C898`), class `AF24613C58FD31F0`
(before `8DD1A4D002B095E3`).

## Real MATLAB (R2023b), one run at a time

Session: the non-square mini session of the red team (160 x 224 px, 2,000
frames, 34 candidates), copied from `...\s\011395758387\scratchpad\rt\sessions\mini_ns`.
Each run works on a fresh copy. Engine copies built in scratch: `engine_old`
from commit `dc67071` (it reproduces the three hashes above marked "before"),
`engine_new` from the working tree.

| Run | Engine | Driver | Spec | Result |
|---|---|---|---|---|
| `n1_window` | new | scripted reviewer (`rt_run.py window`) | `spec_ns_vieworder.json` | 31 final neurons, 76 s |
| `n2_gui` | new | the real window, hidden, on autopilot | `spec_ns_vieworder.json` | 31 final neurons, 76 s |
| `o3_window_old` | old | scripted reviewer | `spec_look.json` | 27 final neurons, 68 s |
| `n4_gui_new` | new | the real window, hidden, on autopilot | `spec_look.json` | 27 final neurons, 75 s |

Comparisons (`compare_runs.m`; logs `compare_n1.log`, `compare_n2.log`, `compare_n4.log`):

- `n1_window` and `n2_gui` against the reference run `ns_window_vo` of
  2026-12-13: A, C, C_raw, S, C_df differ by 0; labels and motion deletes equal;
  A.txt, C.txt, C_raw.txt, S.txt, C_df.txt, Cnn.txt byte-identical.
- `n4_gui_new` against `o3_window_old`: the same, all equal.
- In all three, 16 of 17 properties of `neuron.mat` compare equal; the one that
  does not is `kernel`, a function handle, as in every earlier comparison.

The look itself (`look_vs_saved.m`, same logs): in `n1_window`, `n2_gui` and
`n4_gui_new` the set sent with the last "Final Check" question equals the saved
set: A, C, C_raw, S and `spatial_footprints.mat` all equal.

`spec_look.json` asks "Final Check" three times (delete, then an empty merge
step, then save, with "Video Check" skipped). The window's report
(`logs/n4_gui_new.report.txt`) shows the three looks: 29 neurons with 6 changed
cells, then 27 with 1, then 27 with 1. The one in the last two is #18, at
similarity 0.37, "it now looks like #6, which you deleted in the footprint
pass (footprint match 0.83)" (`logs/n4_gui_new.window_*.log`). The old engine
sends no look and writes no state file for a question.

No MATLAB process was left behind by any run.

## Tests

`agent/test_review_ui_*.py` on 2026-12-15 with the final code, under `valence`
and under `ACORN`: 18 / 53 / 97 / 89 / 157 / 48 / 24 checks, all pass.

`mutants_look.py`: eleven copies of the window package, each with one property
of the final look taken out. Ten were caught on the first run
(`logs/mutants_look_run1.out`). The eleventh, "always opens on the first cell",
passed: in the test the changed cell happened to be the first one. The test
was changed so that it is the second, and the mutant is caught since. Mutant 2
("a look can be marked") is caught by a crash of the test, not by a FAIL line.

## Not checked

- A person at the window. The card with its note and fourth button, and the
  look, were driven in a hidden window only. How they look on screen is for the
  second real pass (open step 3).
- Full size. The export is the one a pass makes; its time and size at 512 x 512
  and 15,506 frames were not measured for a question.
- A resume in the middle of the final loop, with real MATLAB.

## To run it again

    set RT_SCRATCH=<scratch>          (with <scratch>\sessions\mini_ns)
    <PYTHON_EXE> agent\eval\review_ui_redteam_2026-12\rt_run.py window <run> <engine copy> <spec> --session <scratch>\sessions\mini_ns
    <PYTHON_EXE> agent\review_gui.py review <copy of the session> --engine-root <engine copy> --pool 4 --no-field-scan --autopilot <spec> --report <file>
    matlab -batch "addpath('<repo>/review_engine/dev_tools'); compare_runs('<a>', '<b>', '<engine copy>', '<label>'); look_vs_saved('<b>', '<engine copy>'); exit(0);"

The scratch folder of this check was `%TEMP%\claude\s\062987124142\scratchpad\fl`
(gone after a reboot or a temp clean-up).
