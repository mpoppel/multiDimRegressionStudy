# nb16 update
Files: nb16_escape_time.ipynb, tests16.py (new). mdlib.py and tests9.py as in nb15 (no changes).
Results go to results/nb16 (custom/escape_times.csv, km_medians.csv, scaling_fits.csv, escape_time.png). Send back that folder only
(the per-run json files hold only scalar histories and stay small).

Cost: about 1-3 ms per Adam step for 4 seeds on a laptop CPU (two qubits); runs stop early once every seed has learned.
The Haar runs at K = 26-34 use the full 3e5 steps and dominate; a few hours in total. Every (circuit, start, learning rate)
is cached as it finishes, so the notebook can be interrupted and resumed. The cell prints one line per finished run.
Predictions Z1-Z6 are fixed in the first cell, with the smoke test seen before writing them.
