# nb14 update
Files: nb14_closing.ipynb, tests14.py (new), mdlib.py (changed: one new branch, order="seq:..." for explicit encoding
orders; nothing else changed, earlier cells keep their ids and cached results). Copy all three next to the other notebooks.
Results go to results/nb14 (tables, tracks and trap_tracks.png under results/nb14/custom). Send back that folder only.

Order by cost:
- A, where the rank is lost (no training): minutes; 3D ancilla2 K=4 (819 parameters, 729 coefficients) is the largest.
- D, matched pairs: 5 pairs x 2 targets x 10 seeds x 5000 steps; (3,3) is the slowest.
- B, cp3 trap per corner pair: 5 tracks x 20 seeds x 10k steps, private fractions every 250 steps. A few hours.
- C, shot noise: 6 circuits x 7-8 budgets x 6 seeds x 10k steps, with a forward-mode Jacobian at every step.
  The longest part; 2D ancilla2 K=6 dominates. If time is short, drop it from CC.
Predictions are fixed in the first cell. Section A's predictions were rewritten after a smoke test (stated there);
a further smoke test at 2D ancilla K=3, which is not in the notebook, matched the rewritten V1/V2 in 7 of 7 orders.
