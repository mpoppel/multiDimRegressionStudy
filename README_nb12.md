# nb12 update
Copy nb12_calibration.ipynb next to the other notebooks (needs mdlib.py and tests9.py as they are; no engine changes).
Results go to results/nb12 (B also writes results/nb12/symmetry.csv). Send back that folder only.
- B (symmetry, no training): a few minutes on a laptop. Run first.
- A (training, 15 circuits x 2 targets x 10 seeds x 5000 steps, learning-rate sweep): the (3,3) cells dominate,
  above all ancilla3 with universal blocks (2550 parameters, 343 coefficients). If time is short, drop the last two A entries.
Predictions R1-R4 are fixed in the first cell.
