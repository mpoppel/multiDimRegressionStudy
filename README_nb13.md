# nb13 update
Copy nb13_threshold_bands_rank.ipynb next to the other notebooks (uses mdlib.py and tests9.py as they are; no engine changes).
Results go to results/nb13 (tables, tracks and three PNGs under results/nb13/custom). Send back that folder only.

Order by cost (cells run top to bottom in this order):
- D, 4D rank table (no training): minutes; the 8-qubit lean circuits at E=2 are the slowest.
- C, rank vs K in 2D/3D (no training): up to about an hour; 3D ancilla3 at K=4 (3315 parameters) is the largest.
- B, band learning order: 12 tracks x 6 seeds x 5000 steps.
- A, threshold test: 17 circuits x 10 seeds x 20k steps; 2D perfeat_anc and ancilla2 at K=8 dominate.
Tables in D and C are cached as CSV: delete results/nb13/custom/<name>.csv to recompute.

Predictions S1-S5 are fixed in the first cell. Note: the smoke test here (shrunken sizes) already showed the
E=1 part of S5 (ancilla2 and perfeat with universal blocks full rank at d=4, E=1) and, in 3D at K=1-2, that
plain ancilla falls 18 short of its bound with the bound's slope (a first sign for S4). Everything else is untested.
