# nb15 update
Files: nb15_precision.ipynb, tests15.py (new), mdlib.py (changed: an environment switch MDLIB_FP32=1 runs the engine
in float32/complex64; default unchanged, float64; also contains nb14's order="seq:..."). Copy all three next to the other notebooks.
Results go to results/nb15 (custom/tracks.csv, custom/summary.csv, custom/precision.png). Send back that folder only.

The notebook starts a separate Python process for the float32 sweep (the precision is a global JAX setting), using the
same interpreter as the kernel; it needs tests15.py and mdlib.py in the notebook's folder. 1D ancilla only (two qubits):
expect minutes per K and well under a few hours in total; the fp64 long-path runs (K up to 56) are the slowest.
Predictions Y1-Y5 are fixed in the first cell; the smoke test seen before writing them (K=6 and K=22, 2000 steps) is described there.
