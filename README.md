# nb17 · exact certificates

Put `certify.py` and `rankth.py` next to `mdlib.py` (rankth.py is unchanged from last time) and run `nb17_certify.ipynb` from the same folder as the other notebooks.
It reads `results/nb14/custom/where_lost.csv` and writes to `results/nb17/` (epsilon.csv, large.csv, nb14A_certified.csv).
Section 2 (N = 16, 4D) takes minutes per case and is resumable: rows are written as they finish.
Pure numpy (int64), no JAX.
