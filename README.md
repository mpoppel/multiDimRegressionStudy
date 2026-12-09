# Multi-dimensional regression: exploration

1. `nb0_checks.ipynb`: run once per machine (3 min). Every line should say `ok`.
2. `nb1_explore.ipynb`: one axis at a time, sections A to O. Interrupt and resume freely.
3. `nb2_random.ipynb`: random combinations of all axes, for an overnight run.
4. `nb3_look.ipynb`: all plots and tables. Can be used while the others run.

`mdlib.py` is the engine (pure JAX, float64), `mdplots.py` the plots, `results/` one json per cell. Keep all files in one folder.
Needs jax, numpy, pandas, scipy, matplotlib. Tested with jax 0.12.1 on CPU; not tested on a GPU.

If you change how `mdlib.py` computes something, raise `VERSION`, so that old results are ignored.

T=6 with d=3 and K=2 with d=3 are the same circuit. They are stored as two cells, so do not count them as independent.
5. `nb4_one_qubit.ipynb`: one qubit, theory (Pérez-Salinas) against training. Uses `construct.py`.
6. `nb5_placement.ipynb`: gate placement after Oh et al. 2026. Uses `place.py` and `oh_rank.py`.
7. `nb6_matched.ipynb`: circuit-generated targets of equal complexity. Uses `match.py`, `cross.py` and the cache folder `targets/`.
8. `nb7_separate.ipynb`: tests that separate the causes (representable? order vs. rank, interference, spectral bias). Uses `tests7.py`; caches in `results_t7/`.
