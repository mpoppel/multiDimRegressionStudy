# nb20 · Real data: layout × order × start

## Files
- `nb20_realdata.ipynb`: the notebook.
- `tests20.py`: new helpers (data loading, Fourier ridge with power shares, training curves).
- Uses `mdlib.py` and `tests19.py` from nb19 unchanged.

## Running
- **Downloads:** needs internet once. California housing comes through `sklearn.datasets.fetch_california_housing`, kin8nm through `fetch_openml(name="kin8nm", version=1)`. Both are cached in the sklearn data folder.
- **Results:** go to `results/nb20` (`results/nb20/custom`). Send back that folder; it is small.
- **Subsets:** `DATASETS` and `SIZES` in the second cell select a subset. Runs are cached, so the notebook can be stopped and resumed.

## Cost
- About 6–9 h on a CPU like the nb19 runs: 40 configurations × 5 seeds × 5000 steps on 1500 points.
- d = 3 is the slowest size, because the shared-qubit circuit has 3317 parameters.

## Notes
- **Overfitting:** with 1500 training points some combinations may overfit late in training. The table therefore reports the final test R² (used by the predictions) and the best test R² along the run.
- **Smoke test here:** a synthetic stand-in dataset (`load_data("stub", …)`), 2 seeds, 500 steps. It checked the code paths only and says nothing about the real data.
