# nb18 · Escape time and precision, with the start corner under control

## Files
- `nb18_escape_precision.ipynb`: the notebook
- `tests18.py`: new helpers, also the float32 worker. The notebook starts it in a subprocess with `MDLIB_FP32=1`.
- `mdlib.py`, `tests9.py`, `tests16.py`: unchanged; use the copies you already have.

## Running
- Put the notebook and `tests18.py` next to `mdlib.py`, then run all cells.
- Results are written to `results/nb18/`; per-run caches go to `results/nb18/custom/`. Send back only the `results/nb18` folder.
- Every run is cached. If you interrupt the notebook and run it again, it resumes where it stopped. The float32 process skips jobs that have already finished.

## Cost
Rough estimate for a CPU like the ones used for nb16:

| Part | Content | Time |
|---|---|---|
| A1 | 13 pools × 1000 Haar starts, no training | minutes |
| A2 | 4 K × 30 runs, budget 3·10⁵ steps (early stop once every run has learned) | ~2–3 h |
| B1 | float64: 2 K × 16 runs; float32: the same runs plus 2 × 6 short fine-lag runs | ~2–4 h |
| B2 | float64 re-evaluation at each float32 checkpoint | minutes |

## Outputs (in `results/nb18/custom/`)
- `a1_start_corners.csv`
- `a2_escape_times.csv`
- `a2_fits.csv`
- `b1_matched.csv`
- `b2_mechanism.csv`
- `b2_lags.csv`
- `nb18.png`

The predictions S1–S3 and P1–P4 are fixed in the first cell. The last cell is a blank space for the outcome.
