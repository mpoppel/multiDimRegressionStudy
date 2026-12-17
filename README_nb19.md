# nb19 · The trade-off: layout × order × start, at long corner paths

## Files
- `nb19_tradeoff.ipynb`: the notebook. It replaces `nb19_rank_weight.ipynb`; don't run the old one.
- `tests19.py`: helpers
  - corner-escape tracker with per-pair error and early stop;
  - start corners;
  - switch-bound check;
  - ranks and box ranks.
- `mdlib.py`: **changed**. It adds one layout, `perfeat_anc1` (one encoded qubit per feature plus one ancilla), so that per-feature layouts can use universal blocks, and hence near-identity starts, in 3D. No existing cell ID changes, so your earlier caches stay valid. Replace your copy.
- `tests9.py`, `tests16.py`: unchanged; use your copies.

## Running
- Put the notebook, `tests19.py` and the new `mdlib.py` next to each other, then run all cells.
- Results go to `results/nb19` (corner tracks, switch bounds and tables in `results/nb19/custom`). Send back that folder. Nothing logs parameter vectors, so it should stay small.
- `PARTS` in the second cell selects parts:

  | Part | Content | Default |
  |---|---|---|
  | T | trade-off, 2D path 16 and 3D path 12 | on |
  | T4 | 4D | on |
  | CP | corner-pair competition, 3D | on |
  | A2 | over-covering in training | on |
  | A | missing-share sweep | off |

- Real data (California etc.) is no longer in nb19; it comes in a separate notebook once nb19 says which comparison matters.

## Cost (rough, CPU as for nb14)

| Part | Time |
|---|---|
| T | ~4–5 h |
| T4 | ~2–3 h |
| CP | ~2 h |
| A2 | ~2–3 h |

- Runs stop early once every seed has learned.
- Cells whose mixed corner is never learned run the full budget, which is most of the time.
- Everything is cached, so you can stop and resume.

## Smoke test (here)
- **Code paths:** the whole notebook ran with 2 seeds and 1000 steps. The switch bound held in all 144 cases.
- **What it showed** (indicative only; it led to the revision of T5 and Q2 and the new T7 described in the notebook):
  - With blocked order, the near-identity mixed corner was learned within 500 steps in 2D, 3D and 4D, even from 10⁻¹⁰.
  - With alternating order it was not learned within 1000 steps.
