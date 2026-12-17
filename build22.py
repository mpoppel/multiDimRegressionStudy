exec(open('build.py').read().split('nb("nb0_checks')[0])
nb("nb22_underfunded_tier1.ipynb",[("m","""
# NB22 · Tier 1: does a theoretically underfunded Fourier model fit real data as well as the fully equipped one?

**Claim to test.** Full control of the frequency box {−E…E}^d costs (2E+1)^d real coefficients (and a re-uploading circuit pays a further overhead to reach full rank, and the corners get harder to reach). We claim this does not matter for real regression data: models that control only a small, structured part of the box fit held-out data as well as the full box.

**No circuit here.** This tier uses Fourier ridge regression, which reaches any coefficient set exactly, so it measures what the *data* need, separately from what a circuit can reach. Tier 2 (circuits) runs only on datasets chosen from these results.

**Suite.** OpenML-CTR23 (curated tabular regression, 35 tasks), taken whole. The next cell fetches the task list once and stores it as `suite.json` (this pins the suite); it stops if the suite's name does not contain "CTR23".

**Rules (fixed before any run).**
- Numeric features only; features with > 10 % missing values or fewer than 3 distinct values are dropped; then rows with missing values.
- Per split: at most 3000 training and 3000 test rows (70/30 for smaller data); 3 random splits.
- Top-d features by mutual information on the training rows, quantile-mapped to [−π/2, π/2]; target standardised.
- Sizes (d, E): (2, 6), (3, 4), (4, 2) as in nb19–nb21 (box set by the rank budget), and (5, 1), (6, 1) (box at the lowest frequency).
- Fourier ridge, penalty by 5-fold cross-validation on the training rows, on these nested sets of the box:
  *box* (everything); *total degree* |w|₁ ≤ T; *order* ≤ m (at most m features interact); *hyperbolic cross* ∏(1+|w_j|) ≤ N (the corners enter last).
- **Coefficient fraction needed**: the smallest fraction of the box's coefficients at which a family's test R² is within 0.01 of the box's.
- Gradient boosting on the same features as context only (not the bar to beat).

**Predictions** (fixed 16 Dec 2026, before the runs; cells = dataset × size, values = median over the 3 splits):
- **U1** At the rank-budget sizes (2,6), (3,4), (4,2), the hyperbolic cross needs at most 10 % of the box's coefficients in at least 80 % of cells.
- **U2** In at least 95 % of all cells, the best underfunded set (any family, fraction < 1) reaches the box's test R² minus 0.01.
- **U3** The corner-region gain (box minus box without all |w_j| ≥ E/2) is at most 0.01 in at least 90 % of cells, and the cells where U1 fails are among those with the largest corner-region gains.

**Records for rules of thumb** (no prediction attached; this is to estimate rules, `rules.csv`). Every cell is fitted at three nested training sizes (300, 1000, 3000 rows; the test rows stay fixed), and for each the notebook stores:
- what a rule would have to predict: the model size at which held-out R² peaks (`n_opt`, coefficients), the fewest coefficients within 0.005 / 0.01 / 0.02 of that peak (`n_need_*`), and the smallest total degree, interaction order and hyperbolic level that get there (`T_need`, `m_need`, `N_need`);
- what a rule could use: training size, a noise proxy (1 − the best test R² of gradient boosting, k-nearest neighbours and the Fourier sets), the additive share and an R²-weighted interaction order (`mean_order`), the total degree reaching 50 % / 90 % of the peak (`T50`, `T90`), each feature's own bandwidth (smallest 1D degree reaching 95 % of its 1D fit, on the training rows only), mutual information, d and E.

The last section fits log(`n_opt`) and log(`n_need_0.01`) on these with a cluster bootstrap over datasets, and checks two candidate rules from the literature: `n_opt` against √n·log n (the random-feature count that suffices for kernel ridge regression in the basic setting, Rudi & Rosasco 2017), and the share of cells where interaction order ≤ 2 suffices.

**Caveat to keep in view.** A smaller set can beat the box because it has fewer coefficients to estimate (less variance), not only because the data need no more. Both matter for the paper's claim (*the corners are not needed*), but they must be reported apart: the train R² of each set is stored alongside.

Results go to `results/nb22/custom` (`suite.json`, `cells.jsonl`, `descriptors.jsonl`, `failures.txt`, `rules.csv`, summaries and figures); send back that folder. Cost: about 1–2 h on a CPU plus downloads; no GPU needed. The loop resumes where it stopped."""),
("c",'''
%matplotlib inline
import json, time, pathlib, traceback, numpy as np, pandas as pd, matplotlib.pyplot as plt
import importlib, tests22 as T; importlib.reload(T)
OUT = pathlib.Path("results/nb22/custom"); OUT.mkdir(parents=True, exist_ok=True)
SUITE_ID = 353                                    # OpenML-CTR23
SIZES = [(2, 6), (3, 4), (4, 2), (5, 1), (6, 1)]
RANK_SIZES = [(2, 6), (3, 4), (4, 2)]
SPLITS = (0, 1, 2)
MAN = T.suite_manifest(SUITE_ID, OUT/"suite.json")
print(MAN["name"], "|", len(MAN["tasks"]), "tasks | fetched", MAN["fetched"])
assert "CTR23" in (MAN["name"] or ""), "suite name does not mention CTR23: check SUITE_ID before running"
pd.DataFrame(MAN["tasks"])'''),
("m","""## Run (resumable)"""),
("c",'''
CELLS, DESC = OUT/"cells.jsonl", OUT/"descriptors.jsonl"
N_TRAINS = (300, 1000, 3000)
done = set()
if DESC.exists():
    for l in open(DESC): r = json.loads(l); done.add((r["dataset"], r["d"], r["E"], r["split"]))
if (OUT/"skipped.jsonl").exists():
    for l in open(OUT/"skipped.jsonl"): r = json.loads(l); done.add((r["dataset"], r["d"], r["E"], r["split"]))
for task in MAN["tasks"]:
    name = task["name"]
    if all((name, d, E, s) in done for d, E in SIZES for s in SPLITS): continue
    try:
        X, y = T.load_frame(task)
    except Exception as e:
        open(OUT/"failures.txt", "a").write(f"{name}: load failed: {e!r}\\n"); print(name, "load failed", e); continue
    for d, E in SIZES:
        for s in SPLITS:
            if (name, d, E, s) in done: continue
            try:
                rows, desc = T.run_cell(name, X, y, d, E, s, n_trains=N_TRAINS)
            except Exception as e:
                open(OUT/"failures.txt", "a").write(f"{name} d={d} E={E} split={s}: {e!r}\\n"); print(name, d, E, s, "failed", e); continue
            if desc is None:
                open(OUT/"skipped.jsonl", "a").write(json.dumps(dict(dataset=name, d=d, E=E, split=s)) + "\\n")
                print(f"{name[:28]:28s} d={d}: fewer than {d} usable features, skipped", flush=True); continue
            with open(CELLS, "a") as f:
                for r in rows: f.write(json.dumps(r) + "\\n")
            with open(DESC, "a") as f: f.write(json.dumps(desc) + "\\n")
            b = [r for r in rows if r["family"] == "box"][-1]
            print(f"{name[:28]:28s} d={d} E={E} split={s}: box R2 {b['r2_test']:.3f} (n={b['n_train']})  gbm {desc.get('gbm_r2', float('nan')):.3f}  ({desc['seconds']:.1f}s)", flush=True)'''),
("m","""## Coefficient fraction needed, and the predictions"""),
("c",'''
R_all = pd.DataFrame([json.loads(l) for l in open(CELLS)])
R = R_all[R_all.n_train == R_all.groupby(["dataset", "d", "E", "split"]).n_train.transform("max")]      # U1-U3 use the largest training size
F = pd.concat([T.needed_fraction(g).assign(dataset=k[0], d=k[1], E=k[2], split=k[3]) for k, g in R[~R.family.str.startswith(("gradient", "box w"))].groupby(["dataset", "d", "E", "split"])])
DS = pd.DataFrame([json.loads(l) for l in open(DESC)])
def gains(g):
    box = g[g.family == "box"].r2_test.iloc[0]
    return pd.Series(dict(region_gain=box - g[g.family == "box without corner region"].r2_test.iloc[0], corner_gain=box - g[g.family == "box without corners"].r2_test.iloc[0], box_r2=box))
G = R.groupby(["dataset", "d", "E", "split"]).apply(gains).reset_index().merge(DS[["dataset", "d", "E", "split", "gbm_r2"]], on=["dataset", "d", "E", "split"])
Fm = F.groupby(["dataset", "d", "E", "family"])[["frac_needed", "best_r2", "box_r2"]].median().reset_index()
Gm = G.groupby(["dataset", "d", "E"])[["region_gain", "corner_gain", "box_r2", "gbm_r2"]].median().reset_index()
Fm.to_csv(OUT/"fraction_needed.csv", index=False); Gm.to_csv(OUT/"gains.csv", index=False)
H = Fm[Fm.family == "hyperbolic"].merge(Gm, on=["dataset", "d", "E", "box_r2"])
rank = H[H[["d", "E"]].apply(tuple, axis=1).isin(RANK_SIZES)]
print(f"U1: hyperbolic cross needs <= 10 % of the box in {np.mean(rank.frac_needed <= 0.10):.0%} of {len(rank)} rank-budget cells (predicted >= 80 %)")
best = Fm.groupby(["dataset", "d", "E"]).apply(lambda g: (g.best_r2.max() >= g.box_r2.iloc[0] - 0.01)).rename("ok").reset_index()
print(f"U2: best underfunded set within 0.01 of the box in {best.ok.mean():.0%} of {len(best)} cells (predicted >= 95 %)")
print(f"U3: corner-region gain <= 0.01 in {np.mean(Gm.region_gain <= 0.01):.0%} of {len(Gm)} cells (predicted >= 90 %)")
fail = rank[rank.frac_needed > 0.10]
print("U3 (second part): cells where U1 fails, with their corner-region gain and its rank among all cells (1 = largest):")
Gm["gain_rank"] = Gm.region_gain.rank(ascending=False).astype(int)
print(fail.merge(Gm[["dataset", "d", "E", "gain_rank"]], on=["dataset", "d", "E"])[["dataset", "d", "E", "frac_needed", "region_gain", "gain_rank"]].round(3).to_string(index=False))
H.sort_values(["d", "frac_needed"]).round(3)'''),
("c",'''
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
ax = axs[0]
for (d, E), g in H.groupby(["d", "E"]):
    ax.scatter(g.region_gain.clip(-0.02, None), g.frac_needed, s=14, label=f"d={d}, E={E}")
ax.set_xlabel("corner-region gain (test R², median of 3 splits)"); ax.set_ylabel("hyperbolic cross: coefficient fraction needed"); ax.set_yscale("log"); ax.legend(fontsize=7)
ax = axs[1]
bm = Fm.groupby(["dataset", "d", "E"]).agg(box=("box_r2", "first"), best=("best_r2", "max")).reset_index()
ax.scatter(bm.box, bm.best, s=12); lim = [min(bm.box.min(), bm.best.min()), 1]; ax.plot(lim, lim, "k:", lw=.8)
ax.set_xlabel("box (fully equipped): test R²"); ax.set_ylabel("best underfunded set: test R²")
plt.tight_layout(); plt.savefig(OUT/"nb22.png", dpi=150); plt.show()'''),
("m","""## Records for rules of thumb"""),
("c",'''
A = T.rule_records(R_all, DS); A.to_csv(OUT/"rules.csv", index=False)
big = A[A.n_train == A.groupby(["dataset", "d", "E", "split"]).n_train.transform("max")]
print("cells:", len(A), "| datasets:", A.dataset.nunique())
print("interaction order needed (within 0.01 of the best set), share of cells:"); print(big.m_need.fillna(big.d).value_counts(normalize=True).sort_index().round(3).to_string())
print("total degree reaching 90 % of the best (T90), quantiles:", big.T90.quantile([.25, .5, .75, .9]).to_dict())
print("additive share, quantiles:", big.additive_share.quantile([.1, .25, .5, .75]).round(3).to_dict())
print("n_opt / box coefficients, quantiles:", (big.n_opt/big.n_box_coeff).quantile([.25, .5, .75, .9]).round(3).to_dict())
for tgt in ("n_opt", "n_need_0.01"):
    tab, r2fit, n = T.fit_rule(A, tgt)
    print(f"\\nlog({tgt}) ~ predictors  (cells {n}, in-sample R2 {r2fit:.2f}, 95 % intervals: cluster bootstrap over datasets)"); print(tab.round(3).to_string(index=False))
# candidate rule from random-feature theory: n_opt against sqrt(n) log n
A["rf_rule"] = np.sqrt(A.n_train)*np.log(A.n_train)
print("\\nratio n_opt / (sqrt(n) log n), quantiles by training size:"); print(A.assign(ratio=A.n_opt/A.rf_rule).groupby("n_train").ratio.quantile([.25, .5, .75]).unstack().round(3))
A.groupby(["d", "E", "n_train"])[["n_opt", "n_need_0.01", "T_need", "m_need", "T90", "additive_share", "mean_order", "noise_proxy", "bw_mean"]].median().round(3)'''),
("c",'''
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
ax = axs[0]
for (d, E), g in A.groupby(["d", "E"]):
    m = g.groupby("n_train").n_opt.median(); ax.plot(m.index, m.values, "o-", label=f"d={d}, E={E}")
nn = np.array(sorted(A.n_train.unique())); ax.plot(nn, np.sqrt(nn)*np.log(nn), "k:", label="√n log n")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("training rows n"); ax.set_ylabel("coefficients at peak test R² (median)"); ax.legend(fontsize=7)
ax = axs[1]
ax.scatter(np.log10(big.noise_proxy), np.log10(big.n_opt), c=big.d, s=12); ax.set_xlabel("log10 noise proxy (1 − best R²)"); ax.set_ylabel("log10 n_opt (largest n)")
ax = axs[2]
ax.hist(big.mean_order.dropna(), bins=20); ax.set_xlabel("R²-weighted interaction order"); ax.set_ylabel("cells")
plt.tight_layout(); plt.savefig(OUT/"nb22_rules.png", dpi=150); plt.show()'''),
("m","""**Outcome** (fill in): U1 … U2 … U3 …; rules: …""")])
