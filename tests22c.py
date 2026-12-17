"""nb22c: confirmatory run of the nb22/nb22b claims on a fresh suite (Grinsztajn et al.'s "regression on numerical features",
OpenML suite 336), without the datasets that also appear in OpenML-CTR23.

Per cell (dataset, d, split), at one training size (<= 3000 rows), on exactly nb22's pipeline (tests22.prepare):
  * the box {-E..E}^d at nb22's size for that d (d <= 6), and the box without its corner region (all |w_j| >= E/2);
  * the axis-plus-low-mix sets of nb22b, with the axis-level grid widened to (1, 2, 3, 4, 6, 8);
  * gradient boosting on the same features; and once per (dataset, split) gradient boosting on all features (tests22b.full_reference).
"""
import re, time, numpy as np, pandas as pd
import tests22 as T22, tests22b as B
from profile21 import r2

LEVELS = (1, 2, 3, 4, 6, 8)
NB22_E = {2: 6, 3: 4, 4: 2, 5: 1, 6: 1}

# CTR23 datasets and the names under which the same data appear in the Grinsztajn suite (fixed before the run)
CTR23_ALIASES = {
    "cpuact": "cpu_activity", "cpuactivity": "cpu_activity", "houses": "california_housing", "californiahousing": "california_housing",
    "superconduct": "superconductivity", "superconductivity": "superconductivity", "diamonds": "diamonds",
    "brazilianhouses": "brazilian_houses", "miamihousing2016": "miami_housing", "miamihousing": "miami_housing", "abalone": "abalone",
    "winequality": "white_wine/red_wine", "housesales": "kings_county", "kingscounty": "kings_county", "fifa": "fifa",
    "kin8nm": "kin8nm", "pumadyn32nh": "pumadyn32nh", "sarcos": "sarcos", "spacega": "space_ga", "airfoilselfnoise": "airfoil_self_noise",
    "concretecompressivestrength": "concrete_compressive_strength", "physiochemicalprotein": "physiochemical_protein",
}
def norm(name): return re.sub(r"[^a-z0-9]", "", str(name).lower())

def split_suite(man, ctr23_names):
    """(kept tasks, excluded [(name, reason)]). Excluded: the normalised name matches a CTR23 dataset or one of the aliases above."""
    ctr = {norm(n) for n in ctr23_names}; keep, out = [], []
    for t in man["tasks"]:
        k = norm(t["name"])
        if k in ctr: out.append((t["name"], "same name as a CTR23 dataset"))
        elif k in CTR23_ALIASES: out.append((t["name"], f"same data as CTR23 {CTR23_ALIASES[k]}"))
        else: keep.append(t)
    return keep, out

def run_cell(task_name, X, y, d, split, n_train=3000):
    D = T22.prepare(X, y, d, split)
    if D is None: return [], None
    t0 = time.time(); n = min(n_train, len(D["y"])); Xtr, ytr = D["X"][:n], D["y"][:n]
    rows = []
    if d in NB22_E:
        E = NB22_E[d]; M = T22.BoxRidge(E, Xtr, ytr, D["Xt"], D["yt"])
        a = np.abs(M.F); region = (a >= E/2).all(1) & (a.sum(1) > 0)
        for fam, mask in (("box", np.ones(len(M.F), bool)), ("box without corner region", ~region)):
            rows.append(dict(dataset=task_name, d=d, split=split, n_train=n, family=fam, ax=E, part="box", **M.fit(mask)))
    bw = T22.per_feature_bandwidth(D["X"], D["y"])
    F = B.axis_mix_master(d, e4=1 if d >= 4 else 0); M = B.SetRidge(F, Xtr, ytr, D["Xt"], D["yt"])
    for fam, ax, part, mask in B.family_masks(F, bw, levels=LEVELS):
        rows.append(dict(dataset=task_name, d=d, split=split, n_train=n, family=fam, ax=ax, part=part, **M.fit(mask)))
    from sklearn.ensemble import HistGradientBoostingRegressor
    g = HistGradientBoostingRegressor(random_state=0).fit(Xtr, ytr)
    desc = dict(dataset=task_name, d=d, split=split, n_train=n, n_test=len(D["yt"]), n_rows=D["n"], cols=D["cols"], bandwidth=bw,
                gbm_r2=float(r2(D["yt"], g.predict(D["Xt"]))), seconds=time.time() - t0)
    return rows, desc

BEYOND_P1 = ("P2", "P1T1", "P1T1Q1")
def summarise(R, DS, tol=0.01):
    """one row per (dataset, d, split) with what the predictions need"""
    out = []
    for k, g in R.groupby(["dataset", "d", "split"]):
        am = g[g.family.isin(["axis-mix", "adaptive"])]; best = am.loc[am.r2_test.idxmax()]
        ok = am[am.r2_test >= best.r2_test - tol]; m = ok.loc[ok.n_coeff.idxmin()]
        box = g[g.family == "box"]; reg = g[g.family == "box without corner region"]
        out.append(dict(dataset=k[0], d=k[1], split=k[2], best_r2=best.r2_test, best_coeff=int(best.n_coeff), need_coeff=int(m.n_coeff),
                        part_need=m.part, ax_need=int(m.ax), box_r2=box.r2_test.iloc[0] if len(box) else np.nan,
                        box_coeff=box.n_coeff.iloc[0] if len(box) else np.nan,
                        region_gain=(box.r2_test.iloc[0] - reg.r2_test.iloc[0]) if len(box) else np.nan))
    S = pd.DataFrame(out).merge(DS[["dataset", "d", "split", "gbm_r2"]], on=["dataset", "d", "split"])
    S["beyond_p1"] = S.part_need.isin(BEYOND_P1)
    return S
