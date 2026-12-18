"""nb25: one consolidated run of every coefficient set on both data suites (paper Section 4).

Per cell (dataset, d, split) and training size n in N_TRAINS, on exactly nb22's pipeline (tests22.prepare):
  * d <= 6: the box at the paper's size for that d and all its nested families (tests22.families): total degree, interaction order,
    hyperbolic cross, box without the full-interaction region, box without the corners;
  * every d: the axis-plus-low-mix sets (tests22b/22c, axis levels 1, 2, 3, 4, 6, 8) and the adaptive variant;
  * gradient boosting on the same features (largest n); once per (dataset, split): gradient boosting on all features (tests22b.full_reference).
  * d <= 6, largest training size: the signal map, the test R^2 lost when each group (interaction order, highest frequency) is
    removed from the box;
Analysis helpers: per-family summaries with bootstrap intervals over datasets, and the two rules of thumb (selected on the
exploration suite, evaluated on the held-out suite).
"""
import time, numpy as np, pandas as pd
import tests22 as T22, tests22b as B, tests22c as C, tests25c as RC
from profile21 import r2

BOX_E = {2: 6, 3: 4, 4: 2, 5: 1, 6: 1}
LEVELS = (1, 2, 3, 4, 6, 8)

def run_cell(task_name, X, y, d, split, n_trains=(300, 1000, 3000), rule_c=True):
    D = T22.prepare(X, y, d, split)
    if D is None: return [], None
    t0 = time.time(); N = len(D["y"]); rows = []
    bw = T22.per_feature_bandwidth(D["X"], D["y"])
    F = B.axis_mix_master(d, e4=1 if d >= 4 else 0)
    for n in sorted({min(m, N) for m in n_trains}):
        Xtr, ytr = D["X"][:n], D["y"][:n]
        if d in BOX_E:
            E = BOX_E[d]; M = T22.BoxRidge(E, Xtr, ytr, D["Xt"], D["yt"])
            for fam, par, mask in T22.families(E, d):
                fam = {"box without corner region": "box without full-interaction region"}.get(fam, fam)
                rows.append(dict(dataset=task_name, d=d, split=split, n_train=n, family=fam, param=str(par), **M.fit(mask)))
            if n == max(min(m, N) for m in n_trains):
                rows += signal_map_rows(M, E, d, dict(dataset=task_name, d=d, split=split, n_train=n))
        M = B.SetRidge(F, Xtr, ytr, D["Xt"], D["yt"])
        for fam, ax, part, mask in B.family_masks(F, bw, levels=LEVELS):
            inside = d in BOX_E and ax <= BOX_E[d] and not (part == "P2" and BOX_E[d] < 2) and fam == "axis-mix"
            rows.append(dict(dataset=task_name, d=d, split=split, n_train=n, family=fam, param=f"ax={ax} {part}", ax=int(ax), part=part,
                             inside_box=bool(inside), **M.fit(mask)))
    diags = {}
    if rule_c:
        for n in sorted({min(m, N) for m in n_trains}):
            dg, rr = RC.rule_c(D["X"][:n], D["y"][:n], D["Xt"], D["yt"], d); diags[str(n)] = dg
            rows += [dict(dataset=task_name, d=d, split=split, n_train=n, **r) for r in rr]
    from sklearn.ensemble import HistGradientBoostingRegressor
    g = HistGradientBoostingRegressor(random_state=0).fit(D["X"], D["y"])
    desc = dict(dataset=task_name, d=d, split=split, n_train=N, n_test=len(D["yt"]), n_rows=D["n"], cols=D["cols"], bandwidth=bw,
                gbm_r2=float(r2(D["yt"], g.predict(D["Xt"]))), diagnostics=diags, seconds=time.time() - t0)
    return rows, desc

def signal_map_rows(M, E, d, base):
    """Where the held-out signal sits in the box: for every group (interaction order m, level l = max_j |w_j|), the test R^2 lost
    when that group alone is removed from the full box (the box refitted without it; penalty again by CV on the training rows)."""
    F = M.F; a = np.abs(F); order = (a > 0).sum(1); level = a.max(1); full = M.fit(np.ones(len(F), bool)); out = []
    for m in range(1, d+1):
        for l in range(1, E+1):
            g = (order == m) & (level == l)
            if not g.any(): continue
            r = M.fit(~g)
            out.append(dict(base, family="signal map", param=f"m={m} l={l}", m=m, level=l, group_freqs=int(g.sum()),
                            group_share=float(g.sum()/(len(F)-1)), box_r2=full["r2_test"], r2_test=r["r2_test"], cv_r2=r["cv_r2"],
                            n_coeff=r["n_coeff"], loss=full["r2_test"] - r["r2_test"], cv_loss=full["cv_r2"] - r["cv_r2"]))
    return out

# ---------------------------------------------------------------------------------------------------------------- summaries
def soft(r): return np.where(r < 0, np.tanh(r), r)

def boot_median(v, n_boot=2000, seed=0):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) == 0: return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed); b = np.median(rng.choice(v, (n_boot, len(v))), axis=1)
    return float(np.median(v)), float(np.quantile(b, .025)), float(np.quantile(b, .975))

FAMILY_ORDER = ["total degree", "order", "hyperbolic", "axis-mix (inside box)", "axis-mix", "adaptive", "rule C", "light-cone (H2 order)", "light-cone (random order)", "box without full-interaction region", "box without corners"]

def cell_table(R, tol=0.01):
    """one row per (dataset, d, split, n_train, family): the family's best member and its smallest member within tol of the box."""
    R = R.copy(); R.loc[R.family.eq("axis-mix") & R.inside_box.fillna(False).astype(bool), "family2"] = "axis-mix (inside box)"
    R["family2"] = R["family2"].fillna(R.family)
    k = ["dataset", "d", "split", "n_train"]; out = []
    for key, g in R.groupby(k):
        box = g[g.family == "box"]; box_r2 = box.r2_test.iloc[0] if len(box) else np.nan; box_c = box.n_coeff.iloc[0] if len(box) else np.nan
        fams = set(g.family2.unique()) | ({"axis-mix"} if (g.family == "axis-mix").any() else set())
        box_cv = box.cv_r2.iloc[0] if len(box) else np.nan
        for fam in fams:
            h = g[g.family2 == fam] if fam != "axis-mix" else g[g.family == "axis-mix"]
            if fam == "box" or not len(h): continue
            # primary: the member chosen on the training rows (5-fold CV), so the test rows play no part in the choice
            ch = h.loc[h.cv_r2.idxmax()]
            okcv = h[h.cv_r2 >= box_cv - tol] if np.isfinite(box_cv) else h.iloc[:0]
            sm = okcv.loc[okcv.n_coeff.idxmin()] if len(okcv) else None
            # secondary (oracle, optimistic): chosen by test R^2
            b = h.loc[h.r2_test.idxmax()]; ok = h[h.r2_test >= box_r2 - tol] if np.isfinite(box_r2) else h.iloc[:0]
            out.append(dict(zip(k, key), family=fam, box_r2=box_r2, box_coeff=box_c,
                            chosen_r2=ch.r2_test, chosen_coeff=int(ch.n_coeff), delta_chosen=ch.r2_test - box_r2,
                            small_coeff=int(sm.n_coeff) if sm is not None else np.nan, small_delta=(sm.r2_test - box_r2) if sm is not None else np.nan,
                            reaches_box=bool(len(okcv)),
                            best_r2=b.r2_test, delta_best=b.r2_test - box_r2, oracle_small_coeff=int(ok.n_coeff.min()) if len(ok) else np.nan))
    return pd.DataFrame(out)

def family_summary(CT, n_train=None):
    """per suite x family, medians over datasets with bootstrap intervals (cells = dataset x d, medians over splits first):
      delta        : test R^2 of the member chosen by 5-fold CV on the training rows, minus the full box's test R^2;
      frac         : coefficients of the smallest member whose CV R^2 is within 0.01 of the box's CV R^2, as a fraction of the box;
      small_delta  : that member's test R^2 minus the box's (what the reduction costs on the test rows);
      oracle_*     : the same chosen by test R^2 (optimistic; for comparison with nb22-22c only)."""
    T = CT if n_train is None else CT[CT.n_train == n_train]
    T = T.assign(frac=T.small_coeff/T.box_coeff, oracle_frac=T.oracle_small_coeff/T.box_coeff)
    per = T.groupby(["suite", "family", "dataset", "d"]).agg(delta=("delta_chosen", "median"), frac=("frac", "median"), small_delta=("small_delta", "median"),
                                                          reach=("reaches_box", "mean"), oracle_delta=("delta_best", "median"), oracle_frac=("oracle_frac", "median")).reset_index()
    rows = []
    for (suite, fam), g in per.groupby(["suite", "family"]):
        dd = g.groupby("dataset").agg(delta=("delta", "median"), frac=("frac", "median"), small_delta=("small_delta", "median"), reach=("reach", "mean"),
                                      oracle_delta=("oracle_delta", "median"), oracle_frac=("oracle_frac", "median"))
        m, lo, hi = boot_median(dd.delta); f, flo, fhi = boot_median(dd.frac); sd, slo, shi = boot_median(dd.small_delta)
        rows.append(dict(suite=suite, family=fam, datasets=len(dd), cells=len(g), delta_median=m, delta_lo=lo, delta_hi=hi,
                         frac_median=f, frac_lo=flo, frac_hi=fhi, small_delta_median=sd, small_delta_lo=slo, small_delta_hi=shi,
                         share_cells_reaching_box=float(g.reach.mean()),
                         oracle_delta_median=float(dd.oracle_delta.median()), oracle_frac_median=float(dd.oracle_frac.median())))
    S = pd.DataFrame(rows); S["family"] = pd.Categorical(S.family, [f for f in FAMILY_ORDER if f in set(S.family)] + sorted(set(S.family) - set(FAMILY_ORDER)))
    return S.sort_values(["suite", "family"])

# ---------------------------------------------------------------------------------------------------------------- rules of thumb
def select_fixed_set(R_explore, tol=0.01):
    """Rule A, selected on the exploration suite only: the single axis-mix configuration (axis level, interaction part) that is within
    tol of the box in the largest share of cells (largest training size, cells with a box); ties go to fewer coefficients."""
    R = R_explore[(R_explore.family == "axis-mix")]
    R = R[R.n_train == R.groupby(["dataset", "d", "split"]).n_train.transform("max")]
    box = R_explore[(R_explore.family == "box")][["dataset", "d", "split", "n_train", "r2_test"]].rename(columns={"r2_test": "box_r2"})
    J = R.merge(box, on=["dataset", "d", "split", "n_train"])
    J["ok"] = J.r2_test >= J.box_r2 - tol
    s = J.groupby("param").agg(share=("ok", "mean"), coeff=("n_coeff", "median")).reset_index().sort_values(["share", "coeff"], ascending=[False, True])
    return s.iloc[0].param, s

def evaluate_fixed_set(R, param, tol=0.01):
    R = R[R.n_train == R.groupby(["dataset", "d", "split"]).n_train.transform("max")]
    k = ["dataset", "d", "split", "n_train"]
    box = R[R.family == "box"][k + ["r2_test", "n_coeff"]].rename(columns={"r2_test": "box_r2", "n_coeff": "box_coeff"})
    best = R[R.family != "box"].groupby(k).r2_test.max().rename("best_r2").reset_index()
    fx = R[(R.family == "axis-mix") & (R.param == param)][k + ["r2_test", "n_coeff"]]
    J = fx.merge(box, on=k, how="left").merge(best, on=k)
    per = J.groupby(["dataset", "d"]).median(numeric_only=True).reset_index()
    wb = per.dropna(subset=["box_r2"])
    return dict(param=param, cells=len(per), share_within_box=float(np.mean(wb.r2_test >= wb.box_r2 - tol)) if len(wb) else np.nan,
                share_within_best=float(np.mean(per.r2_test >= per.best_r2 - tol)), median_frac_of_box=float((wb.n_coeff/wb.box_coeff).median()) if len(wb) else np.nan,
                median_coeff=float(per.n_coeff.median()))

def size_records(R, DS):
    """Rule B data: per (dataset, d, split, n_train), the coefficient count of the set with the best cross-validated R^2 (n_opt, over all sets), with predictors
    known before any Fourier fit: n, d, per-feature bandwidth (from 1D fits on the training rows)."""
    k = ["dataset", "d", "split", "n_train"]
    best = R.loc[R.groupby(k).cv_r2.idxmax()][k + ["n_coeff", "r2_test"]].rename(columns={"n_coeff": "n_opt", "r2_test": "best_r2"})   # chosen by CV on the training rows
    bw = DS[["dataset", "d", "split", "bandwidth"]].copy(); bw["bw_mean"] = bw.bandwidth.apply(lambda b: float(np.mean(b)))
    A = best.merge(bw.drop(columns="bandwidth"), on=["dataset", "d", "split"])
    A["log_n"] = np.log10(A.n_train); A["log_nopt"] = np.log10(A.n_opt)
    return A

def fit_size_rule(A, predictors=("log_n", "d", "bw_mean")):
    X = np.c_[np.ones(len(A)), A[list(predictors)].to_numpy(float)]; y = A.log_nopt.to_numpy()
    beta = np.linalg.lstsq(X, y, rcond=None)[0]; res = y - X @ beta
    return dict(beta=dict(zip(("intercept",) + tuple(predictors), beta.round(4))), resid_q=(float(np.quantile(res, .1)), float(np.quantile(res, .9))), predictors=predictors)

def evaluate_size_rule(rule, A_train, A_test):
    X = np.c_[np.ones(len(A_test)), A_test[list(rule["predictors"])].to_numpy(float)]
    pred = X @ np.array(list(rule["beta"].values())); err = A_test.log_nopt.to_numpy() - pred
    base = A_train.groupby("d").log_nopt.median(); err0 = A_test.log_nopt.to_numpy() - A_test.d.map(base).fillna(A_train.log_nopt.median()).to_numpy()
    lo, hi = rule["resid_q"]
    return dict(cells=len(A_test), median_abs_err_log10=float(np.median(np.abs(err))), within_factor_2=float(np.mean(np.abs(err) <= np.log10(2))),
                coverage_80=float(np.mean((err >= lo) & (err <= hi))), baseline_median_abs_err_log10=float(np.median(np.abs(err0))),
                baseline_within_factor_2=float(np.mean(np.abs(err0) <= np.log10(2))))


# ---------------------------------------------------------------------------------------------------------------- Rule C
def select_rule_c(R_explore, tol=0.01):
    """thresholds (h, tau) chosen on the exploration suite: largest share of cells within tol of the box (largest n), ties to fewer coefficients."""
    R = R_explore[R_explore.n_train == R_explore.groupby(["dataset", "d", "split"]).n_train.transform("max")]
    k = ["dataset", "d", "split", "n_train"]
    box = R[R.family == "box"][k + ["r2_test"]].rename(columns={"r2_test": "ref_box_r2"})
    J = R[R.family == "rule C"][k + ["param", "r2_test", "n_coeff"]].merge(box, on=k); J["ok"] = J.r2_test >= J.ref_box_r2 - tol
    s = J.groupby("param").agg(share=("ok", "mean"), coeff=("n_coeff", "median")).reset_index().sort_values(["share", "coeff"], ascending=[False, True])
    return s.iloc[0].param, s

def evaluate_rule_c(R, param, tol=0.01):
    """Rule C with fixed thresholds, scored like Rule A (its params "h=.. tau=.." never clash with the axis-mix params)."""
    R2 = R.copy(); R2.loc[R2.family == "rule C", "family"] = "axis-mix"
    return evaluate_fixed_set(R2, param, tol)

def diagnostics_table(DS):
    rows = []
    for _, r in DS.iterrows():
        for n, dg in (r.get("diagnostics") or {}).items():
            rows.append(dict(suite=r.suite, dataset=r.dataset, d=r.d, split=r.split, n_train=int(n), E_thr_max=max(dg["E_thr"]), E_thr_mean=float(np.mean(dg["E_thr"])),
                             turns_mean=float(np.mean(dg["turns"])), nu=dg["nu"], H_max=dg["H_top"][0][0] if dg["H_top"] else 0.0,
                             noise_ratio=dg["noise_ratio"], e_max=max(dg["e_pair"].values()) if dg["e_pair"] else 0))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------- controls
CONTROLS = {"trees": dict(select="trees", xrange=0.5), "random": dict(select="random", xrange=0.5), "full period": dict(select="mi", xrange=1.0)}

def control_cell(task_name, X, y, d, split, control, n_train=3000):
    """the box, its families and the axis-mix sets at the largest training size, with the features chosen by tree importance or at
    random instead of mutual information, or with the inputs mapped to the full period [-pi, pi] instead of [-pi/2, pi/2]."""
    D = T22.prepare(X, y, d, split, **CONTROLS[control])
    if D is None: return []
    n = min(n_train, len(D["y"])); Xtr, ytr = D["X"][:n], D["y"][:n]; base = dict(dataset=task_name, d=d, split=split, n_train=n, control=control); rows = []
    E = BOX_E[d]; M = T22.BoxRidge(E, Xtr, ytr, D["Xt"], D["yt"])
    for fam, par, mask in T22.families(E, d):
        fam = {"box without corner region": "box without full-interaction region"}.get(fam, fam)
        rows.append(dict(base, family=fam, param=str(par), **M.fit(mask)))
    F = B.axis_mix_master(d, e4=1 if d >= 4 else 0); M = B.SetRidge(F, Xtr, ytr, D["Xt"], D["yt"])
    bw = T22.per_feature_bandwidth(Xtr, ytr)
    for fam, ax, part, mask in B.family_masks(F, bw, levels=LEVELS):
        inside = ax <= E and not (part == "P2" and E < 2) and fam == "axis-mix"
        rows.append(dict(base, family=fam, param=f"ax={ax} {part}", ax=int(ax), part=part, inside_box=bool(inside), **M.fit(mask)))
    return rows

def control_summary(Rc, R_main, tol=0.01):
    """per suite and control, on the same cells (dataset, d, split) as the mutual-information / half-period baseline: the share of cells in
    which removing the full-interaction region costs at most tol, the share in which the axes alone (no interactions) reach the box within
    tol, the share in which the best axis-mix set inside the box reaches it, and the median box R^2."""
    def stats(R):
        R = R[R.n_train == R.groupby(["dataset", "d", "split"]).n_train.transform("max")]
        k = ["suite", "dataset", "d", "split"]
        box = R[R.family == "box"].set_index(k).r2_test.rename("box")
        reg = R[R.family == "box without full-interaction region"].set_index(k).r2_test.rename("noregion")
        am = R[R.family == "axis-mix"]
        add = am[am.part == "add"].groupby(k).r2_test.max().rename("axes_only")
        ins = am[am.inside_box.fillna(False).astype(bool)].groupby(k).r2_test.max().rename("axismix_inside")
        J = pd.concat([box, reg, add, ins], axis=1).dropna(subset=["box"]).reset_index()
        J["region_ok"] = J.noregion >= J.box - tol; J["axes_ok"] = J.axes_only >= J.box - tol; J["axismix_ok"] = J.axismix_inside >= J.box - tol
        return J
    out = []
    keys = Rc[["dataset", "d", "split"]].drop_duplicates()
    base = stats(R_main.merge(keys, on=["dataset", "d", "split"]))
    for name, g in [("mutual information, half period (baseline)", base)] + [(c, stats(Rc[Rc.control == c])) for c in Rc.control.unique()]:
        for s, h in g.groupby("suite"):
            cells = h.groupby(["dataset", "d"])[["region_ok", "axes_ok", "axismix_ok", "box"]].mean()     # splits first, then cells
            out.append(dict(control=name, suite=s, datasets=h.dataset.nunique(), cells=len(cells), share_region_removable=cells.region_ok.mean(),
                            share_axes_only_suffice=cells.axes_ok.mean(), share_axismix_inside_box=cells.axismix_ok.mean(), median_box_r2=cells.box.median()))
    return pd.DataFrame(out)
