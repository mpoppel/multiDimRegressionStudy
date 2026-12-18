"""nb22, tier 1: does a model that is "theoretically underfunded" (no full control of the frequency box) fit real data as well as one
that controls every coefficient of the box?  Classical Fourier ridge regression only, no circuit.

For each dataset of a published regression suite (OpenML-CTR23), each size (d, E) and each random split:
  * the d features with the largest mutual information with the target (training split), quantile-mapped to [-pi/2, pi/2];
  * Fourier ridge regression (penalty by 5-fold cross-validation on the training split) on nested coefficient sets of the box {-E..E}^d:
      - box            : all coefficients (the "fully equipped" model);
      - total degree T : |w|_1 <= T, T = 1..dE;
      - order m        : at most m nonzero w_j, m = 1..d;
      - hyperbolic N   : prod_j (1 + |w_j|) <= N (the corners are the last to enter);
  * held-out R^2 for every set, so each family traces test R^2 against the number of real coefficients it controls.
All sets are subsets of the box, so their Gram matrices are sub-blocks of the box's: each cell builds the box design once.

Only numpy, pandas and scikit-learn are needed; the suite's task list comes from the OpenML REST API (urllib)."""
import json, time, pathlib, urllib.request, numpy as np, pandas as pd
from profile21 import half_box, design, r2

# ---------------------------------------------------------------------------------------------------------------- suite
def _use_certifi():
    import os
    if not os.environ.get("SSL_CERT_FILE"):
        try:
            import certifi; os.environ["SSL_CERT_FILE"] = certifi.where()
        except ImportError:
            pass

def _get_json(url):
    _use_certifi()
    with urllib.request.urlopen(url, timeout=60) as r: return json.load(r)

def suite_manifest(suite_id, cache):
    """task id, dataset id, target name and dataset name for every task of an OpenML suite; cached as JSON (this pins the suite)"""
    cache = pathlib.Path(cache)
    if cache.exists(): return json.loads(cache.read_text())
    s = _get_json(f"https://www.openml.org/api/v1/json/study/{suite_id}")["study"]
    tasks = []
    for tid in s["tasks"]["task_id"]:
        t = _get_json(f"https://www.openml.org/api/v1/json/task/{tid}")["task"]
        src = next(i for i in t["input"] if i["name"] == "source_data")["data_set"]
        did = src.get("data_set_id", src.get("data_id"))          # OpenML's task JSON names it data_set_id
        if did is None: raise KeyError(f"task {tid}: no dataset id in {sorted(src)}")
        tasks.append(dict(task_id=int(tid), data_id=int(did), target=src.get("target_feature")))
    for t in tasks:
        t["name"] = _get_json(f"https://www.openml.org/api/v1/json/data/{t['data_id']}")["data_set_description"]["name"]
    man = dict(suite_id=suite_id, name=s.get("name"), fetched=time.strftime("%Y-%m-%d"), tasks=tasks)
    cache.write_text(json.dumps(man, indent=1)); return man

def load_frame(task):
    from sklearn.datasets import fetch_openml
    _use_certifi()
    b = fetch_openml(data_id=task["data_id"], as_frame=True, target_column=task.get("target") or "default-target", parser="auto")
    return b.data, pd.to_numeric(b.target, errors="coerce")

# ---------------------------------------------------------------------------------------------------- preprocessing
def prepare(X, y, d, split, n_max=3000, xrange=0.5, min_unique=3, max_missing=0.1, select="mi"):
    """Rules fixed before any run: numeric features only; drop features with > 10 % missing values or fewer than 3 distinct values;
    drop rows with any remaining missing value; random split (seeded by `split`) into at most n_max training and n_max test rows
    (70/30 when the data are smaller); top-d features by mutual information on the training rows (select="trees" or "random": controls); quantile map to [-pi*xrange, pi*xrange]
    fitted on the training rows; target standardised with training statistics. Returns None if fewer than d features qualify."""
    from sklearn.feature_selection import mutual_info_regression
    X = X.apply(pd.to_numeric, errors="coerce") if X.dtypes.apply(lambda t: t == object).any() else X
    X = X.select_dtypes(include=["number", "bool"]).astype(float)
    X = X.loc[:, (X.isna().mean() <= max_missing) & (X.nunique() >= min_unique)]
    ok = X.notna().all(1) & y.notna(); X, y = X[ok].to_numpy(), y[ok].to_numpy(float)
    if X.shape[1] < d: return None
    n = len(y); n_tr = min(n_max, int(0.7*n)); n_te = min(n_max, n - n_tr)
    idx = np.random.default_rng([22, split]).permutation(n); tr, te = idx[:n_tr], idx[n_tr:n_tr+n_te]
    mi = mutual_info_regression(X[tr], y[tr], random_state=0); cols = np.argsort(-mi)[:d]
    if select == "trees":      # control: importance of an extremely randomised forest, which credits features that act through interactions
        from sklearn.ensemble import ExtraTreesRegressor
        imp = ExtraTreesRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=0).fit(X[tr], y[tr]).feature_importances_
        cols = np.argsort(-imp)[:d]
    elif select == "random":   # control: d features drawn at random (seeded by the split)
        cols = np.sort(np.random.default_rng([2207, split]).choice(X.shape[1], d, replace=False))
    elif select != "mi": raise ValueError(select)
    def qmap(col, ref):
        s = np.sort(ref); q = np.searchsorted(s, col, side="right")/len(s); return (2*np.clip(q, 0.5/len(s), 1-0.5/len(s)) - 1)*np.pi*xrange
    Z = np.stack([qmap(X[:, j], X[tr, j]) for j in cols], 1); mu, sd = y[tr].mean(), y[tr].std()
    return dict(X=Z[tr], y=(y[tr]-mu)/sd, Xt=Z[te], yt=(y[te]-mu)/sd, cols=[int(c) for c in cols], mi=[float(mi[c]) for c in cols], n=n)

# ------------------------------------------------------------------------------------------------- nested ridge on sub-blocks
class BoxRidge:
    """Fourier ridge on any subset of the box, sharing one design and its per-fold Gram blocks."""
    LAMS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
    def __init__(self, E, X, y, Xt, yt, folds=5, seed=0):
        self.F = half_box(E, X.shape[1]); nF = len(self.F)
        self.A, self.At, self.y, self.yt = design(self.F, X), design(self.F, Xt), y, yt
        # column c of the design belongs to frequency colfreq[c] (cos block: all; sin block: all but the constant)
        self.colfreq = np.r_[np.arange(nF), np.arange(1, nF)]
        n = len(y); idx = np.random.default_rng(seed).permutation(n); self.parts = np.array_split(idx, folds)
        self.Gp = [self.A[p].T @ self.A[p] for p in self.parts]; self.bp = [self.A[p].T @ y[p] for p in self.parts]
        self.G = sum(self.Gp); self.b = sum(self.bp); self.n = n
    def fit(self, freq_mask):
        c = np.flatnonzero(freq_mask[self.colfreq]); best = None
        errs = np.zeros(len(self.LAMS))
        for Gp, bp, p in zip(self.Gp, self.bp, self.parts):
            ntr = self.n - len(p); G = (self.G - Gp)[np.ix_(c, c)]; b = (self.b - bp)[c]
            ev, V = np.linalg.eigh(G); Vb = V.T @ b; Ap = self.A[p][:, c] @ V
            for i, lam in enumerate(self.LAMS): errs[i] += np.sum((Ap @ (Vb/(np.maximum(ev, 0) + lam*ntr)) - self.y[p])**2)
        lam = self.LAMS[int(np.argmin(errs))]
        ev, V = np.linalg.eigh(self.G[np.ix_(c, c)]); W = V @ ((V.T @ self.b[c])/(np.maximum(ev, 0) + lam*self.n))
        cv_r2 = float(1 - errs.min()/np.sum((self.y - self.y.mean())**2))        # 5-fold CV on the training rows only
        return dict(n_coeff=len(c), r2_test=float(r2(self.yt, self.At[:, c] @ W)), r2_train=float(r2(self.y, self.A[:, c] @ W)), lam=lam, cv_r2=cv_r2)

def families(E, d):
    """(family, parameter, frequency mask) for every nested set of the box; the box itself is ('box', E)."""
    F = half_box(E, d); a = np.abs(F); l1 = a.sum(1); order = (a > 0).sum(1); hc = np.prod(1 + a, 1)
    out = [("box", E, np.ones(len(F), bool))]
    out += [("total degree", int(T), l1 <= T) for T in range(1, d*E)]
    out += [("order", int(m), order <= m) for m in range(1, d)]
    out += [("hyperbolic", int(N), hc <= N) for N in np.unique(hc)[1:-1]]
    region = (a >= E/2).all(1) & (l1 > 0); corner = (a == E).all(1)
    out += [("box without corner region", E, ~region), ("box without corners", E, ~corner)]      # for the corner-region and corner gains
    return out

def per_feature_bandwidth(X, y, Emax=8, frac=0.95):
    """for each feature alone: test-free proxy of its own bandwidth = smallest E_j at which a 1D Fourier ridge (5-fold CV inside BoxRidge)
    reaches `frac` of its best cross-validated R^2 over E_j = 1..Emax (training rows only, split in half for the score)."""
    n = len(y); h = n//2; out = []
    for j in range(X.shape[1]):
        M = BoxRidge(Emax, X[:h, [j]], y[:h], X[h:, [j]], y[h:]); a = np.abs(M.F[:, 0])
        r = np.array([M.fit(a <= e)["r2_test"] for e in range(1, Emax+1)]); best = max(r.max(), 1e-12)
        out.append(int(1 + np.argmax(r >= frac*best)) if r.max() > 0.005 else 0)
    return out

def run_cell(task_name, X, y, d, E, split, n_trains=(300, 1000, 3000), gbm=True):
    """All coefficient sets for each training size in n_trains (nested subsamples of one training split; the test rows stay fixed),
    plus one descriptor record of the cell (at the largest training size). Returns (rows, descriptor) or ([], None)."""
    D = prepare(X, y, d, split)
    if D is None: return [], None
    rows, t0 = [], time.time(); N = len(D["y"])
    for n in sorted({min(m, N) for m in n_trains}):
        M = BoxRidge(E, D["X"][:n], D["y"][:n], D["Xt"], D["yt"])
        for fam, par, mask in families(E, d):
            rows.append(dict(dataset=task_name, d=d, E=E, split=split, n_train=n, family=fam, param=par, n_rows=D["n"], **M.fit(mask)))
    desc = dict(dataset=task_name, d=d, E=E, split=split, n_train=N, n_test=len(D["yt"]), n_rows=D["n"], n_box=int((2*E+1)**d),
                mi=D["mi"], mi_sum=float(np.sum(D["mi"])), bandwidth=per_feature_bandwidth(D["X"], D["y"]))
    if gbm:
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.neighbors import KNeighborsRegressor
        g = HistGradientBoostingRegressor(random_state=0).fit(D["X"], D["y"]); desc["gbm_r2"] = float(r2(D["yt"], g.predict(D["Xt"])))
        desc["knn_r2"] = float(max(r2(D["yt"], KNeighborsRegressor(k).fit(D["X"], D["y"]).predict(D["Xt"])) for k in (5, 10, 20, 40)))
    desc["seconds"] = time.time() - t0
    return rows, desc

# ------------------------------------------------------------------------------------------------------------ summaries
def needed_fraction(g, tol=0.01):
    g = g[g.n_train == g.n_train.max()] if "n_train" in g else g
    """per (dataset, d, E, split): for each family, the smallest coefficient fraction whose test R^2 is within tol of the box's
    (the box always qualifies, so the fraction is at most 1); also the family's best test R^2."""
    box = g[g.family == "box"].iloc[0]; out = []
    for fam, h in g[g.family.isin(["total degree", "order", "hyperbolic"])].groupby("family"):
        h = pd.concat([h, box.to_frame().T]).astype({"n_coeff": float, "r2_test": float})
        ok = h[h.r2_test >= box.r2_test - tol]
        out.append(dict(family=fam, frac_needed=float(ok.n_coeff.min()/box.n_coeff), best_r2=float(h.r2_test.max()), box_r2=float(box.r2_test),
                        box_coeff=int(box.n_coeff)))
    return pd.DataFrame(out)

FAMS = ("total degree", "order", "hyperbolic", "box")
def rule_records(R, Dsc, tols=(0.005, 0.01, 0.02)):
    """One record per (dataset, d, E, split, n_train) with what a rule of thumb would have to predict, joined to the cell's descriptors:
      box_r2, best_r2           : full box and best coefficient set (any family) on the test rows
      n_opt                     : coefficients of the best set (the model size at which held-out R^2 peaks)
      n_need_<tol>              : fewest coefficients (any family) within tol of the best set's test R^2
      T_need, m_need, N_need    : smallest total degree, interaction order and hyperbolic level within 0.01 of the best
      additive_share            : test R^2 of interaction order 1 over the best set's
      mean_order                : R^2-weighted interaction order, sum_m m * gain_m / sum gain_m (held-out gains, negatives set to 0)
      T50, T90                  : smallest total degree reaching 50 % / 90 % of the best set's test R^2
      region_gain, corner_gain  : box minus box without the corner region / corners
    The tolerance is relative to the best set (not the box), so the counts measure what the data need, not what the box overfits."""
    out = []
    keys = ["dataset", "d", "E", "split", "n_train"]
    for k, g in R.groupby(keys):
        rec = dict(zip(keys, k)); g = g.copy()
        main = g[g.family.isin(FAMS)]; best = main.loc[main.r2_test.idxmax()]; box = g[g.family == "box"].iloc[0]
        rec.update(box_r2=box.r2_test, box_train_r2=box.r2_train, best_r2=best.r2_test, best_family=best.family, n_opt=int(best.n_coeff), n_box_coeff=int(box.n_coeff))
        for t in tols:
            rec[f"n_need_{t}"] = int(main[main.r2_test >= best.r2_test - t].n_coeff.min())
        for fam, col in (("total degree", "T_need"), ("order", "m_need"), ("hyperbolic", "N_need")):
            h = g[g.family == fam]; ok = h[h.r2_test >= best.r2_test - 0.01]
            rec[col] = int(ok.param.min()) if len(ok) else np.nan       # nan: only the full box reaches it
        o = g[g.family == "order"].sort_values("param"); r_order = list(o.r2_test) + [box.r2_test]
        gains = np.clip(np.diff([0.0] + r_order), 0, None)
        rec["additive_share"] = float(r_order[0]/best.r2_test) if best.r2_test > 0 else np.nan
        rec["mean_order"] = float(np.sum(np.arange(1, len(gains)+1)*gains)/gains.sum()) if gains.sum() > 0 else np.nan
        t = g[g.family == "total degree"].sort_values("param")
        for f in (0.5, 0.9):
            ok = t[t.r2_test >= f*best.r2_test]; rec[f"T{int(f*100)}"] = int(ok.param.min()) if len(ok) else int(k[1]*k[2])
        rec["region_gain"] = box.r2_test - g[g.family == "box without corner region"].r2_test.iloc[0]
        rec["corner_gain"] = box.r2_test - g[g.family == "box without corners"].r2_test.iloc[0]
        out.append(rec)
    A = pd.DataFrame(out)
    Dd = Dsc.drop(columns=["n_train", "seconds"], errors="ignore")
    A = A.merge(Dd, on=["dataset", "d", "E", "split"], how="left")
    A["ceiling"] = A[["gbm_r2", "knn_r2", "best_r2"]].max(axis=1)
    A["noise_proxy"] = (1 - A.ceiling).clip(lower=1e-3)                # unexplained share under the best of three model classes
    A["bw_max"] = A.bandwidth.apply(lambda b: max(b) if isinstance(b, list) and len(b) else np.nan)
    A["bw_mean"] = A.bandwidth.apply(lambda b: float(np.mean(b)) if isinstance(b, list) and len(b) else np.nan)
    return A

def fit_rule(A, target="n_opt", predictors=("log_n", "log_noise", "d", "mean_order", "bw_mean"), n_boot=500, seed=0):
    """OLS of log(target) on the predictors, with a cluster bootstrap over datasets (datasets are the unit of replication).
    Returns a table: coefficient, 95 % interval, and the in-sample R^2 of the fit."""
    X = pd.DataFrame(dict(log_n=np.log(A.n_train), log_noise=np.log(A.noise_proxy), d=A.d, E=A.E, mean_order=A.mean_order,
                          bw_mean=A.bw_mean, log_nbox=np.log(A.n_box_coeff)))[list(predictors)]
    y = np.log(A[target].astype(float)); ok = X.notna().all(1) & np.isfinite(y); X, y, grp = X[ok], y[ok], A.dataset[ok]
    def ols(Xm, ym):
        Z = np.c_[np.ones(len(Xm)), Xm.to_numpy(float)]; b, *_ = np.linalg.lstsq(Z, ym.to_numpy(float), rcond=None); return b, Z
    b, Z = ols(X, y); r2_fit = 1 - np.sum((y - Z @ b)**2)/np.sum((y - y.mean())**2)
    rng = np.random.default_rng(seed); names = grp.unique(); B = []
    for _ in range(n_boot):
        pick = rng.choice(names, len(names)); idx = np.concatenate([np.flatnonzero(grp.to_numpy() == nm) for nm in pick])
        B.append(ols(X.iloc[idx], y.iloc[idx])[0])
    B = np.array(B); lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
    return pd.DataFrame(dict(term=["intercept"] + list(predictors), coef=b, lo=lo, hi=hi)), float(r2_fit), int(ok.sum())
