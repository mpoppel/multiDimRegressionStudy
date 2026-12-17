"""nb22b: "single-feature high frequencies + low-frequency interactions" (axis-plus-low-mix sets).

The shape nb22 points to: each feature may need several frequencies on its own (per-feature bandwidth 2-5, up to 8), while the
interactions that carry held-out R^2 sit at low frequency. Such a set grows linearly in the axis bandwidth and polynomially in d:
    |S| = 1 + sum_j E_j  +  C(d,2) (2e)^2/2  +  C(d,3) (2e')^3/2  + ...        (one frequency per conjugate pair)
instead of (2E+1)^d / 2 for the box.

Same data pipeline as nb22 (tests22.prepare, same seeds), so the splits are identical and nb22's box results can be joined.
"""
import itertools, time, numpy as np, pandas as pd
from profile21 import design, r2
import tests22 as T22

AX_LEVELS = (1, 2, 4, 8)                       # axis bandwidth E_ax (same for all features)
PARTS = {                                      # interaction parts: name -> {order: max |w_j| inside that order}
    "add":     {},
    "P1":      {2: 1},
    "P2":      {2: 2},
    "P1T1":    {2: 1, 3: 1},
    "P1T1Q1":  {2: 1, 3: 1, 4: 1},
}
Q_AX = (1, 8)                                  # order-4 parts only with these axis levels (cost)

def axis_mix_master(d, Eax=max(AX_LEVELS), e2=2, e3=1, e4=1):
    """all frequencies any family below can use: axes up to Eax, pairs with |w_j| <= e2, triples <= e3, quadruples <= e4.
    One frequency per conjugate pair (first nonzero entry positive); constant first."""
    W = [tuple([0]*d)]
    for j in range(d):
        for k in range(1, Eax+1): w = [0]*d; w[j] = k; W.append(tuple(w))
    for order, e in ((2, e2), (3, e3), (4, e4)):
        if order > d or e < 1: continue
        vals = [v for v in range(-e, e+1) if v != 0]
        for S in itertools.combinations(range(d), order):
            for first in range(1, e+1):
                for rest in itertools.product(vals, repeat=order-1):
                    w = [0]*d; w[S[0]] = first
                    for jj, v in zip(S[1:], rest): w[jj] = v
                    W.append(tuple(w))
    return np.array(W, int)

def family_masks(F, bandwidth=None, levels=None):
    """(family, axis level, part, mask) for every nested set. 'adaptive' uses each feature's own bandwidth (training rows only)
    as its axis level (at least 1)."""
    a = np.abs(F); order = (a > 0).sum(1); amax = a.max(1); out = []
    axis_j = np.where(order == 1, np.argmax(a, 1), -1)
    def mask_for(ax, part):
        if np.isscalar(ax): ok_axis = (order == 1) & (amax <= ax)
        else: ok_axis = (order == 1) & (amax <= np.asarray(ax)[np.maximum(axis_j, 0)])
        m = (order == 0) | ok_axis
        for o, e in PARTS[part].items(): m |= (order == o) & (amax <= e)
        return m
    d = F.shape[1]
    for part in PARTS:
        if max(PARTS[part], default=1) > d: continue
        for ax in (levels or AX_LEVELS):
            if part == "P1T1Q1" and ax not in Q_AX: continue
            out.append(("axis-mix", ax, part, mask_for(ax, part)))
    if bandwidth is not None:
        bw = np.maximum(np.asarray(bandwidth), 1)
        for part in ("add", "P1", "P1T1"):
            if max(PARTS[part], default=1) <= d: out.append(("adaptive", int(bw.max()), part, mask_for(bw, part)))
    return out

class SetRidge(T22.BoxRidge):
    """BoxRidge on an explicit frequency list F (constant first) instead of the box."""
    def __init__(self, F, X, y, Xt, yt, folds=5, seed=0):
        self.F = F; nF = len(F)
        self.A, self.At, self.y, self.yt = design(F, X), design(F, Xt), y, yt
        self.colfreq = np.r_[np.arange(nF), np.arange(1, nF)]
        n = len(y); idx = np.random.default_rng(seed).permutation(n); self.parts = np.array_split(idx, folds)
        self.Gp = [self.A[p].T @ self.A[p] for p in self.parts]; self.bp = [self.A[p].T @ y[p] for p in self.parts]
        self.G = sum(self.Gp); self.b = sum(self.bp); self.n = n

def run_cell(task_name, X, y, d, split, n_trains=(1000, 3000), gbm=True):
    D = T22.prepare(X, y, d, split)
    if D is None: return [], None
    t0 = time.time(); N = len(D["y"])
    bw = T22.per_feature_bandwidth(D["X"], D["y"])
    F = axis_mix_master(d, e4=1 if d >= 4 else 0)
    rows = []
    for n in sorted({min(m, N) for m in n_trains}):
        M = SetRidge(F, D["X"][:n], D["y"][:n], D["Xt"], D["yt"])
        for fam, ax, part, mask in family_masks(F, bw):
            rows.append(dict(dataset=task_name, d=d, split=split, n_train=n, family=fam, ax=ax, part=part, **M.fit(mask)))
    desc = dict(dataset=task_name, d=d, split=split, n_train=N, n_test=len(D["yt"]), n_rows=D["n"], cols=D["cols"], mi=D["mi"], bandwidth=bw,
                n_master=int(len(F)))
    if gbm:
        from sklearn.ensemble import HistGradientBoostingRegressor
        g = HistGradientBoostingRegressor(random_state=0).fit(D["X"], D["y"]); desc["gbm_r2"] = float(r2(D["yt"], g.predict(D["Xt"])))
    desc["seconds"] = time.time() - t0
    return rows, desc

NB22_E = {2: 6, 3: 4, 4: 2, 5: 1, 6: 1}
def join_nb22(R, nb22_cells):
    """per (dataset, d, split, n_train): nb22's box and its best set (any family), next to this notebook's sets."""
    B = pd.DataFrame(nb22_cells); B = B[B.family.isin(["box", "total degree", "order", "hyperbolic"])]
    k = ["dataset", "d", "split", "n_train"]
    box = B[B.family == "box"][k + ["n_coeff", "r2_test"]].rename(columns=dict(n_coeff="box_coeff", r2_test="box_r2"))
    best = B.groupby(k).r2_test.max().rename("nb22_best_r2").reset_index()
    return R.merge(box, on=k, how="left").merge(best, on=k, how="left")

# --------------------------------------------------------------------------------------------- classical reference, all features
def full_reference(task_name, X, y, split, n_max=3000, max_missing=0.1, min_unique=3):
    """Context for the absolute R^2 values: default HistGradientBoosting on ALL features (numeric and categorical, missing values kept),
    on exactly the test rows that tests22.prepare uses for this split. Two training sets:
      gbm_all_3000 : the same (at most 3000) training rows as the Fourier fits -> isolates the effect of feature selection;
      gbm_all_full : every remaining row of the dataset (test rows excluded) -> adds the effect of the row cap.
    Row filtering and the permutation repeat prepare()'s exactly (rows with a missing value in a kept numeric feature or the target are
    dropped there, so they are dropped here too)."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    X0 = X.copy()
    Xn = X0.apply(pd.to_numeric, errors="coerce") if X0.dtypes.apply(lambda t: t == object).any() else X0
    Xn = Xn.select_dtypes(include=["number", "bool"]).astype(float)
    Xn = Xn.loc[:, (Xn.isna().mean() <= max_missing) & (Xn.nunique() >= min_unique)]
    ok = (Xn.notna().all(1) & y.notna()).to_numpy()
    yv = y.to_numpy(float)[ok]; n = len(yv)
    n_tr = min(n_max, int(0.7*n)); n_te = min(n_max, n - n_tr)
    idx = np.random.default_rng([22, split]).permutation(n); tr, te = idx[:n_tr], idx[n_tr:n_tr+n_te]
    rest = np.setdiff1d(np.arange(n), te)
    # all columns: numeric as float, everything else as integer category codes (NaN for missing)
    Xa = X0[ok].reset_index(drop=True); cols, cat = [], []
    for c in Xa.columns:
        v = pd.to_numeric(Xa[c], errors="coerce") if Xa[c].dtype != object and str(Xa[c].dtype) != "category" else None
        if v is not None and v.notna().mean() >= 0.5: cols.append(v.astype(float).to_numpy()); cat.append(False)
        else:
            codes = pd.Categorical(Xa[c].astype("string")).codes.astype(float); codes[codes < 0] = np.nan
            cols.append(codes); cat.append(bool(np.nanmax(codes, initial=0) < 250))   # high-cardinality codes stay numeric
    A = np.stack(cols, 1); mu, sd = yv[tr].mean(), yv[tr].std(); ys = (yv - mu)/sd
    out = dict(dataset=task_name, split=split, n_features_all=int(A.shape[1]), n_categorical=int(sum(cat)), n_numeric_used=int(Xn.shape[1]),
               n_train_full=int(len(rest)), n_test=int(len(te)))
    for key, rows in (("gbm_all_3000", tr), ("gbm_all_full", rest)):
        m = HistGradientBoostingRegressor(random_state=0, categorical_features=np.array(cat) if any(cat) else None).fit(A[rows], ys[rows])
        out[key] = float(r2(ys[te], m.predict(A[te])))
    return out
