"""Target profiling for nb21: one pipeline for synthetic targets, physical surfaces and real data.

For inputs X in the model's domain (d columns) and a per-feature degree E, Fourier ridge regression on nested coefficient sets of the box
{-E..E}^d, with the ridge penalty chosen by 5-fold cross-validation on the training points, evaluated on held-out points:
  * by path length: sets S_k = {w : |w|_1 <= k}, k = 0..dE  -> held-out R^2(k); the gain per shell shows at which path lengths the
    predictable signal sits (noise-free targets: the power share; noisy data: gains stop at the noise floor);
  * by interaction order: sets {w : number of nonzero w_j <= m}, m = 1..d;
  * the corner region: R^2(box) - R^2(box without {all |w_j| >= E/2}), and the same for the corners {all |w_j| = E}.
Only numpy is needed."""
import numpy as np, itertools

def half_box(E, d):
    """frequencies w in {-E..E}^d with the first nonzero entry positive (one per conjugate pair), constant first"""
    W = [w for w in itertools.product(range(-E, E+1), repeat=d) if next((v for v in w if v != 0), 1) > 0]
    W.sort(key=lambda w: (sum(map(abs, w)), w)); return np.array(W, int)

def design(F, X):
    Z = X @ F.T; return np.concatenate([np.cos(Z), np.sin(Z)[:, 1:]], 1)      # F[0] is the constant

def r2(y, p): return 1 - np.mean((y-p)**2)/np.var(y)

def ridge_cv(A, y, lams=(1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0), folds=5, seed=0):
    n = len(y); idx = np.random.default_rng(seed).permutation(n); parts = np.array_split(idx, folds); G = A.T @ A; b = A.T @ y; best = None
    for lam in lams:
        err = 0.
        for p in parts:
            tr = np.setdiff1d(idx, p); At = A[tr]; W = np.linalg.solve(At.T @ At + lam*len(tr)*np.eye(A.shape[1]), At.T @ y[tr]); err += np.sum((A[p] @ W - y[p])**2)
        if best is None or err < best[0]: best = (err, lam)
    lam = best[1]; return np.linalg.solve(G + lam*n*np.eye(A.shape[1]), b), lam

def fit_subset(F, mask, X, y, Xt, yt):
    Fm = F[mask]; A, At = design(Fm, X), design(Fm, Xt); W, lam = ridge_cv(A, y); return r2(yt, At @ W), r2(y, A @ W), lam

def profile(X, y, Xt, yt, E, max_features=1500):
    d = X.shape[1]; F = half_box(E, d)
    if len(F)*2 > max_features*2: raise ValueError("box too large")
    a = np.abs(F); l1 = a.sum(1); order = (a > 0).sum(1); region = (a >= E/2).all(1); corner = (a == E).all(1)
    out = dict(E=E, d=d, n_coeff=int((2*E+1)**d), n_train=len(y))
    out["by_path"] = [dict(k=k, r2_test=fit_subset(F, l1 <= k, X, y, Xt, yt)[0]) for k in range(0, d*E+1)]
    out["by_order"] = [dict(m=m, r2_test=fit_subset(F, order <= m, X, y, Xt, yt)[0]) for m in range(1, d+1)]
    full = fit_subset(F, np.ones(len(F), bool), X, y, Xt, yt); out["r2_box"], out["r2_box_train"], out["lam_box"] = full
    out["region_gain"] = full[0] - fit_subset(F, ~region | (l1 == 0), X, y, Xt, yt)[0]
    out["corner_gain"] = full[0] - fit_subset(F, ~corner | (l1 == 0), X, y, Xt, yt)[0]
    R = np.array([p["r2_test"] for p in out["by_path"]]); top = max(R.max(), 1e-12)
    out["path90"] = int(np.argmax(R >= 0.9*top)); out["path99"] = int(np.argmax(R >= 0.99*top))
    out["mean_path"] = float(np.sum(np.arange(len(R))[1:]*np.clip(np.diff(R), 0, None))/max(np.clip(np.diff(R), 0, None).sum(), 1e-12))   # signal-weighted path length
    return out

def quantile_map(X, Xref, xrange=0.5):
    out = np.empty_like(X, float)
    for j in range(X.shape[1]):
        s = np.sort(Xref[:, j]); q = np.searchsorted(s, X[:, j], side="right")/len(s); out[:, j] = (2*np.clip(q, 0.5/len(s), 1-0.5/len(s))-1)*np.pi*xrange
    return out
