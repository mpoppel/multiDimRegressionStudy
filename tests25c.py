"""nb25, Rule C: a data-driven coefficient set from cheap measurements on the training rows.

Measurements (training rows only):
  noise   : sigma^2 from nearest-neighbour differences of the target (difference-based estimator, k = 1: E[(y_i - y_nn(i))^2] / 2).
  E_thr_j : per feature, the largest frequency w <= W1D whose cos/sin pair lowers the residual of the 1D least-squares fit
            significantly when added to the lower frequencies: (RSS_{w-1} - RSS_w)/s^2 > 2 log K (universal-type threshold,
            K = 2 * W1D * d candidate coefficients); 0 if none.
  turns_j : number of turning points of the smoothed binned 1D mean of the target (cross-check for E_thr_j).
  nu      : mean dimension = sum of total Sobol indices of a gradient-boosting surrogate, under independent column permutations
            (product of the marginals; Jansen estimator). nu = 1 for an additive surrogate.
  H_jk    : Friedman's H^2 for every pair, from the surrogate's partial dependences on a subsample of HSUB rows.
  e_jk    : for the strongest pairs (H^2 >= 0.02, at most PAIRS_MAX), the interaction frequency e in {1,2,3} chosen by CV when the
            residual of the additive fit is fitted with that pair's mixed frequencies |w_j|, |w_k| <= e.
Rule C set for thresholds (h, tau): axes w_j <= max(1, E_thr_j); pairs with H_jk >= h at |w| <= e_jk; triples at |w| <= 1 among the
features of the selected pairs if nu - 1 >= tau. The thresholds are chosen on the exploration suite and evaluated on the held-out suite.
"""
import itertools, numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import HistGradientBoostingRegressor
from profile21 import design, r2
import tests22b as B

W1D, HSUB, PAIRS_MAX = 8, 150, 6
H_GRID = (0.02, 0.05, 0.1, 0.2, np.inf)
TAU_GRID = (0.1, 0.2, 0.4, np.inf)

def noise_var(X, y):
    nn = NearestNeighbors(n_neighbors=2).fit(X); idx = nn.kneighbors(X, return_distance=False)[:, 1]
    return float(np.mean((y - y[idx])**2)/2)

def e_threshold(X, y, d):
    """per feature: the largest w <= W1D whose frequency pair lowers the residual sum of squares of the 1D fit significantly when
    added to the frequencies below it: (RSS_{w-1} - RSS_w) / s^2 > 2 log K, with s^2 from the degree-W1D fit. An incremental test,
    because on the half-period input range neighbouring cosines and sines are strongly correlated and single coefficients are
    poorly determined."""
    K = 2*W1D*d; thr = 2*np.log(K); E = []
    for j in range(d):
        x = X[:, j]; cols = [np.ones_like(x)]; rss = []
        for w in range(0, W1D+1):
            if w: cols += [np.cos(w*x), np.sin(w*x)]
            A = np.stack(cols, 1); coef, *_ = np.linalg.lstsq(A, y, rcond=None); rss.append(float(np.sum((y - A @ coef)**2)))
        s2 = rss[-1]/(len(y) - (2*W1D + 1)); keep = 0
        for w in range(1, W1D+1):
            if (rss[w-1] - rss[w])/s2 > thr: keep = w
        E.append(keep)
    return E

def turning_points(X, y, bins=20):
    out = []
    for j in range(X.shape[1]):
        q = np.argsort(X[:, j]); m = np.array([b.mean() for b in np.array_split(y[q], bins)])
        m = np.convolve(m, np.ones(3)/3, mode="valid"); dm = np.sign(np.diff(m)); dm = dm[dm != 0]
        out.append(int(np.sum(dm[1:] != dm[:-1])))
    return out

def surrogate(X, y): return HistGradientBoostingRegressor(random_state=0).fit(X, y)

def mean_dimension(g, X, n=2000, seed=0):
    rng = np.random.default_rng(seed); m = min(n, len(X))
    perm = lambda: np.stack([rng.choice(X[:, j], m) for j in range(X.shape[1])], 1)
    A, Bm = perm(), perm(); fA = g.predict(A); V = np.var(np.r_[fA, g.predict(Bm)])
    if V <= 0: return 1.0, [0.0]*X.shape[1]
    ST = []
    for j in range(X.shape[1]):
        ABj = A.copy(); ABj[:, j] = Bm[:, j]; ST.append(float(np.mean((fA - g.predict(ABj))**2)/2/V))
    return float(np.sum(ST)), ST

def h_statistics(g, X, seed=0):
    """Friedman's H^2 for every pair; partial dependences on a subsample of HSUB rows, one batched prediction per pair."""
    rng = np.random.default_rng(seed); S = X[rng.choice(len(X), min(HSUB, len(X)), replace=False)]; m = len(S); d = X.shape[1]
    def pd_vals(cols):
        Z = np.repeat(S[None], m, 0)                      # Z[i] = S with the columns `cols` set to row i's values
        Z[:, :, cols] = S[:, None, cols]
        out = g.predict(Z.reshape(-1, d)).reshape(m, m).mean(1); return out - out.mean()
    single = [pd_vals([j]) for j in range(d)]; H = {}
    for j, k in itertools.combinations(range(d), 2):
        pjk = pd_vals([j, k]); den = np.sum(pjk**2)
        H[(j, k)] = float(np.sum((pjk - single[j] - single[k])**2)/den) if den > 0 else 0.0
    return H

def set_from(d, Eax, pairs, triples_feats):
    """frequency list (constant first, one per conjugate pair) for axes up to Eax[j], given pairs {(j,k): e}, triples at |w| <= 1."""
    W = [tuple([0]*d)]
    for j in range(d):
        for w in range(1, Eax[j] + 1): v = [0]*d; v[j] = w; W.append(tuple(v))
    for (j, k), e in pairs.items():
        for a in range(1, e+1):
            for b in [x for x in range(-e, e+1) if x != 0]:
                v = [0]*d; v[j] = a; v[k] = b; W.append(tuple(v))
    for S in itertools.combinations(sorted(triples_feats), 3):
        for rest in itertools.product((1, -1), repeat=2):
            v = [0]*d; v[S[0]] = 1; v[S[1]], v[S[2]] = rest; W.append(tuple(v))
    return np.array(list(dict.fromkeys(W)), int)

def interaction_bandwidth(X, y, Eax, pairs):
    """e in {1,2,3} per pair by CV on the residual of the additive fit (largest CV R^2; ties to smaller e)."""
    d = X.shape[1]; F0 = set_from(d, Eax, {}, ()); A0 = design(F0, X)
    coef = np.linalg.lstsq(A0.T @ A0 + 1e-3*len(y)*np.eye(A0.shape[1]), A0.T @ y, rcond=None)[0]; res = y - A0 @ coef
    out = {}
    for p in pairs:
        best = (-np.inf, 1)
        for e in (1, 2, 3):
            F = set_from(d, [0]*d, {p: e}, ()); M = B.SetRidge(F, X, res, X[:5], res[:5]); cv = M.fit(np.ones(len(F), bool))["cv_r2"]
            if cv > best[0] + 0.002: best = (cv, e)
        out[p] = best[1]
    return out

def light_cone_set(d, ax, order):
    """the spectrum of nb23b's S1L circuit: each feature alone up to frequency ax (axis register), plus every frequency in {-1,0,1}^d
    whose active features are at most three consecutive entries of `order` (light-cone register, two rounds after the encoding)."""
    W = [tuple([0]*d)] + [tuple(w if i == j else 0 for i in range(d)) for j in range(d) for w in range(1, ax+1)]
    for span in (2, 3):
        for s in range(d - span + 1):
            S = order[s:s+span]
            for k in range(2, span+1):
                for sub in itertools.combinations(S, k):
                    for signs in itertools.product((1, -1), repeat=k-1):
                        v = [0]*d; v[sub[0]] = 1
                        for f, sg in zip(sub[1:], signs): v[f] = sg
                        W.append(tuple(v))
    return np.array(list(dict.fromkeys(W)), int)

def rule_c(D_X, D_y, Xt, yt, d):
    """measurements + Rule C fits for every (h, tau) on the grid; returns (diag dict, rows)."""
    sig2 = noise_var(D_X, D_y); E_thr = e_threshold(D_X, D_y, d); turns = turning_points(D_X, D_y)
    g = surrogate(D_X, D_y); nu, ST = mean_dimension(g, D_X); H = h_statistics(g, D_X)
    strong = sorted([p for p in H if H[p] >= min(H_GRID)], key=lambda p: -H[p])[:PAIRS_MAX]
    Eax = [max(1, e) for e in E_thr]; e_pair = interaction_bandwidth(D_X, D_y, Eax, strong)
    diag = dict(noise_var=sig2, noise_ratio=sig2/float(np.var(D_y)), E_thr=E_thr, turns=turns, nu=nu, ST=ST,
                H_top=sorted(((float(v), [int(p[0]), int(p[1])]) for p, v in H.items()), reverse=True)[:6], e_pair={f"{p[0]}-{p[1]}": e for p, e in e_pair.items()})
    rows = []; cache = {}
    import tests23 as _T23                                                         # same ordering rule as nb23b
    orders = {"H2 order": _T23.light_cone_order(H, d) if d <= 9 else list(np.argsort([-ST[j] for j in range(d)])),
              "random order": list(np.random.default_rng([2312, d, len(D_y)]).permutation(d))}
    diag["light_cone_order"] = [int(j) for j in orders["H2 order"]]
    for oname, order in orders.items():
        for ax in (4, 8):
            F = light_cone_set(d, ax, [int(j) for j in order])
            r = B.SetRidge(F, D_X, D_y, Xt, yt).fit(np.ones(len(F), bool))
            rows.append(dict(family=f"light-cone ({oname})", param=f"ax={ax}", ax=ax, **r))
    for h in H_GRID:
        for tau in TAU_GRID:
            pairs = {p: e_pair[p] for p in strong if H[p] >= h}
            tri = {j for p in pairs for j in p} if (nu - 1 >= tau and len(pairs)) else set()
            F = set_from(d, Eax, pairs, tri); key = tuple(map(tuple, F))
            if key not in cache:
                M = B.SetRidge(F, D_X, D_y, Xt, yt); cache[key] = M.fit(np.ones(len(F), bool))
            r = cache[key]
            rows.append(dict(family="rule C", param=f"h={h} tau={tau}", h=float(h), tau=float(tau), n_pairs=len(pairs), n_triple_feats=len(tri), **r))
    return diag, rows
