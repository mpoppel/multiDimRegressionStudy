"""nb19: helpers for (A) generic ranks of the circuits of the missing-share sweep and (C2) training on real data.

Everything else in nb19 runs through mdlib's own cells (run_cells / load), so caches from nb14-D are reused.
Custom results are cached as json in <results folder>/custom/ (results/nb19/custom)."""
from mdlib import *
import mdlib as _md
from tests9 import _cached

# ------------------------------------------------------------------ (A) generic rank of a cell's circuit
def gen_rank(c, seed=0, tol=1e-9):
    """rank of the output Jacobian (with scale and bias, as nb9-D) on the cell's training points at one Haar start.
    Generic rank = rank at a Haar start with probability one (Lemma generic); the +2 of scale and bias is removed by the caller if wanted."""
    def go():
        m = make_model(c); p, aux = m.init(np.random.default_rng([1, seed]), "haar")
        X = jnp.asarray(train_x(c)); x, un = ravel_pytree(p); ax = {k: jnp.asarray(v) for k, v in aux.items()}
        J = np.asarray(jax.jit(jax.jacfwd(lambda x: m.f(un(x), ax, X)))(x)); s = np.linalg.svd(J, compute_uv=False)
        return dict(rank=int((s > tol*s[0]).sum()), rank_1e3=int((s > 1e-3*s[0]).sum()), params=int(x.size), points=int(len(X)), n_coeff=int((2*degree(c)+1)**c["d"]))
    return _cached("rank19", {"cell": cell_id(c), "seed": seed, "tol": tol}, go)

def box_rank(c, seed=0, tol=1e-9):
    """rank of the Jacobian of the coefficients inside the target's box {-K..K}^d (with scale and bias), for a circuit with
    E = K + extra encodings per feature: how many of the target's coefficients the over-covering circuit can move independently."""
    def go():
        m = make_model(c); p, aux = m.init(np.random.default_rng([1, seed]), "haar"); d, K = c["d"], degree(c); E = K + c["extra"]; n = 2*E+2
        if n**d > 20000: return dict(box_rank=None, n_coeff=int((2*K+1)**d))
        X = jnp.asarray(tensor_grid(n, d)); x, un = ravel_pytree(p); ax = {k: jnp.asarray(v) for k, v in aux.items()}
        J = np.asarray(jax.jit(jax.jacfwd(lambda x: m.f(un(x), ax, X)))(x)).reshape((n,)*d + (-1,))
        C = np.fft.fftn(J, axes=tuple(range(d)))/n**d
        k = np.fft.fftfreq(n, 1/n).round().astype(int); G = np.stack(np.meshgrid(*[k]*d, indexing="ij"), -1)
        Cb = C[(np.abs(G) <= K).all(-1)]; s = np.linalg.svd(np.concatenate([Cb.real, Cb.imag]), compute_uv=False)
        return dict(box_rank=int((s > tol*s[0]).sum()), n_coeff=int((2*K+1)**d), params=int(x.size))
    return _cached("boxrank19", {"cell": cell_id(c), "seed": seed, "tol": tol}, go)

# ------------------------------------------------------------------ (C2) real data
CAL_FEATURES = ["Latitude", "Longitude", "MedInc", "HouseAge"]
def california(d, n_train=2000, n_test=2000, split=0, xrange=0.5):
    """California housing (sklearn; downloaded once to the sklearn data folder). The first d of CAL_FEATURES, each mapped through its
    training-set quantiles to [-pi*xrange, pi*xrange] (xrange 0.5 keeps the data away from the circuit's period), target log house value,
    standardised on the training set. Fixed subsample per split."""
    from sklearn.datasets import fetch_california_housing
    df = fetch_california_housing(as_frame=True).frame
    rng = np.random.default_rng([19, split]); idx = rng.permutation(len(df)); tr, te = idx[:n_train], idx[n_train:n_train+n_test]
    Xr = df[CAL_FEATURES[:d]].to_numpy(float); y = np.log(df["MedHouseVal"].to_numpy(float))
    def qmap(col, ref):
        q = np.searchsorted(np.sort(ref), col, side="right")/len(ref); return (2*np.clip(q, 0.5/len(ref), 1-0.5/len(ref))-1)*np.pi*xrange
    X = np.stack([qmap(Xr[:, j], Xr[tr, j]) for j in range(d)], 1)
    mu, sd = y[tr].mean(), y[tr].std()
    return X[tr], (y[tr]-mu)/sd, X[te], (y[te]-mu)/sd

def fourier_lsq(E, d, X, y, Xt, yt, lam=0.0):
    """classical reference: least squares (min-norm, or ridge with lam) on every Fourier feature of the box {-E..E}^d."""
    F = half_box(E, d); ph = lambda X: np.concatenate([np.cos(X @ F.T), np.sin(X @ F.T)[:, 1:]], 1)
    A = ph(X)
    if lam > 0: W = np.linalg.solve(A.T @ A + lam*len(X)*np.eye(A.shape[1]), A.T @ y)
    else: W = np.linalg.lstsq(A, y, rcond=1e-10)[0]
    return dict(r2_train=float(r2(y, A @ W)), r2_test=float(r2(yt, ph(Xt) @ W)), features=int(A.shape[1]))

def run_data(c, data, seeds=5, lrs=(0.003, 0.01, 0.03), steps=3000, label=""):
    """train the model of cell c on fixed data (X, y, Xt, yt) with Adam, one run per (seed, lr); cached by cell id and data label."""
    X, y, Xt, yt = data
    def go():
        model = make_model(c); ini = [model.init(np.random.default_rng([1, s])) for s in range(seeds)]
        runs = [(i, lr) for lr in lrs for i in range(seeds)]
        P = sum(np.size(a) for a in jax.tree_util.tree_leaves(ini[0][0])); N = getattr(model, "N", 2)
        (bp, bl, cv, g0), inner = fit_first_order(model, "adam", stack([ini[i][0] for i, _ in runs]), stack([ini[i][1] for i, _ in runs]),
              jnp.asarray(X), jnp.asarray(np.stack([y]*len(runs))), jnp.array([lr for _, lr in runs]), steps, n_chunk(P, len(X), N, False))
        f = jax.jit(model.f); out = []
        for j, (i, lr) in enumerate(runs):
            p, ax = take(bp, j), jax.tree_util.tree_map(jnp.asarray, ini[i][1])
            out.append(dict(seed=i, lr=lr, r2_train=float(1-np.asarray(bl)[j]), r2_test=float(r2(yt, np.asarray(f(p, ax, jnp.asarray(Xt)))))))
        return dict(params=int(P), runs=out)
    return _cached("data19", {"cell": cell_id(c), "data": label, "seeds": seeds, "lrs": list(lrs), "steps": steps}, go)

def best_lr_table(r):
    """per seed, the run at the learning rate with the best median training R^2 (as mdlib's load does)."""
    R = pd.DataFrame(r["runs"]); lr = R.groupby("lr").r2_train.median().idxmax(); return R[R.lr == lr]

# ------------------------------------------------------------------ (T) the trade-off: start, layout, order, at long corner paths
def _corner_index(d, E, n):
    """grid indices of the 2^d corners (E s) and a label '+-+' per corner (first sign normalised to +: one label per conjugate pair)."""
    out = {}
    for s in itertools.product([1, -1], repeat=d):
        lab = "".join("+" if v*s[0] > 0 else "-" for v in s)
        out.setdefault(lab, []).append(tuple((E*v) % n for v in s))
    return out
def start_corners(c, kind, seeds=6):
    """|c| of every corner pair of the target box (degree K) at the start (median over seeds), raw output (no scale/bias), on the circuit's grid (degree K+extra)."""
    def go():
        m = make_model(c); d = c["d"]; K = degree(c); E = K+c["extra"]; n = 2*E+2
        X = jnp.asarray(tensor_grid(n, d)); f = jax.jit(m.raw); idx = _corner_index(d, K, n); out = {k: [] for k in idx}     # corners of the TARGET box (K), on the circuit grid (E)
        for s in range(seeds):
            p, aux = m.init(np.random.default_rng([1, s]), kind)
            y = np.asarray(f(jax.tree_util.tree_map(jnp.asarray, p), jax.tree_util.tree_map(jnp.asarray, aux), X)); C = np.fft.fftn(y.reshape((n,)*d))/n**d
            for k, ii in idx.items(): out[k].append(float(abs(C[ii[0]])))
        return dict(median={k: float(np.median(v)) for k, v in out.items()}, all=out)
    return _cached("start19", {"c": {k: c[k] for k in CORE}, "kind": kind, "seeds": seeds, "corners": "target"}, go)

def corner_escape(c, seeds=6, steps=50000, every=500, lr=.01, kind="haar", th=1e-2):
    """Adam on a corner target (ridge, antiridge, cpN) on the exact grid, output fixed. Logs, every `every` steps, the error share of each
    corner pair the target contains (|c - c*|^2 / |c*|^2) and |c| of every corner pair. Stops early once every run has every target pair
    below th for 3 checkpoints. Learned = error < 0.1 (as nb16/nb18)."""
    c = {**c, "out": "fixed"}
    def go():
        m = Circ(c); d = c["d"]; K = degree(c); E = K+c["extra"]; n = 2*E+2; Xn = tensor_grid(n, d); X = jnp.asarray(Xn); idx = _corner_index(d, K, n)     # target corners at K
        Y = np.stack([make_target(c, s)(Xn) for s in range(seeds)])
        TC = [{k: (np.fft.fftn(y.reshape((n,)*d))/n**d)[ii[0]] for k, ii in idx.items()} for y in Y]
        tgt = [k for k in idx if abs(TC[0][k]) > 1e-9]
        ini = [m.init(np.random.default_rng([1, s]), kind) for s in range(seeds)]; un = ravel_pytree(jax.tree_util.tree_map(jnp.asarray, ini[0][0]))[1]
        x = jnp.stack([ravel_pytree(jax.tree_util.tree_map(jnp.asarray, i[0]))[0] for i in ini]); A0 = stack([i[1] for i in ini]); Yj = jnp.asarray(Y)
        def chunk(x, mm, vv, t, ax, y):
            L = lambda x: jnp.mean((m.raw(un(x), ax, X)-y)**2)/jnp.var(y); vg = jax.grad(L)
            def st(s, _):
                x, mm, vv, t = s; g = vg(x); t = t+1; mm = .9*mm+.1*g; vv = .999*vv+.001*g*g
                return (x-lr*(mm/(1-.9**t))/(jnp.sqrt(vv/(1-.999**t))+1e-8), mm, vv, t), None
            (x, mm, vv, t), _ = jax.lax.scan(st, (x, mm, vv, t), None, length=every)
            return x, mm, vv, t, m.raw(un(x), ax, X)
        ch = jax.jit(jax.vmap(chunk)); f0 = jax.jit(jax.vmap(lambda x, ax: m.raw(un(x), ax, X)))
        def diag(F):
            C = np.fft.fftn(np.asarray(F).reshape((seeds,)+(n,)*d), axes=tuple(range(1, d+1)))/n**d
            err = {k: [float(abs(C[(s,)+idx[k][0]]-TC[s][k])**2/abs(TC[s][k])**2) for s in range(seeds)] for k in tgt}
            size = {k: [float(abs(C[(s,)+ii[0]])) for s in range(seeds)] for k, ii in idx.items()}
            return err, size
        e, a = diag(f0(x, A0)); H = dict(step=[0], err=[e], absc=[a])
        mm = jnp.zeros_like(x); vv = jnp.zeros_like(x); t = jnp.zeros(seeds); done = 0
        for k in range(steps//every):
            x, mm, vv, t, F = ch(x, mm, vv, t, A0, Yj); e, a = diag(F)
            H["step"].append((k+1)*every); H["err"].append(e); H["absc"].append(a)
            done = done+1 if all(max(v) < th for v in e.values()) else 0
            if done >= 3: break
        return dict(hist=H, targets=tgt, params=int(x.shape[1]), steps_run=H["step"][-1])
    return _cached("esc19", {"c": {k: c[k] for k in CORE}, "seeds": seeds, "steps": steps, "every": every, "lr": lr, "kind": kind, "corners": "target"}, go)

def escape_table19(r, th=.1):
    """one row per (seed, target pair): steps until the pair's error < th (censored at the last step), and its |c| at the start."""
    H = r["hist"]; st = np.asarray(H["step"]); out = []
    for k in r["targets"]:
        E = np.array([h[k] for h in H["err"]]); A = np.array([h[k] for h in H["absc"]])
        for s in range(E.shape[1]):
            ok = np.where(E[:, s] < th)[0]
            out.append(dict(pair=k, seed=s, t=float(st[ok[0]]) if len(ok) else float(st[-1]), learned=bool(len(ok)), absc0=float(A[0, s]), absc_end=float(A[-1, s])))
    return pd.DataFrame(out)

def switch_bound(c, kind, seeds=4):
    """Proposition (switch bound): with every encoding on one shared qubit q, the corner c_{Es} comes from exactly one ket and one bra path in the
    Z_q eigenbasis, and |c_{Es}| <= prod over switch blocks l of ||P_{b'} M_l P_b|| * ||P_{a'} M_l P_a|| (bra path b = s, ket path a = -s along the
    encoding sequence; M_l = block after encoding l in the frame where the encodings are diagonal). Returns measured |c| and the bound per corner pair."""
    def go():
        m = Circ({**c, "out": "fixed"}); d = c["d"]; E = degree(c)+c["extra"]; n = 2*E+2; X = jnp.asarray(tensor_grid(n, d)); f = jax.jit(m.raw)
        if len(set(np.asarray(m.q).ravel().tolist())) != 1: raise ValueError("switch_bound needs one shared encoded qubit")
        seq = [int(np.asarray(m.A)[l, 0].argmax()) for l in range(m.L)]; H = np.asarray(m.H); q = int(np.asarray(m.q)[0, 0]); zq = np.asarray(m.bits)[:, q]
        P = {1: np.diag((zq > 0)*1.), -1: np.diag((zq < 0)*1.)}; out = []
        for sd in range(seeds):
            p, aux = m.init(np.random.default_rng([1, sd]), kind); pj = jax.tree_util.tree_map(jnp.asarray, p); aj = jax.tree_util.tree_map(jnp.asarray, aux)
            B = np.asarray(m.blocks(pj, aj)); M = [H @ B[l] @ H for l in range(1, m.L)]
            y = np.asarray(f(pj, aj, X)); C = np.fft.fftn(y.reshape((n,)*d))/n**d
            for s in itertools.product([1, -1], repeat=d):
                if s[0] < 0: continue
                sig = [s[j] for j in seq]; bound = 1.0; nsw = 0
                for l in range(m.L-1):
                    if sig[l] != sig[l+1]:
                        nsw += 1
                        for g in (1, -1): bound *= float(np.linalg.norm(P[g*sig[l+1]] @ M[l] @ P[g*sig[l]], 2))
                out.append(dict(seed=sd, pattern="".join("+" if v > 0 else "-" for v in s), switches=nsw, absc=float(abs(C[tuple((E*v) % n for v in s)])), bound=bound))
        return dict(rows=out)
    return pd.DataFrame(_cached("sb19", {"c": {k: c[k] for k in CORE}, "kind": kind, "seeds": seeds}, go)["rows"])
