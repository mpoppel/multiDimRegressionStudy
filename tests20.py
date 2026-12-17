"""nb20: real data. Layout x order x start on regression data with unknown spectrum.

Datasets (downloaded once): California housing (sklearn) and kin8nm (OpenML; robot-arm forward kinematics, features are joint angles).
Feature choice (fixed before the runs): the d features with the largest mutual information with the target on the training split.
Inputs: quantile-mapped on the training split to [-pi/2, pi/2] (half the circuit's period, no wrap-around). Target standardised on the training split.
Results are cached as json in <results folder>/custom/ (results/nb20/custom)."""
from mdlib import *
import mdlib as _md
from tests9 import _cached

def _use_certifi():
    """python.org Python on macOS ships without root certificates; point OpenSSL at certifi's CA bundle if nothing else is set.
    This keeps certificate verification on (it only supplies the trusted roots)."""
    import os
    if not os.environ.get("SSL_CERT_FILE"):
        try:
            import certifi; os.environ["SSL_CERT_FILE"] = certifi.where()
        except ImportError:
            pass

def load_data(name, d, n_train=1500, n_test=1500, split=0, xrange=0.5, mapping="quantile"):
    """mapping: "quantile" (features quantile-mapped to [-pi*xrange, pi*xrange]) or "raw" (feature values used as angles unchanged:
    keeps the band limit of targets that are trigonometric in the raw features, e.g. joint angles in radians)."""
    _use_certifi()
    def raw():
        if name == "california":
            from sklearn.datasets import fetch_california_housing
            df = fetch_california_housing(as_frame=True).frame; y = np.log(df.pop("MedHouseVal").to_numpy(float)); return df, y
        if name == "kin8nm":
            from sklearn.datasets import fetch_openml
            b = fetch_openml(name="kin8nm", version=1, as_frame=True); df = b.data.astype(float); y = np.asarray(b.target, float); return df, y
        if name == "stub":       # smoke tests only: synthetic data with an interaction term, no download
            r = np.random.default_rng(7); Z = r.normal(size=(4000, 6)); df = pd.DataFrame(Z, columns=[f"f{i}" for i in range(6)])
            return df, np.sin(Z[:, 0]) + np.cos(Z[:, 1])*Z[:, 2] + 0.3*Z[:, 0]*Z[:, 1]*Z[:, 3] + 0.1*r.normal(size=4000)
        raise ValueError(name)
    df, y = raw()
    rng = np.random.default_rng([20, split]); idx = rng.permutation(len(df)); tr, te = idx[:n_train], idx[n_train:n_train+n_test]
    from sklearn.feature_selection import mutual_info_regression
    mi = mutual_info_regression(df.iloc[tr].to_numpy(), y[tr], random_state=0)
    cols = [df.columns[i] for i in np.argsort(-mi)[:d]]
    Xr = df[cols].to_numpy(float)
    def qmap(col, ref):
        q = np.searchsorted(np.sort(ref), col, side="right")/len(ref); return (2*np.clip(q, 0.5/len(ref), 1-0.5/len(ref))-1)*np.pi*xrange
    X = Xr.copy() if mapping == "raw" else np.stack([qmap(Xr[:, j], Xr[tr, j]) for j in range(d)], 1)
    mu, sd = y[tr].mean(), y[tr].std()
    return dict(X=X[tr], y=(y[tr]-mu)/sd, Xt=X[te], yt=(y[te]-mu)/sd, features=cols, mi=[float(m) for m in np.sort(mi)[::-1][:d]])

def box_features(E, d, X):
    F = half_box(E, d); return F, np.concatenate([np.cos(X @ F.T), np.sin(X @ F.T)[:, 1:]], 1)

def fourier_ridge(E, d, data, lam=1e-3):
    """classical reference on the same box, and where its fitted power sits: share in the corners (all |w_j| = E) and in the corner region
    (all |w_j| >= E/2), and by interaction order (number of nonzero w_j)."""
    F, A = box_features(E, d, data["X"]); _, At = box_features(E, d, data["Xt"])
    W = np.linalg.solve(A.T @ A + lam*len(A)*np.eye(A.shape[1]), A.T @ data["y"])
    nF = len(F); a = W[:nF]; b = np.r_[0, W[nF:]]; pw = a**2 + b**2; pw[0] = 0; tot = pw.sum()
    absF = np.abs(F); corner = (absF == E).all(1); region = (absF >= E/2).all(1); order = (absF > 0).sum(1)
    return dict(r2_train=float(r2(data["y"], A @ W)), r2_test=float(r2(data["yt"], At @ W)),
                corner_share=float(pw[corner].sum()/tot), region_share=float(pw[region].sum()/tot),
                order_share={int(k): float(pw[order == k].sum()/tot) for k in range(1, d+1)})

def run_curve(c, data, kind="haar", seeds=5, lr=.01, steps=5000, every=250, label=""):
    """Adam (learning rate lr) on the data, one run per seed, start `kind`; test and train R^2 every `every` steps. Cached."""
    def go():
        m = make_model(c); ini = [m.init(np.random.default_rng([1, s]), kind) for s in range(seeds)]
        un = ravel_pytree(jax.tree_util.tree_map(jnp.asarray, ini[0][0]))[1]
        x = jnp.stack([ravel_pytree(jax.tree_util.tree_map(jnp.asarray, i[0]))[0] for i in ini]); A0 = stack([i[1] for i in ini])
        X, y, Xt, yt = (jnp.asarray(data[k]) for k in ("X", "y", "Xt", "yt"))
        def chunk(x, mm, vv, t, ax):
            L = lambda x: jnp.mean((m.f(un(x), ax, X)-y)**2)/jnp.var(y); vg = jax.grad(L)
            def st(s, _):
                x, mm, vv, t = s; g = vg(x); t = t+1; mm = .9*mm+.1*g; vv = .999*vv+.001*g*g
                return (x-lr*(mm/(1-.9**t))/(jnp.sqrt(vv/(1-.999**t))+1e-8), mm, vv, t), None
            (x, mm, vv, t), _ = jax.lax.scan(st, (x, mm, vv, t), None, length=every)
            return x, mm, vv, t, 1-jnp.mean((m.f(un(x), ax, X)-y)**2)/jnp.var(y), 1-jnp.mean((m.f(un(x), ax, Xt)-yt)**2)/jnp.var(yt)
        ch = jax.jit(jax.vmap(chunk))
        r0 = jax.jit(jax.vmap(lambda x, ax: (1-jnp.mean((m.f(un(x), ax, X)-y)**2)/jnp.var(y), 1-jnp.mean((m.f(un(x), ax, Xt)-yt)**2)/jnp.var(yt))))(x, A0)
        H = dict(step=[0], r2_train=[np.asarray(r0[0]).tolist()], r2_test=[np.asarray(r0[1]).tolist()])
        mm = jnp.zeros_like(x); vv = jnp.zeros_like(x); t = jnp.zeros(seeds)
        for k in range(steps//every):
            x, mm, vv, t, a, b = ch(x, mm, vv, t, A0)
            H["step"].append((k+1)*every); H["r2_train"].append(np.asarray(a).tolist()); H["r2_test"].append(np.asarray(b).tolist())
        return dict(hist=H, params=int(x.shape[1]))
    return _cached("data20", {"c": {k: c[k] for k in CORE}, "data": label, "kind": kind, "seeds": seeds, "lr": lr, "steps": steps, "every": every}, go)

def curve_summary(r, frac=0.99):
    """per seed: final test R^2, best test R^2, and steps until test R^2 first reaches frac * (own final), or the budget."""
    H = r["hist"]; st = np.asarray(H["step"]); te = np.asarray(H["r2_test"]); tr = np.asarray(H["r2_train"]); out = []
    for s in range(te.shape[1]):
        fin = te[-1, s]; ok = np.where(te[:, s] >= frac*fin)[0] if fin > 0 else []
        out.append(dict(seed=s, r2_test=float(fin), r2_test_best=float(te[:, s].max()), r2_train=float(tr[-1, s]), t99=float(st[ok[0]]) if len(ok) else float(st[-1])))
    return pd.DataFrame(out)
