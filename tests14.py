"""nb14: closing open points of the working note (12 Dec 2026).
  block_increments   where along the circuit the rank law loses directions (rank of the Jacobian restricted to blocks 0..l, and with one block left out)
  pattern_track      Adam on the exact grid with per-corner-pair diagnostics (error, |c|, private fraction) and effective rank: the cp3 trap
  shot_track         Adam with shot noise on every output and every derivative: when does a corner stop being trainable?
Custom results are cached as json in <results folder>/custom/ (results/nb14/custom)."""
from tests9 import *
from tests9 import _cached, _svd, _rank_kappa, _rows

# ------------------------------------------------------------------ A · where the directions are lost
def block_increments(c, draws=2, kind=None):
    """universal blocks only. Columns of the coefficient Jacobian grouped by block (th has shape (blocks, P)).
    gain[l] = rank(blocks 0..l) - rank(blocks 0..l-1)  (left to right), gain_r[l] = the same from the right,
    loo[l]  = rank(all) - rank(all but block l)        (directions only block l provides)."""
    c = {**c, "out": "fixed"}; kind = kind or c["init"]
    if c["block"] != "su": raise ValueError("block_increments needs universal blocks")
    def go():
        m = Circ(c); cj = CoefJac(m); out = []
        for s in range(draws):
            p, aux = m.init(np.random.default_rng([95, s]), kind); p = jax.tree_util.tree_map(jnp.asarray, p); aux = jax.tree_util.tree_map(jnp.asarray, aux)
            _, J, _ = cj(p, aux); nb, P = np.asarray(p["th"]).shape; Jb = J.reshape(J.shape[0], nb, P)
            rk = lambda cols: 0 if len(cols) == 0 else _rank_kappa(_svd(Jb[:, cols, :].reshape(J.shape[0], -1), compute_uv=False))[0]
            full = rk(list(range(nb)))
            left = [rk(list(range(l+1))) for l in range(nb)]; right = [rk(list(range(l, nb))) for l in range(nb)]
            loo = [full-rk([k for k in range(nb) if k != l]) for l in range(nb)]
            out.append(dict(full=full, left=left, right=right, loo=loo))
        return dict(rows=out, blocks=int(nb), P=int(P), N=int(m.N), coeffs=int(J.shape[0]), seq=[int(v) for v in np.asarray(m.A)[:, 0, :].argmax(1)] if hasattr(m, "A") else None)
    return _cached("incr", {"c": {k: c[k] for k in CORE}, "draws": draws, "kind": kind}, go)

# ------------------------------------------------------------------ B · per-corner-pair tracking (cp3 trap)
def pattern_track(c, seeds=20, steps=10000, every=250, lr=.01, kind=None):
    """as corner_track, but per corner pair (pattern '++', '+-', ...): error share, |c| and private fraction, plus the rank of the
    coefficient Jacobian at relative thresholds 1e-3 and 1e-6 and the share of the residual inside the span of directions above 1e-3."""
    kind = kind or c["init"]
    def go():
        m = Circ(c); cj = CoefJac(m); d, n = m.d, cj.n; X = jnp.asarray(tensor_grid(n, d))
        Y = np.stack([make_target(c, s)(np.asarray(X)) for s in range(seeds)])
        ini = [m.init(np.random.default_rng([1, s]), kind) for s in range(seeds)]; un = ravel_pytree(ini[0][0])[1]
        x0 = jnp.stack([ravel_pytree(jax.tree_util.tree_map(jnp.asarray, i[0]))[0] for i in ini]); A0 = stack([i[1] for i in ini]); Yj = jnp.asarray(Y)
        def chunk(x, mm, vv, t, ax, y):
            L = lambda x: jnp.mean((m.f(un(x), ax, X)-y)**2)/jnp.var(y); vg = jax.grad(L)
            def st(s, _):
                x, mm, vv, t = s; g = vg(x); t = t+1; mm = .9*mm+.1*g; vv = .999*vv+.001*g*g
                return (x-lr*(mm/(1-.9**t))/(jnp.sqrt(vv/(1-.999**t))+1e-8), mm, vv, t), None
            (x, mm, vv, t), _ = jax.lax.scan(st, (x, mm, vv, t), None, length=every); return x, mm, vv, t, L(x)
        ch = jax.jit(jax.vmap(chunk)); fg = jax.jit(lambda x, ax: m.f(un(x), ax, X))
        lossf = jax.jit(jax.vmap(lambda x, ax, y: jnp.mean((m.f(un(x), ax, X)-y)**2)/jnp.var(y)))
        Ty = [np.fft.fftn((y-y.mean()).reshape((n,)*d))[cj.idx]/n**d for y in Y]
        ks = np.where(cj.shell == "corner")[0]
        def diag(x, s):
            ax = jax.tree_util.tree_map(jnp.asarray, ini[s][1]); p = un(x); cv, J, owner = cj(p, ax)
            sv = _svd(J, compute_uv=False)
            F = np.fft.fftn(np.asarray(fg(x, ax)).reshape((n,)*d))[cj.idx]/n**d; e = np.abs(F-Ty[s])**2; pw = np.abs(Ty[s])**2; e[0] = 0; pw[0] = 0; tot = pw.sum()
            o = dict(rank_1e3=int((sv > 1e-3*sv[0]).sum()), rank_1e6=int((sv > 1e-6*sv[0]).sum()), coeffs=int(J.shape[0]))
            r = np.concatenate([[0.], np.sqrt(2)*(Ty[s][1:]-F[1:]).real, np.sqrt(2)*(Ty[s][1:]-F[1:]).imag])      # residual in the row basis of J
            Uc, sc_, _ = np.linalg.svd(J, full_matrices=False); ke = int((sc_ > 1e-3*sc_[0]).sum())
            o["resid_eff_share"] = float(np.sum((Uc[:, :ke].T @ r)**2)/max(np.sum(r**2), 1e-300))
            for k in ks:
                pt = cj.pat[k]; o[f"err_{pt}"] = float(e[k]/tot); o[f"absc_{pt}"] = float(np.hypot(*cv[owner == k])); o[f"rho_{pt}"] = private_fraction(J, owner, k)
                o[f"pow_{pt}"] = float(pw[k]/tot)
            return o
        hist = {s: [] for s in range(seeds)}; x = x0; mm = jnp.zeros_like(x); vv = jnp.zeros_like(x); t = jnp.zeros(seeds)
        l0 = np.asarray(lossf(x, A0, Yj))
        for s in range(seeds): hist[s].append(dict(step=0, loss=float(l0[s]), **diag(x[s], s)))
        for k in range(steps//every):
            x, mm, vv, t, l = ch(x, mm, vv, t, A0, Yj); l = np.asarray(l)
            for s in range(seeds): hist[s].append(dict(step=(k+1)*every, loss=float(l[s]), **diag(x[s], s)))
        return dict(hist=[hist[s] for s in range(seeds)])
    return _cached("ptrack", {"c": {k: c[k] for k in CORE}, "seeds": seeds, "steps": steps, "every": every, "lr": lr, "kind": kind}, go)

def pattern_table(cases, **kw):
    out = []
    for lab, c, kind in cases:
        r = pattern_track(c, kind=kind, **kw)
        for s, h in enumerate(r["hist"]):
            for x in h: out.append(dict(label=lab, d=c["d"], K=degree(c), arch=c["arch"], order=c["order"], init=kind, seed=s, **x))
    return pd.DataFrame(out)

# ------------------------------------------------------------------ C · training with shot noise
def shot_track(c, shots, seeds=6, steps=10000, every=500, lr=.01, kind=None):
    """Adam on the (2E+2)^d grid with shot noise. Model: every output f(x) is estimated from `shots` measurements of Z0
    (variance (1 - f^2)/shots), every derivative d f(x)/d theta_k from a separate estimate with variance 1/shots (a parameter-shift
    pair with shots/2 each, bounded). The gradient is the usual one built from these estimates, so it is unbiased; its noise falls like
    1/sqrt(shots * grid points). shots = 0 means no noise. Logged: exact loss, error share of the target corners, their |c|."""
    kind = kind or c["init"]; c = {**c, "out": "fixed"}
    def go():
        m = Circ(c); cj = CoefJac(m); d, n = m.d, cj.n; X = jnp.asarray(tensor_grid(n, d)); M = X.shape[0]
        Y = np.stack([make_target(c, s)(np.asarray(X)) for s in range(seeds)])
        ini = [m.init(np.random.default_rng([1, s]), kind) for s in range(seeds)]; un = ravel_pytree(ini[0][0])[1]
        x0 = jnp.stack([ravel_pytree(jax.tree_util.tree_map(jnp.asarray, i[0]))[0] for i in ini]); A0 = stack([i[1] for i in ini]); Yj = jnp.asarray(Y)
        S = float(shots)
        def chunk(x, mm, vv, t, key, ax, y):
            fx = lambda x: m.f(un(x), ax, X); vy = jnp.var(y)
            def st(s, _):
                x, mm, vv, t, key = s; key, k1, k2 = jax.random.split(key, 3)
                f, J = fx(x), jax.jacfwd(fx)(x)
                if S > 0:
                    f = f + jnp.sqrt(jnp.clip(1-f**2, 0, 1)/S)*jax.random.normal(k1, f.shape)
                    J = J + jax.random.normal(k2, J.shape)/jnp.sqrt(S)
                g = 2*((f-y) @ J)/M/vy; t = t+1; mm = .9*mm+.1*g; vv = .999*vv+.001*g*g
                return (x-lr*(mm/(1-.9**t))/(jnp.sqrt(vv/(1-.999**t))+1e-8), mm, vv, t, key), None
            (x, mm, vv, t, key), _ = jax.lax.scan(st, (x, mm, vv, t, key), None, length=every)
            return x, mm, vv, t, key, jnp.mean((fx(x)-y)**2)/vy
        ch = jax.jit(jax.vmap(chunk)); fg = jax.jit(lambda x, ax: m.f(un(x), ax, X))
        Ty = [np.fft.fftn((y-y.mean()).reshape((n,)*d))[cj.idx]/n**d for y in Y]; ks = np.where(cj.shell == "corner")[0]
        def diag(x, s):
            F = np.fft.fftn(np.asarray(fg(x, jax.tree_util.tree_map(jnp.asarray, ini[s][1]))).reshape((n,)*d))[cj.idx]/n**d
            pw = np.abs(Ty[s])**2; pw[0] = 0; e = np.abs(F-Ty[s])**2; e[0] = 0; kt = [k for k in ks if pw[k] > 1e-12*pw.sum()]
            return dict(err_target_corners=float(e[kt].sum()/pw[kt].sum()) if kt else np.nan, absc_corners=float(np.median(np.abs(F[ks]))))
        lossf = jax.jit(jax.vmap(lambda x, ax, y: jnp.mean((m.f(un(x), ax, X)-y)**2)/jnp.var(y)))
        hist = {s: [] for s in range(seeds)}; x = x0; mm = jnp.zeros_like(x); vv = jnp.zeros_like(x); t = jnp.zeros(seeds)
        key = jax.random.split(jax.random.PRNGKey(14), seeds); l0 = np.asarray(lossf(x, A0, Yj))
        for s in range(seeds): hist[s].append(dict(step=0, loss=float(l0[s]), **diag(x[s], s)))
        for k in range(steps//every):
            x, mm, vv, t, key, l = ch(x, mm, vv, t, key, A0, Yj); l = np.asarray(l)
            for s in range(seeds): hist[s].append(dict(step=(k+1)*every, loss=float(l[s]), **diag(x[s], s)))
        return dict(hist=[hist[s] for s in range(seeds)], grid=int(M), params=int(x0.shape[1]))
    return _cached("shot", {"c": {k: c[k] for k in CORE}, "shots": shots, "seeds": seeds, "steps": steps, "every": every, "lr": lr, "kind": kind}, go)

def shot_table(cases, budgets, **kw):
    out = []
    for lab, c, kind in cases:
        for S in budgets:
            r = shot_track(c, S, kind=kind, **kw)
            for s, h in enumerate(r["hist"]):
                for x in h: out.append(dict(label=lab, d=c["d"], K=degree(c), shots=S, seed=s, grid=r["grid"], params=r["params"], **x))
    return pd.DataFrame(out)

def corner_grad_at_start(c, seeds=6, kind="haar"):
    """median norm of the gradient of the target-relevant corner coefficient over parameters, on the starts shot_track uses (rng [1, s])."""
    c = {**c, "out": "fixed"}; m = Circ(c); cj = CoefJac(m); ks = np.where(cj.shell == "corner")[0]; g = []
    for s in range(seeds):
        p, aux = m.init(np.random.default_rng([1, s]), kind); p = jax.tree_util.tree_map(jnp.asarray, p); aux = jax.tree_util.tree_map(jnp.asarray, aux)
        _, J, owner = cj(p, aux); g.append(np.median([np.linalg.norm(J[owner == k]) for k in ks]))
    return float(np.median(g)), int(J.shape[1])
