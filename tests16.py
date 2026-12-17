"""nb16: how does the time to learn the top coefficient grow with path length? (1D circuits, target 'ridge')
  escape_track(c, ...)  Adam on the grid of 2E+2 points; every `every` steps logs loss, error of the top coefficient c_E and |c_E|.
                        Stops early once every seed's top-coefficient error has stayed below 0.01 for 3 checkpoints.
  escape_times(r)       per seed: first step with error < 0.1 (learned), or the last step run (censored).
  censored_fit(...)     log-normal accelerated-failure-time fit with censoring: log10 t ~ N(a + b*z, s), z = K or log10 K.
Cached as json under <results folder>/custom (name 'esc')."""
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
from tests9 import *
from tests9 import _cached
import mdlib

def escape_track(c, seeds=10, steps=300000, every=500, lr=.01, kind="haar"):
    c = {**c, "out": "fixed"}; assert c["d"] == 1
    def go():
        m = Circ(c); E = m.E; n = 2*E+2; X = jnp.asarray(tensor_grid(n, 1))
        Y = np.stack([make_target(c, s)(np.asarray(tensor_grid(n, 1))) for s in range(seeds)])
        ini = [m.init(np.random.default_rng([1, s]), kind) for s in range(seeds)]; un = ravel_pytree(jax.tree_util.tree_map(jnp.asarray, ini[0][0]))[1]
        x = jnp.stack([ravel_pytree(jax.tree_util.tree_map(jnp.asarray, i[0]))[0] for i in ini]); A0 = stack([i[1] for i in ini]); Yj = jnp.asarray(Y)
        def chunk(x, mm, vv, t, ax, y):
            L = lambda x: jnp.mean((m.raw(un(x), ax, X)-y)**2)/jnp.var(y); vg = jax.grad(L)
            def st(s, _):
                x, mm, vv, t = s; g = vg(x); t = t+1; mm = .9*mm+.1*g; vv = .999*vv+.001*g*g
                return (x-lr*(mm/(1-.9**t))/(jnp.sqrt(vv/(1-.999**t))+1e-8), mm, vv, t), None
            (x, mm, vv, t), _ = jax.lax.scan(st, (x, mm, vv, t), None, length=every)
            f = m.raw(un(x), ax, X); return x, mm, vv, t, jnp.mean((f-y)**2)/jnp.var(y), f
        ch = jax.jit(jax.vmap(chunk))
        f0 = jax.jit(jax.vmap(lambda x, ax: m.raw(un(x), ax, X)))
        TyE = np.array([np.fft.fft(y-y.mean())[E]/n for y in Y])
        def top(F):
            cE = np.fft.fft(np.asarray(F), axis=1)[:, E]/n; return np.abs(cE-TyE)**2/np.abs(TyE)**2, np.abs(cE)
        e, a = top(f0(x, A0)); l0 = np.asarray(jax.vmap(lambda x, ax, y: jnp.mean((m.raw(un(x), ax, X)-y)**2)/jnp.var(y))(x, A0, Yj))
        H = dict(step=[0], loss=[l0.tolist()], err_top=[e.tolist()], absc_top=[a.tolist()])
        mm = jnp.zeros_like(x); vv = jnp.zeros_like(x); t = jnp.zeros(seeds); done = 0
        for k in range(steps//every):
            x, mm, vv, t, l, F = ch(x, mm, vv, t, A0, Yj); e, a = top(F)
            H["step"].append((k+1)*every); H["loss"].append(np.asarray(l).tolist()); H["err_top"].append(e.tolist()); H["absc_top"].append(a.tolist())
            done = done+1 if (e < 1e-2).all() else 0
            if done >= 3: break
        return dict(hist=H, params=int(x.shape[1]), steps_run=H["step"][-1])
    return _cached("esc", {"c": {k: c[k] for k in CORE}, "seeds": seeds, "steps": steps, "every": every, "lr": lr, "kind": kind}, go)

def escape_times(r, th=.1):
    H = r["hist"]; st = np.asarray(H["step"]); E = np.asarray(H["err_top"]); A = np.asarray(H["absc_top"]); out = []
    for s in range(E.shape[1]):
        ok = np.where(E[:, s] < th)[0]
        # growth of |c_E| over the last third of the run (decades per 10^4 steps), for runs that did not learn
        i0 = int(len(st)*2/3); gr = (np.log10(A[-1, s]+1e-300)-np.log10(A[i0, s]+1e-300))/max(st[-1]-st[i0], 1)*1e4
        out.append(dict(seed=s, t=float(st[ok[0]]) if len(ok) else float(st[-1]), learned=bool(len(ok)), absc0=float(A[0, s]),
                        absc_end=float(A[-1, s]), growth_last_third=float(gr)))
    return pd.DataFrame(out)

def km_median(t, learned):
    """Kaplan-Meier median of the time to learn (censored at the last step for runs that did not learn); nan if fewer than half learn."""
    t, d = np.asarray(t, float), np.asarray(learned, bool); S = 1.0
    for u in np.unique(t[d]):
        at = (t >= u).sum(); S *= 1-((t == u) & d).sum()/at
        if S <= .5: return float(u)
    return np.nan

def censored_fit(t, learned, z):
    """log10 t ~ N(a + b z, s): maximum likelihood with right-censoring. Returns a, b, s, log-likelihood."""
    y, d, z = np.log10(np.asarray(t, float)), np.asarray(learned, bool), np.asarray(z, float)
    def nll(p):
        a, b, ls = p; s = np.exp(ls); mu = a+b*z
        return -(norm.logpdf(y[d], mu[d], s).sum()+norm.logsf(y[~d], mu[~d], s).sum())
    A = np.vstack([np.ones_like(z), z]).T; a0, b0 = np.linalg.lstsq(A, y, rcond=None)[0]
    r = minimize(nll, [a0, b0, np.log(.3)], method="Nelder-Mead", options=dict(maxiter=20000, xatol=1e-8, fatol=1e-10))
    a, b, ls = r.x; return dict(a=a, b=b, s=float(np.exp(ls)), loglik=-r.fun)
