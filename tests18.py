"""nb18: escape-time scaling and precision, with the start corner controlled inside the Haar family (1D ancilla, target 'ridge').

  pool_corners(K, n, key0)       |c_K| at n Haar starts (rng keys [key0, i]); no training. Cached.
  pick(pool, quantiles, per)     keys of the `per` pool starts nearest to each quantile of log10|c_K(0)| (distinct keys).
  escape_keys(c, keys, ...)      Adam from the Haar starts with the given keys; logs loss, top-coefficient error and |c_K| every `every`
                                 steps; with log_x=True also the parameter vector and the top-coefficient gradient (running precision),
                                 for the float64 reference pass. Early stop once every run has learned (error < 0.01 for 3 checkpoints).
  reference_keys(c, keys, r)     float64 only: top-coefficient gradient at every logged parameter vector of run r.
  escape_times18(r, keys)        per run: first step with top-coefficient error < 0.1 (learned) or last step (censored).
Run in either precision: MDLIB_FP32=1 before import switches the engine to float32 (separate process; see __main__).
Results are cached as json under <results folder>/custom, with the precision in the key."""
import os, json
import numpy as np, pandas as pd
from tests9 import *
from tests9 import _cached
import mdlib
PREC = "fp32" if mdlib.FP32 else "fp64"

def _cfg(K):
    return {**cell(d=1, K=K, arch="ancilla", target="ridge"), "out": "fixed"}

def pool_corners(K, n=2000, key0=11):
    def go():
        c = _cfg(K); m = Circ(c); E = m.E; N = 2*E+2; X = jnp.asarray(tensor_grid(N, 1))
        f = jax.jit(lambda p, ax: m.raw(p, ax, X)); out = []
        for i in range(n):
            p, ax = m.init(np.random.default_rng([key0, i]), "haar")
            F = np.fft.fft(np.asarray(f(jax.tree_util.tree_map(jnp.asarray, p), jax.tree_util.tree_map(jnp.asarray, ax)), np.float64))/N
            out.append(float(abs(F[E])))
        return dict(K=K, key0=key0, absc0=out)
    r = _cached("pool", {"K": K, "n": n, "key0": key0, "prec": "fp64"}, go)
    return pd.DataFrame(dict(K=K, key=[[r["key0"], i] for i in range(len(r["absc0"]))], absc0=r["absc0"]))

def pick(pool, quantiles, per):
    lg = np.log10(np.maximum(pool.absc0.values, 1e-300)); used = set(); rows = []
    for q in quantiles:
        target = np.quantile(lg, q); order = np.argsort(np.abs(lg-target)); k = 0
        for i in order:
            if i in used: continue
            used.add(i); rows.append(dict(K=int(pool.K.iloc[0]), q=q, key=list(pool.key.iloc[i]), absc0=float(pool.absc0.iloc[i]))); k += 1
            if k == per: break
    return pd.DataFrame(rows)

def escape_keys(K, keys, steps=300000, every=500, lr=.01, log_x=False):
    keys = [list(map(int, k)) for k in keys]
    def go():
        c = _cfg(K); m = Circ(c); E = m.E; n = 2*E+2; X = jnp.asarray(tensor_grid(n, 1)); S = len(keys)
        Y = np.stack([make_target(c, 0)(np.asarray(tensor_grid(n, 1)))]*S)        # same target for every run (ridge: c_K = 1)
        ini = [m.init(np.random.default_rng(k), "haar") for k in keys]; un = ravel_pytree(jax.tree_util.tree_map(jnp.asarray, ini[0][0]))[1]
        x = jnp.stack([ravel_pytree(jax.tree_util.tree_map(jnp.asarray, i[0]))[0] for i in ini]); A0 = stack([i[1] for i in ini]); Yj = jnp.asarray(Y)
        def chunk(x, mm, vv, t, ax, y):
            L = lambda x: jnp.mean((m.raw(un(x), ax, X)-y)**2)/jnp.var(y); vg = jax.grad(L)
            def st(s, _):
                x, mm, vv, t = s; g = vg(x); t = t+1; mm = .9*mm+.1*g; vv = .999*vv+.001*g*g
                return (x-lr*(mm/(1-.9**t))/(jnp.sqrt(vv/(1-.999**t))+1e-8), mm, vv, t), None
            (x, mm, vv, t), _ = jax.lax.scan(st, (x, mm, vv, t), None, length=every)
            return x, mm, vv, t, jnp.mean((m.raw(un(x), ax, X)-y)**2)/jnp.var(y), m.raw(un(x), ax, X)
        ch = jax.jit(jax.vmap(chunk)); f0 = jax.jit(jax.vmap(lambda x, ax: m.raw(un(x), ax, X)))
        ph = jnp.exp(-1j*E*X[:, 0])/n
        tg = jax.jit(jax.vmap(lambda x, ax: ph @ jax.jacfwd(lambda x: m.raw(un(x), ax, X))(x)))
        lg_ = jax.jit(jax.vmap(lambda x, ax, y: jax.grad(lambda x: jnp.mean((m.raw(un(x), ax, X)-y)**2)/jnp.var(y))(x)))
        TyE = np.array([np.fft.fft(np.asarray(y, np.float64)-np.mean(y))[E]/n for y in Y])
        def top(F):
            cE = np.fft.fft(np.asarray(F, np.float64), axis=1)[:, E]/n; return np.abs(cE-TyE)**2/np.abs(TyE)**2, np.abs(cE)
        e, a = top(f0(x, A0))
        H = dict(step=[0], err_top=[e.tolist()], absc_top=[a.tolist()])
        if log_x:
            g = np.asarray(tg(x, A0), np.complex128); H["x"] = [np.asarray(x, np.float64).tolist()]; H["ga"] = [[g.real.tolist(), g.imag.tolist()]]
            H["gl"] = [np.asarray(lg_(x, A0, Yj), np.float64).tolist()]
        mm = jnp.zeros_like(x); vv = jnp.zeros_like(x); t = jnp.zeros(S, x.dtype); done = 0
        for k in range(steps//every):
            x, mm, vv, t, l, F = ch(x, mm, vv, t, A0, Yj); e, a = top(F)
            H["step"].append((k+1)*every); H["err_top"].append(e.tolist()); H["absc_top"].append(a.tolist())
            if log_x:
                g = np.asarray(tg(x, A0), np.complex128); H["x"].append(np.asarray(x, np.float64).tolist()); H["ga"].append([g.real.tolist(), g.imag.tolist()])
                H["gl"].append(np.asarray(lg_(x, A0, Yj), np.float64).tolist())
            done = done+1 if (e < 1e-2).all() else 0
            if done >= 3: break
        return dict(prec=PREC, hist=H, steps_run=H["step"][-1], params=int(x.shape[1]))
    return _cached("esc18", {"K": K, "keys": keys, "steps": steps, "every": every, "lr": lr, "log_x": log_x, "prec": PREC}, go)

def escape_times18(r, keys, th=.1):
    H = r["hist"]; st = np.asarray(H["step"]); E = np.asarray(H["err_top"]); A = np.asarray(H["absc_top"]); out = []
    for s in range(E.shape[1]):
        ok = np.where(E[:, s] < th)[0]
        out.append(dict(key=str(keys[s]), t=float(st[ok[0]]) if len(ok) else float(st[-1]), learned=bool(len(ok)),
                        absc0=float(A[0, s]), absc_end=float(A[-1, s])))
    return pd.DataFrame(out)

def reference_keys(K, keys, r):
    """float64 top-coefficient gradient and loss gradient at every logged parameter vector of run r. Returns the steps and arrays
    (checkpoints, runs, P): logged top gradient, reference top gradient, logged loss gradient, reference loss gradient."""
    assert PREC == "fp64"
    c = _cfg(K); m = Circ(c); E = m.E; n = 2*E+2; X = jnp.asarray(tensor_grid(n, 1))
    ini = [m.init(np.random.default_rng(list(map(int, k))), "haar") for k in keys]; un = ravel_pytree(jax.tree_util.tree_map(jnp.asarray, ini[0][0]))[1]
    A0 = stack([i[1] for i in ini]); ph = jnp.exp(-1j*E*X[:, 0])/n
    tg = jax.jit(jax.vmap(lambda x, ax: ph @ jax.jacfwd(lambda x: m.raw(un(x), ax, X))(x)))
    Y = jnp.asarray(np.stack([make_target(c, 0)(np.asarray(tensor_grid(n, 1)))]*len(keys)))
    lg_ = jax.jit(jax.vmap(lambda x, ax, y: jax.grad(lambda x: jnp.mean((m.raw(un(x), ax, X)-y)**2)/jnp.var(y))(x)))
    H = r["hist"]; G = []; R = []; GL = []; RL = []
    for xs, ga, gl in zip(H["x"], H["ga"], H["gl"]):
        G.append(np.asarray(ga[0])+1j*np.asarray(ga[1])); R.append(np.asarray(tg(jnp.asarray(xs), A0)))
        GL.append(np.asarray(gl)); RL.append(np.asarray(lg_(jnp.asarray(xs), A0, Y)))
    return np.asarray(H["step"]), np.stack(G), np.stack(R), np.stack(GL), np.stack(RL)

def load_run(K, keys, steps=300000, every=500, lr=.01, log_x=False, prec="fp32"):
    """read a cached escape_keys result of the other precision (written by the float32 process), by the same cache key."""
    import hashlib, pathlib, tests9
    payload = {"K": K, "keys": [list(map(int, k)) for k in keys], "steps": steps, "every": every, "lr": lr, "log_x": log_x, "prec": prec}
    key = hashlib.sha1(json.dumps({"v": tests9.VERSION, "n": "esc18", **payload}, sort_keys=True, default=list).encode()).hexdigest()[:14]
    return json.loads((pathlib.Path(mdlib.RESULTS)/"custom"/f"esc18_{key}.json").read_text())

if __name__ == "__main__":       # MDLIB_FP32=1 python tests18.py <results folder> <jobs.json>: the float32 runs, one process
    import sys
    mdlib.RESULTS = sys.argv[1]; jobs = json.load(open(sys.argv[2]))
    for jb in jobs:
        t0 = time.time(); r = escape_keys(jb["K"], jb["keys"], steps=jb["steps"], every=jb["every"], lr=jb.get("lr", .01), log_x=jb.get("log_x", False))
        print(PREC, jb.get("label", ""), "K", jb["K"], "ran", r["steps_run"], f"{time.time()-t0:.0f}s", flush=True)
