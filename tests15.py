"""nb15: does training stop where floating-point rounding takes over the corner gradient?
Run in either precision: the engine switches globally with the environment variable MDLIB_FP32=1 (set before import).
  prec_track(c, ...)   Adam on the grid of 2E+2 points, target 'ridge' (1D: the top coefficient). Every `every` steps it logs the loss,
                       the error of the target coefficient, and the gradient of the top coefficient c_E with respect to all parameters,
                       computed in the running precision on two grids (2E+2 and 2E+6 points; equal in exact arithmetic), plus the
                       parameter vector, so that the same gradient can be recomputed later in float64 (reference_pass).
  reference_pass(c, r) float64 only: top-coefficient gradient at the logged parameters; cosine to the logged one.
Results are cached as json under <results folder>/custom, with the precision in the key."""
import os, json
from tests9 import *
import mdlib
from tests9 import _cached
PREC = "fp32" if mdlib.FP32 else "fp64"

def _topgrad_fn(m, n):
    """function (x, aux) -> gradient of the top coefficient c_E (complex, length P) from the grid of n points, in the running precision."""
    X = jnp.asarray(tensor_grid(n, 1)); E = m.E; ph = jnp.exp(-1j*E*X[:, 0])/n
    def g(x, un, aux):
        J = jax.jacfwd(lambda x: m.raw(un(x), aux, X))(x)         # (n, P)
        return ph @ J
    return g

def prec_track(c, seeds=6, steps=20000, every=1000, lr=.01, kind="haar"):
    c = {**c, "out": "fixed"}
    assert c["d"] == 1, "prec_track is written for 1D circuits"
    def go():
        m = Circ(c); E = m.E; n1, n2 = 2*E+2, 2*E+6; X = jnp.asarray(tensor_grid(n1, 1))
        Y = np.stack([make_target(c, s)(np.asarray(tensor_grid(n1, 1))) for s in range(seeds)])
        ini = [m.init(np.random.default_rng([1, s]), kind) for s in range(seeds)]; un = ravel_pytree(jax.tree_util.tree_map(jnp.asarray, ini[0][0]))[1]
        x0 = jnp.stack([ravel_pytree(jax.tree_util.tree_map(jnp.asarray, i[0]))[0] for i in ini]); A0 = stack([i[1] for i in ini]); Yj = jnp.asarray(Y)
        def chunk(x, mm, vv, t, ax, y):
            L = lambda x: jnp.mean((m.raw(un(x), ax, X)-y)**2)/jnp.var(y); vg = jax.grad(L)
            def st(s, _):
                x, mm, vv, t = s; g = vg(x); t = t+1; mm = .9*mm+.1*g; vv = .999*vv+.001*g*g
                return (x-lr*(mm/(1-.9**t))/(jnp.sqrt(vv/(1-.999**t))+1e-8), mm, vv, t), None
            (x, mm, vv, t), _ = jax.lax.scan(st, (x, mm, vv, t), None, length=every); return x, mm, vv, t, L(x)
        ch = jax.jit(jax.vmap(chunk)); g1, g2 = _topgrad_fn(m, n1), _topgrad_fn(m, n2)
        tg = jax.jit(lambda x, ax: (g1(x, un, ax), g2(x, un, ax)))
        fo = jax.jit(lambda x, ax: m.raw(un(x), ax, X))
        lossf = jax.jit(jax.vmap(lambda x, ax, y: jnp.mean((m.raw(un(x), ax, X)-y)**2)/jnp.var(y)))
        Ty = [np.fft.fft(np.asarray(y, np.float64)-np.mean(y))/n1 for y in Y]
        def diag(x, s, step, loss):
            ax = jax.tree_util.tree_map(jnp.asarray, ini[s][1]); a, b = tg(x, ax); a, b = np.asarray(a, np.complex128), np.asarray(b, np.complex128)
            F = np.fft.fft(np.asarray(fo(x, ax), np.float64))/n1
            cos = float(np.real(np.vdot(a, b))/max(np.linalg.norm(a)*np.linalg.norm(b), 1e-300))
            return dict(step=step, loss=float(loss), err_top=float(abs(F[E]-Ty[s][E])**2/abs(Ty[s][E])**2), absc_top=float(abs(F[E])),
                        grad_top=float(np.linalg.norm(a)), cos_grids=cos, ga=[a.real.tolist(), a.imag.tolist()], x=np.asarray(x, np.float64).tolist())
        hist = {s: [] for s in range(seeds)}; x = x0; mm = jnp.zeros_like(x); vv = jnp.zeros_like(x); t = jnp.zeros(seeds, x.dtype)
        l0 = np.asarray(lossf(x, A0, Yj))
        for s in range(seeds): hist[s].append(diag(x[s], s, 0, l0[s]))
        for k in range(steps//every):
            x, mm, vv, t, l = ch(x, mm, vv, t, A0, Yj); l = np.asarray(l)
            for s in range(seeds): hist[s].append(diag(x[s], s, (k+1)*every, l[s]))
        return dict(prec=PREC, hist=[hist[s] for s in range(seeds)], params=int(x0.shape[1]))
    return _cached("prec", {"c": {k: c[k] for k in CORE}, "prec": PREC, "seeds": seeds, "steps": steps, "every": every, "lr": lr, "kind": kind}, go)

def reference_pass(c, r, kind="haar"):
    """float64: top-coefficient gradient at every logged parameter vector of run r (from prec_track in any precision); cosine to the logged gradient."""
    assert PREC == "fp64"
    c = {**c, "out": "fixed"}; m = Circ(c); E = m.E; seeds = len(r["hist"])
    ini = [m.init(np.random.default_rng([1, s]), kind) for s in range(seeds)]; un = ravel_pytree(jax.tree_util.tree_map(jnp.asarray, ini[0][0]))[1]
    g1 = _topgrad_fn(m, 2*E+2); tg = jax.jit(lambda x, ax: g1(x, un, ax)); out = []
    for s, h in enumerate(r["hist"]):
        ax = jax.tree_util.tree_map(jnp.asarray, ini[s][1])
        for e in h:
            ref = np.asarray(tg(jnp.asarray(e["x"]), ax)); a = np.asarray(e["ga"][0])+1j*np.asarray(e["ga"][1])
            out.append(dict(seed=s, step=e["step"], grad_ref=float(np.linalg.norm(ref)),
                            cos_ref=float(np.real(np.vdot(a, ref))/max(np.linalg.norm(a)*np.linalg.norm(ref), 1e-300))))
    return pd.DataFrame(out)

def track_frame(lab, r):
    rows = []
    for s, h in enumerate(r["hist"]):
        for e in h: rows.append(dict(label=lab, prec=r["prec"], seed=s, **{k: v for k, v in e.items() if k not in ("ga", "x")}))
    return pd.DataFrame(rows)

if __name__ == "__main__":                 # MDLIB_FP32=1 python tests15.py <results folder> <K> [<K> ...] : the fp32 sweep, one process
    import sys
    mdlib.RESULTS = sys.argv[1]; kw = json.loads(os.environ.get("NB15_KW", "{}"))
    for K in map(int, sys.argv[2:]):
        t0 = time.time(); prec_track(cell(d=1, K=K, arch="ancilla", target="ridge"), **kw); print(PREC, "K", K, f"{time.time()-t0:.0f}s", flush=True)
