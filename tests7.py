"""Tests that separate the causes of multi-dimensional hardness (used by nb7_separate).
1 representable?  best of many restarts, against an upper bound for the corners (one qubit, fixed output)
2 order vs rank   (cells via run_cells; targets cp<mask>)
3 interference    per-group gradients along training
4 spectral bias   training with a per-frequency weighted loss
Custom results are cached as json in results_t7/."""
from mdlib import *
from mdlib import fit_lm, _write
from scipy.optimize import minimize
T7 = pathlib.Path("results_t7")
def _cached(name, payload, fn):
    T7.mkdir(exist_ok=True); key = hashlib.sha1(json.dumps({"v": VERSION, "n": name, **payload}, sort_keys=True, default=list).encode()).hexdigest()[:14]
    f = T7/f"{name}_{key}.json"
    if f.exists(): return json.loads(f.read_text())
    r = fn(); r["payload"] = payload; _write(f, r); return r
# ------------------------------------------------------------------ 1 · best of many restarts
def best_of_restarts(c, target_seed=0, restarts=64, iters=300):
    """R^2 of `restarts` Levenberg-Marquardt runs on ONE target (initialisations cycle through haar / small / gauss1)."""
    c = {**c, "opt": "lm"}
    def go():
        m = make_model(c); X = train_x(c); y = make_target(c, target_seed)(X); kinds = ["haar", "small", "gauss1"]
        ini = [m.init(np.random.default_rng([50, i]), kinds[i % 3]) for i in range(restarts)]; P = sum(np.size(a) for a in jax.tree_util.tree_leaves(ini[0][0]))
        _, l, _, _ = fit_lm(m, stack([i[0] for i in ini]), stack([i[1] for i in ini]), jnp.asarray(X), jnp.asarray(np.repeat(y[None], restarts, 0)), iters, n_chunk(P, len(X), getattr(m, "N", 2), True))
        return dict(r2=[float(v) for v in 1-np.asarray(l)], init=[kinds[i % 3] for i in range(restarts)])
    return _cached("best", {"c": {k: c[k] for k in CORE}, "seed": target_seed, "restarts": restarts, "iters": iters}, go)
def corner_ceiling(c, seed=0, starts=200):
    """Upper bound on R^2 for one qubit with FIXED output (no trainable scale): the top-corner coefficient c_s is at most
    1/2 * prod over the blocks between gates of different features of (stay weight if the two features have the same sign in s, else switch weight).
    Within the blocks between features j and k (n of them) the products P (stay) and Q (switch) satisfy P^(1/n) + Q^(1/n) <= 1.
    Every coefficient that is not a top corner is assumed to be fitted exactly, so this is an upper bound. None for other circuits."""
    if c["arch"] != "serial" or c["out"] != "fixed": return None
    m = Circ(c); d, K = m.d, m.K
    if m.E != K or c["enc"] != "unary": return None
    seq = [int(np.argmax(m.A[l, 0])) for l in range(m.L)]; cls = {}
    for a, b in zip(seq, seq[1:]):
        if a != b: cls[tuple(sorted((a, b)))] = cls.get(tuple(sorted((a, b))), 0)+1
    F = half_box(K, d); n = 2*K+2; Xg = tensor_grid(n, d); y = make_target(c, seed)(Xg); C = np.exp(-1j*(Xg @ F.T)).T @ y/len(Xg)
    tot = 2*np.sum(np.abs(C[1:])**2); cor = np.where((np.abs(F) == K).all(1))[0]; t = np.abs(C[cor]); S = np.sign(F[cor])
    keys = list(cls); ns = np.array([cls[k] for k in keys])
    if not keys: return 1.
    same = np.array([[S[i, a] == S[i, b] for a, b in keys] for i in range(len(cor))])
    def res(u):
        u = np.clip(u, 0, 1); amp = .5*np.prod(np.where(same, u**ns, (1-u)**ns), 1); return 2*np.sum((t-np.minimum(t, amp))**2)/tot
    rng = np.random.default_rng(0); best = min(minimize(res, rng.uniform(size=len(keys)), method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-12, maxiter=4000)).fun for _ in range(starts))
    return float(1-best)
# ------------------------------------------------------------------ frequency groups on the grid
def groups(c):
    """masks over the (2E+2)^d grid of frequencies: by interaction order, corners separately."""
    d = c["d"]; K = degree(c); E = K+c["extra"]; n = 2*E+2; k = np.fft.fftfreq(n, 1/n).round().astype(int)
    G = np.stack(np.meshgrid(*[k]*d, indexing="ij"), -1).reshape(-1, d); o = (G != 0).sum(1); cor = (np.abs(G) == K).all(1) & (K == E); out = {}
    for j in range(1, d+1): out[f"order {j}"] = (o == j) & ~cor & (np.abs(G).max(1) <= K)
    if cor.any(): out["corners"] = cor
    out["outside"] = (o > 0) & ~np.any(np.stack(list(out.values())), 0)
    return out, n
# ------------------------------------------------------------------ 3 · interference
def conflict(c, seeds=6, steps=3000, every=100, lr=.03, opt="adam"):
    """Train on the exact grid and record, every `every` steps and for each seed: relative error per group, gradient of each group's
    share of the loss (g_k = J^T r_k, they add up to the full gradient), the cosine of each g_k with the full gradient
    (negative: a gradient step makes that group worse) and the cancellation 1 - |sum g_k| / sum |g_k|."""
    c = {**c, "sampling": "exact"}
    def go():
        m = make_model(c); G, n = groups(c); names = [g for g in G if G[g].any()]; Mk = jnp.asarray(np.stack([G[g] for g in names]).reshape(len(names), *(n,)*c["d"]), float)
        X = jnp.asarray(tensor_grid(n, c["d"])); Y = jnp.asarray(np.stack([make_target(c, s)(np.asarray(X)) for s in range(seeds)]))
        ini = [m.init(np.random.default_rng([1, s])) for s in range(seeds)]; P0, A0 = stack([i[0] for i in ini]), stack([i[1] for i in ini])
        x0, un = jax.vmap(lambda p: ravel_pytree(p)[0])(P0), ravel_pytree(ini[0][0])[1]
        def diag(x, ax, y):
            f, vjp = jax.vjp(lambda x: m.f(un(x), ax, X), x); r = (f-y).reshape((n,)*c["d"]); R = jnp.fft.fftn(r); Ty = jnp.fft.fftn((y-y.mean()).reshape((n,)*c["d"]))
            rk = jnp.real(jnp.fft.ifftn(Mk*R, axes=tuple(range(1, c["d"]+1)))).reshape(len(names), -1); g = jax.vmap(lambda v: vjp(v)[0])(rk)
            gt = g.sum(0); nr = jnp.linalg.norm(g, axis=1)
            ax_ = tuple(range(1, c["d"]+1)); tp = jnp.sum(Mk*jnp.abs(Ty)**2, ax_); tot = jnp.sum(jnp.abs(Ty)**2)
            err = jnp.sum(Mk*jnp.abs(R)**2, ax_)/jnp.where(tp > 1e-9*tot, tp, tot)       # relative to the group's target power (to the total, where the target has none)
            return dict(err=err, gnorm=nr, cos_total=(g @ gt)/(nr*jnp.linalg.norm(gt)+1e-30), cancel=1-jnp.linalg.norm(gt)/(nr.sum()+1e-30), loss=jnp.mean((f-y)**2)/jnp.var(y))
        def train(x, ax, y):
            L = lambda x: jnp.mean((m.f(un(x), ax, X)-y)**2)/jnp.var(y); vg = jax.grad(L)
            def st(s, _):
                x, mm, vv, t = s; g = vg(x); t = t+1
                if opt == "adam": mm = .9*mm+.1*g; vv = .999*vv+.001*g*g; x = x-lr*(mm/(1-.9**t))/(jnp.sqrt(vv/(1-.999**t))+1e-8)
                else: x = x-lr*g
                return (x, mm, vv, t), None
            def blk(s, _): s, _ = jax.lax.scan(st, s, None, length=every); return s, diag(s[0], ax, y)
            z = jnp.zeros_like(x); _, h = jax.lax.scan(blk, (x, z, z, 0.), None, length=steps//every); return h, diag(x, ax, y)
        h, h0 = jax.jit(jax.vmap(train))(x0, A0, Y)
        cat = lambda a, b: np.concatenate([np.asarray(b)[:, None], np.asarray(a)], 1)
        return dict(groups=names, steps=list(range(0, steps+1, every)), **{k: cat(h[k], h0[k]).tolist() for k in h})
    return _cached("conflict", {"c": {k: c[k] for k in CORE}, "seeds": seeds, "steps": steps, "every": every, "lr": lr, "opt": opt}, go)
def group_scores(c, seeds=10):
    """relative error per group: target trained alone (only that group) against the full dense target, from cached cells."""
    pass
# ------------------------------------------------------------------ 4 · spectral bias
def init_variance(c, n_init=256):
    """variance of each Fourier coefficient over random initialisations (grid layout)."""
    m = make_model(c); G, n = groups(c); X = jnp.asarray(tensor_grid(n, c["d"])); g = jax.jit(m.f)
    V = np.stack([np.abs(np.fft.fftn(np.asarray(g(*[jax.tree_util.tree_map(jnp.asarray, t) for t in m.init(np.random.default_rng([60, i]), "haar")], X)).reshape((n,)*c["d"])).ravel()/len(X))**2 for i in range(n_init)])
    return V.mean(0), G
def weighted(c, alpha, seeds=10, steps=3000, lrs=(.01, .03, .1)):
    """Adam on the loss sum_w v_w |c_w(f) - c_w(y)|^2 with v_w = (init variance of c_w / median)^(-alpha), clipped to [1e-4, 1e4]. alpha = 0 is the usual loss.
    Reports the usual (unweighted) R^2 and the relative error per group, for the learning rate with the best median unweighted loss."""
    c = {**c, "sampling": "exact"}
    def go():
        m = make_model(c); var, G = init_variance(c); n = round(len(var)**(1/c["d"])); sup = np.any(np.stack([G[g] for g in G if g != "outside"]), 0)
        v = np.ones_like(var); med = np.median(var[sup]); v[sup] = np.clip((var[sup]/med)**(-alpha), 1e-4, 1e4); v[~sup] = np.max(v[sup]); v[0] = 1.
        V = jnp.asarray(v.reshape((n,)*c["d"])); X = jnp.asarray(tensor_grid(n, c["d"])); Y = np.stack([make_target(c, s)(np.asarray(X)) for s in range(seeds)])
        ini = [m.init(np.random.default_rng([1, s])) for s in range(seeds)]; un = ravel_pytree(ini[0][0])[1]
        runs = [(s, lr) for lr in lrs for s in range(seeds)]; x0 = jnp.stack([ravel_pytree(ini[s][0])[0] for s, _ in runs]); A0 = stack([ini[s][1] for s, _ in runs])
        Yr = jnp.asarray(Y[[s for s, _ in runs]]); LR = jnp.array([lr for _, lr in runs]); sh = (n,)*c["d"]
        def one(a):
            x, ax, y, lr = a; Ty = jnp.fft.fftn((y-y.mean()).reshape(sh)); den = jnp.sum(V*jnp.abs(Ty)**2)
            L = lambda x: jnp.sum(V*jnp.abs(jnp.fft.fftn((m.f(un(x), ax, X)-y).reshape(sh)))**2)/den; vg = jax.grad(L)
            def st(s, _):
                x, mm, vv, t = s; g = vg(x); t = t+1; mm = .9*mm+.1*g; vv = .999*vv+.001*g*g
                return (x-lr*(mm/(1-.9**t))/(jnp.sqrt(vv/(1-.999**t))+1e-8), mm, vv, t), None
            z = jnp.zeros_like(x); (x, *_), _ = jax.lax.scan(st, (x, z, z, 0.), None, length=steps); return x
        xs = np.asarray(jax.jit(lambda a: jax.lax.map(one, a, batch_size=len(runs)))((x0, A0, Yr, LR)))
        f = jax.jit(lambda x, ax: m.f(un(x), ax, X)); out = []
        for j, (s, lr) in enumerate(runs):
            fy = np.asarray(f(jnp.asarray(xs[j]), take(A0, j))); R = np.fft.fftn((fy-Y[s]).reshape(sh)).ravel(); T = np.fft.fftn((Y[s]-Y[s].mean()).reshape(sh)).ravel()
            o = dict(seed=s, lr=lr, r2=float(1-np.mean((fy-Y[s])**2)/np.var(Y[s])))
            for g in G:
                if G[g].any() and g != "outside": o["err "+g] = float(np.sum(np.abs(R[G[g]])**2)/max(np.sum(np.abs(T[G[g]])**2), 1e-30))
            out.append(o)
        D = pd.DataFrame(out); best = D.groupby("lr").r2.median().idxmax(); return dict(runs=D[D.lr == best].to_dict("records"), lr=best, weights_range=[float(v[sup].min()), float(v[sup].max())])
    return _cached("weighted", {"c": {k: c[k] for k in CORE}, "alpha": alpha, "seeds": seeds, "steps": steps, "lrs": lrs}, go)
# ------------------------------------------------------------------ the cases used in nb7 (one place, so notebook and pilot agree)
def t1_cases():
    """(label, cell, has an exact solution?)"""
    S = dict(arch="serial", K=2); return [
        ("1 qubit · 2D · all corners · fixed output", cell(**S, d=2, target="eggcarton", out="fixed"), False),
        ("1 qubit · 2D · all corners", cell(**S, d=2, target="eggcarton"), False),
        ("1 qubit · 3D · all corners · fixed output", cell(**S, d=3, target="eggcarton", out="fixed"), False),
        ("1 qubit · 3D · all corners", cell(**S, d=3, target="eggcarton"), False),
        ("1 qubit · 3D · 2 corner pairs · fixed · blocked", cell(**S, d=3, target="cp3", out="fixed", order="block"), False),
        ("1 qubit · 3D · no interactions", cell(**S, d=3, target="additive"), False),
        ("qubit + ancilla · 3D · all corners", cell(d=3, K=2, target="eggcarton"), False),
        ("qubit + ancilla · 3D · dense", cell(d=3, K=2, target="dense"), False),
        ("qubit + ancilla · 3D · own matched target", cell(d=3, K=2, target="matchT"), True),
        ("1 qubit per feature · 3D · dense", cell(arch="perfeat", d=3, K=2, target="dense"), False)]
T2_ARCH = {"1 qubit": dict(arch="serial"), "qubit + ancilla": dict(arch="ancilla"), "qubit + 2 ancillas": dict(arch="ancilla2")}
def t2_cells(masks3=(1, 8, 3, 6, 15), seeds=6):
    C = [cell(d=3, K=2, target=f"cp{m}", order=o, seeds=seeds, **a) for a in T2_ARCH.values() for o in ("alt", "block") for m in masks3]
    C += [cell(d=2, K=2, target=f"cp{m}", order=o, seeds=seeds, **a) for a in T2_ARCH.values() for o in ("alt", "block") for m in (1, 2, 3)]
    C += [cell(d=3, K=2, target=f"cp{m}", order=o, out="fixed", seeds=seeds, arch="serial") for o in ("alt", "block") for m in masks3]
    return C
def pairs_in(mask): return bin(mask).count("1")
T3_ARCH = {"qubit + ancilla": dict(arch="ancilla"), "1 per feature, lean": dict(arch="perfeat", block="lean", reps=2, post=True), "qubit + 2 ancillas": dict(arch="ancilla2")}
T3_PARTS = ["additive", "inter2", "inter3", "dcorner", "dnocorner", "dense"]
def t3_cells(seeds=10, archs=("qubit + ancilla", "1 per feature, lean")):
    return [cell(d=3, K=2, target=t, seeds=seeds, **T3_ARCH[a]) for a in archs for t in T3_PARTS]
def t3_conflict_cases():
    return [("qubit + ancilla · 3D", cell(d=3, K=2, target="dense")), ("1 per feature, lean · 3D", cell(d=3, K=2, target="dense", **T3_ARCH["1 per feature, lean"])),
            ("qubit + ancilla · 2D (solved; control)", cell(d=2, K=2, target="dense")), ("qubit + 2 ancillas · 3D (solved; control)", cell(d=3, K=2, target="dense", arch="ancilla2"))]
def t4_cases():
    return [("qubit + ancilla · 3D · dense", cell(d=3, K=2, target="dense")), ("qubit + ancilla · 3D · own matched", cell(d=3, K=2, target="matchT")),
            ("1 per feature, lean · 3D · dense", cell(d=3, K=2, target="dense", **T3_ARCH["1 per feature, lean"])), ("1 qubit · 2D · dense", cell(arch="serial", d=2, K=2, target="dense"))]
