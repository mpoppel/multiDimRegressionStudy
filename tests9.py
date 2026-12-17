"""nb9: are the corners of a multi-dimensional spectrum just 1D top coefficients of a longer circuit?

ICML paper (Same Spectrum, Different Fate), Corollary corner: with every input encoded by the same generator, the coefficient at a
corner (s_1 E, ..., s_d E) is the top coefficient of the circuit restricted to x_r = s_r x, i.e. of a 1D circuit with d*E encoding
gates, reached by a single pair of paths that must flip wherever the encoding switches between inputs of opposite sign in s.
So the 1D picture (no-flip product, private fraction, crowding by the lower frequencies) should apply to every corner, with a path
d times as long. This file provides
  coef_jac / corner_diag   coefficient Jacobian at initialisation: |c| and private fraction of every corner, per shell
  corner_track             long Adam runs on the exact grid with the same diagnostics every few hundred steps (delay or stall?)
  *_cells                  cell lists for run_cells
Custom results are cached as json in <results folder>/custom/ (results/nb9/custom)."""
from mdlib import *
from mdlib import _write
import mdlib as _md
from tests8 import cure_cells_3d, zz_cells_3d

def _cached(name, payload, fn):
    folder = pathlib.Path(_md.RESULTS)/"custom"; folder.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(json.dumps({"v": VERSION, "n": name, **payload}, sort_keys=True, default=list).encode()).hexdigest()[:14]
    f = folder/f"{name}_{key}.json"
    if f.exists(): return json.loads(f.read_text())
    r = fn(); r["payload"] = payload; _write(f, r); return r

# ------------------------------------------------------------------ coefficient Jacobian and private fractions
def _setup(m):
    """grid, frequency list (half box of the circuit's spectrum E) and shell labels for a circuit."""
    d, K, E = m.d, m.K, m.E; n = 2*E+2; F = half_box(E, d); idx = tuple((F % n).T)
    a = np.abs(F); mx = a.max(1); corner = (a == K).all(1) & (K == E) if d > 1 else (a[:, 0] == K) & (K == E)
    shell = np.where(F.any(1), np.where(corner, "corner", np.where(mx == K, "edge", np.where(mx < K, "interior", "outside"))), "const")
    pat = ["".join("+" if v*np.sign(f[np.nonzero(f)[0][0]]) > 0 else "-" for v in f) if s == "corner" else "" for f, s in zip(F, shell)]
    band = np.where(F.any(1) & (K == E), d*K-a.sum(1), -1)          # L1 distance to the nearest corner: 0 = corner, 1, 2, ... (ICML: the top band, E, E-1, E-2, ...)
    return n, F, idx, shell, pat, band

def _rows(Cz, Jz):
    """real coefficient vector and Jacobian rows (Parseval weighting): c_0, then sqrt2 Re c_w, sqrt2 Im c_w for each w in the half box."""
    c = np.concatenate([Cz[:1].real, np.sqrt(2)*Cz[1:].real, np.sqrt(2)*Cz[1:].imag])
    J = np.concatenate([Jz[:1].real, np.sqrt(2)*Jz[1:].real, np.sqrt(2)*Jz[1:].imag])
    nF = len(Cz); owner = np.concatenate([[0], np.arange(1, nF), np.arange(1, nF)])          # row -> frequency index
    return c, J, owner

import scipy.linalg as _sla
def _svd(A, compute_uv=True):
    """SVD that survives LAPACK's divide-and-conquer failures (gesdd) on badly conditioned matrices: falls back to gesvd.
    Non-finite input (a diverged run) gives NaNs of the right shape instead of an error."""
    A = np.asarray(A, float); k = min(A.shape)
    if not np.all(np.isfinite(A)):
        s = np.full(k, np.nan)
        return (None, s, np.full((k, A.shape[1]), np.nan)) if compute_uv else s
    try:
        return np.linalg.svd(A, full_matrices=False, compute_uv=compute_uv)
    except np.linalg.LinAlgError:
        return _sla.svd(A, full_matrices=False, compute_uv=compute_uv, lapack_driver="gesvd")
def _rank_kappa(sv, rel=1e-9):
    if not np.all(np.isfinite(sv)) or sv[0] == 0: return 0, float("nan")
    r = int((sv > rel*sv[0]).sum()); return r, float(sv[r-1]/sv[0])
def private_fraction(J, owner, k, tol=1e-10):
    """share of the gradient of coefficient k that lies outside the span of all other coefficients' gradients (ICML Definition 'private fraction',
    with 'lower rows' replaced by all other rows)."""
    T = J[owner == k]; O = J[owner != k]; nt = np.linalg.norm(T)
    if not np.isfinite(nt): return float("nan")
    if nt == 0: return 0.0
    _, s, Vt = _svd(O)
    if not np.all(np.isfinite(s)): return float("nan")
    V = Vt[:int((s > tol*s[0]).sum())]
    return float(np.linalg.norm(T-(T @ V.T) @ V)/nt)

class CoefJac:
    """coefficient vector and Jacobian (with respect to the block parameters th) of the raw circuit output."""
    def __init__(s, m):
        s.m = m; s.n, s.F, s.idx, s.shell, s.pat, s.band = _setup(m); s.X = jnp.asarray(tensor_grid(s.n, m.d)); d = m.d; n = s.n
        def go(p, aux):
            x, un = ravel_pytree({"th": p["th"]}); g = lambda x: m.raw({**p, **un(x)}, aux, s.X)
            return g(x), jax.jacfwd(g)(x)
        s.go = jax.jit(go)
    def __call__(s, p, aux):
        y, J = s.go(p, aux); y, J = np.asarray(y), np.asarray(J); d, n = s.m.d, s.n
        Cy = np.fft.fftn(y.reshape((n,)*d))/n**d; CJ = np.fft.fftn(J.reshape((n,)*d+(-1,)), axes=tuple(range(d)))/n**d
        return _rows(Cy[s.idx], CJ[s.idx])

BANDS = (0, 1, 2, 3, 4)
def corner_diag(c, seeds=8, kind=None):
    """at initialisation (kind: haar | smallmid:eps | noflip:eps), for every seed: |c| and private fraction of each corner pair,
    median |c| and private fraction (6 sampled frequencies) per shell and (up to 12) per top band (L1 distance 0-4 to the nearest corner),
    rank and conditioning of J. 1D circuits: the 'corner' is the top coefficient.
    Below full rank (rank < coeffs) some rows lie in the span of the others and their private fraction is 0 by linear algebra: that is the
    hard crowding-out of nb7 (the coefficient has no direction of its own), not an ill-conditioned one."""
    c = {**c, "out": "fixed"}; kind = kind or c["init"]
    def go():
        m = Circ(c); cj = CoefJac(m); rows = []
        for sd in range(seeds):
            p, aux = m.init(np.random.default_rng([90, sd]), kind); p = jax.tree_util.tree_map(jnp.asarray, p); aux = jax.tree_util.tree_map(jnp.asarray, aux)
            cv, J, owner = cj(p, aux); sv = _svd(J, compute_uv=False); r, _ = _rank_kappa(sv)
            mag = np.array([np.hypot(*cv[owner == k]) if k else abs(cv[0]) for k in range(len(cj.F))])
            base = dict(seed=sd, rank=r, coeffs=len(cv), kappa=_rank_kappa(sv)[1],
                        **{f"med_abs_{sh}": float(np.median(mag[cj.shell == sh])) for sh in ("edge", "interior") if (cj.shell == sh).any()})
            rs = np.random.default_rng([91, sd])                                    # private fraction of a few edge and interior coefficients, for comparison
            for sh in ("edge", "interior"):
                ks = np.where(cj.shell == sh)[0]
                if len(ks): base[f"rho_{sh}"] = float(np.median([private_fraction(J, owner, k) for k in rs.choice(ks, min(6, len(ks)), replace=False)]))
            for j in BANDS:                                                         # the top bands near the corners (ICML: E-1, E-2, E-3 shared the stall)
                ks = np.where(cj.band == j)[0]
                if len(ks):
                    ks = rs.choice(ks, min(12, len(ks)), replace=False)
                    base[f"rho_band{j}"] = float(np.median([private_fraction(J, owner, k) for k in ks])); base[f"absc_band{j}"] = float(np.median(mag[ks]))
            for k in np.where(cj.shell == "corner")[0]:
                rows.append(dict(base, pattern=cj.pat[k], abs_c=float(mag[k]), rho=private_fraction(J, owner, k), jnorm=float(np.linalg.norm(J[owner == k]))))
        return dict(rows=rows, gates=int(m.L*m.G), n_qubits=m.n, params=int(J.shape[1]))
    return _cached("diag", {"c": {k: c[k] for k in CORE}, "seeds": seeds, "kind": kind}, go)

def diag_table(cases, seeds=8):
    """cases: (label, cell, kind). One row per seed and corner."""
    out = []
    for lab, c, kind in cases:
        r = corner_diag(c, seeds, kind); pc = 2*c["d"]*degree(c) if c["arch"] in ("perfeat", "perfeat_anc", "perfeat_par2") else None
        for x in r["rows"]:
            out.append(dict(label=lab, d=c["d"], K=degree(c), arch=c["arch"], order=c["order"], init=kind, gates=r["gates"], params=r["params"],
                            path=c["d"]*degree(c), **x))
    return pd.DataFrame(out)

SEQ = ["serial", "ancilla", "ancilla2"]
def diag_cases(quick=True):
    """corner statistics at initialisation. path length = d*K encodings on the restricted 1D circuit (equal for all circuits here)."""
    C = []; inits = ["haar", "smallmid:0.1", "noflip:0.1"]
    K2 = range(2, 6 if quick else 7); K3 = (2, 3); K1 = range(2, 13 if quick else 17)
    for kind in inits:
        for K in K1:
            for a in SEQ: C.append((f"1D {a}", cell(d=1, K=K, arch=a), kind))
        for K in K2:
            for a in SEQ:
                for o in ("alt", "block"): C.append((f"2D {a} {o}", cell(d=2, K=K, arch=a, order=o), kind))
            for a in ("perfeat", "perfeat_anc"): C.append((f"2D {a}", cell(d=2, K=K, arch=a), kind))
        if not quick:
            for K in K3:
                for a in SEQ:
                    for o in ("alt", "block"): C.append((f"3D {a} {o}", cell(d=3, K=K, arch=a, order=o), kind))
                C.append(("3D perfeat", cell(d=3, K=K, arch="perfeat"), kind))
    return [(l, c, k) for l, c, k in C if not check(c)]

# ------------------------------------------------------------------ training with diagnostics along the path
def corner_track(c, seeds=6, steps=20000, every=500, lr=.03, kind=None):
    """Adam on the exact grid of the spectrum (2E+2)^d. Every `every` steps and per seed: loss, error per shell (share of the target's power),
    smallest and median private fraction over the corners, smallest |c| among the corners the target contains, conditioning of J.
    Delay (ICML 'escape'): corner |c| grows steadily, private fraction stays O(0.1-1), the run converges later.
    Stall (ICML 'stall'): loss flat, residual in the corners, private fraction of the corners collapses."""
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
        ch = jax.jit(jax.vmap(chunk)); lossf = jax.jit(jax.vmap(lambda x, ax, y: jnp.mean((m.f(un(x), ax, X)-y)**2)/jnp.var(y)))
        fg = jax.jit(lambda x, ax: m.f(un(x), ax, X))
        Ty = [np.fft.fftn((y-y.mean()).reshape((n,)*d))[cj.idx]/n**d for y in Y]
        def diag(x, s):
            ax = jax.tree_util.tree_map(jnp.asarray, ini[s][1]); p = un(x); cv, J, owner = cj(p, ax)
            sv = _svd(J, compute_uv=False); r, kap = _rank_kappa(sv)
            F = np.fft.fftn(np.asarray(fg(x, ax)).reshape((n,)*d))[cj.idx]/n**d; e = np.abs(F-Ty[s])**2; pw = np.abs(Ty[s])**2
            e[0] = 0; pw[0] = 0; tot = pw.sum()
            ks = np.where(cj.shell == "corner")[0]; rho = [private_fraction(J, owner, k) for k in ks]
            kt = [k for k in ks if pw[k] > 1e-12*tot]                               # corners the target contains
            o = {f"err_{sh}": float(e[cj.shell == sh].sum()/tot) for sh in ("corner", "edge", "interior")}
            rb = np.random.default_rng(93)
            for j in BANDS:
                kb = np.where(cj.band == j)[0]
                if len(kb):
                    o[f"err_band{j}"] = float(e[kb].sum()/tot)
                    o[f"rho_band{j}"] = float(np.median([private_fraction(J, owner, k) for k in rb.choice(kb, min(8, len(kb)), replace=False)]))
            sc = float(np.ravel(np.asarray(p["sc"]))[0]) if "sc" in p else np.nan          # trainable output scale (out="scale"): collapses on targets orthogonal to the start
            return dict(o, rho_min=float(min(rho)), rho_med=float(np.median(rho)), absc_target_corners=float(min([np.hypot(*cv[owner == k]) for k in kt])) if kt else np.nan,
                        kappa=kap, scale=sc)
        hist = {s: [] for s in range(seeds)}; x = x0; mm = jnp.zeros_like(x); vv = jnp.zeros_like(x); t = jnp.zeros(seeds)
        l0 = np.asarray(lossf(x, A0, Yj))
        for s in range(seeds): hist[s].append(dict(step=0, loss=float(l0[s]), **diag(x[s], s)))
        for k in range(steps//every):
            x, mm, vv, t, l = ch(x, mm, vv, t, A0, Yj); l = np.asarray(l)
            for s in range(seeds): hist[s].append(dict(step=(k+1)*every, loss=float(l[s]), **diag(x[s], s)))
        return dict(hist=[hist[s] for s in range(seeds)])
    return _cached("track", {"c": {k: c[k] for k in CORE}, "seeds": seeds, "steps": steps, "every": every, "lr": lr, "kind": kind}, go)

def track_table(cases, **kw):
    out = []
    for lab, c, kind in cases:
        r = corner_track(c, kind=kind, **kw)
        for s, h in enumerate(r["hist"]):
            for x in h: out.append(dict(label=lab, d=c["d"], K=degree(c), arch=c["arch"], target=c["target"], init=kind, seed=s, **x))
    return pd.DataFrame(out)

def track_cases(quick=True):
    """d=2 at K=6 (where nb8 saw median R2 = 0 on corner-only targets) against the 1D control with the same path length (K=12)."""
    C = []; inits = ["haar", "smallmid:0.1"]
    for kind in inits:
        for t in ("ridge", "antiridge", "dense"):
            for a in ("perfeat", "ancilla2", "perfeat_anc"): C.append((f"2D {a}", cell(d=2, K=6, arch=a, target=t), kind))
        for t in ("ridge", "dense"):
            for a in ("serial", "ancilla"): C.append((f"1D {a}", cell(d=1, K=12, arch=a, target=t), kind))
    if quick: C = [x for x in C if x[1]["arch"] != "perfeat_anc"]
    return [x for x in C if not check(x[1])]

def track_cases2(quick=True):
    """C2: the C cases again with a fixed output (out="fixed"), so that the trainable output scale cannot collapse.
    nb9-C showed loss stuck at exactly 1 (the constant fit) on corner-only targets: with out="scale" the scale shrinks to ~1e-3
    within a few hundred Adam steps, which multiplies every circuit gradient by the same factor."""
    return [(lab, {**c, "out": "fixed"}, kind) for lab, c, kind in track_cases(quick)]

# ------------------------------------------------------------------ run_cells lists
CORNER_T = ["ridge", "antiridge", "cp3"]
def leftover_cells(seeds=10):
    """the nb8 cells that QUICK mode skipped: degree 6 in 2D, rank-sufficient and rank-deficient circuits, dense and corner-only targets."""
    C = []
    for a in ("serial", "ancilla", "ancilla2", "perfeat", "perfeat_anc", "perfeat_par2"):
        teach = "teacher:serial" if a in SEQ else "teacher:perfeat"
        C += [cell(d=2, K=6, arch=a, target=t, seeds=seeds) for t in ["dense", "decay", teach]+CORNER_T]
    return C

def corner_long_cells(seeds=10):
    """degree 6, corner-only targets, 10k steps and a fixed output: is cp3 = 0.5 at full rank (ancilla2, perfeat_par2 in nb9-A) a trap,
    and do the rank-deficient perfeat / ancilla reach single corner pairs given time?"""
    C = []
    for a in ("ancilla", "ancilla2", "perfeat", "perfeat_anc", "perfeat_par2"):
        for out in ("scale", "fixed"):
            C += [cell(d=2, K=6, arch=a, target=t, seeds=seeds, steps=10000, out=out) for t in CORNER_T]
    return C

def start_cells(quick=True, seeds=10):
    """near-no-flip starts in several dimensions. ICML: with alternating inputs a near-no-flip start leaves the mixed-sign corner (E,-E) out of
    reach (its paths must flip at every switch), with blocked inputs it stays reachable. Does an ancilla lift this?"""
    inits = ["haar", "smallmid:0.1", "noflip:0.1"] + ([] if quick else ["noflip:0.5"]); steps = 3000 if quick else 10000
    Ks = (4,) if quick else (4, 6); C = []
    for kind in inits:
        for K in Ks:
            for a in SEQ:
                for o in ("alt", "block"):
                    C += [cell(d=2, K=K, arch=a, order=o, init=kind, target=t, seeds=seeds, steps=steps) for t in CORNER_T+["dense", "decay"]]
            C += [cell(d=2, K=K, arch="perfeat_anc", init=kind, target=t, seeds=seeds, steps=steps) for t in CORNER_T+["dense", "decay"]]
            for a in ("serial", "ancilla"):                                   # 1D control, same path length
                C += [cell(d=1, K=2*K, arch=a, init=kind, target=t, seeds=seeds, steps=steps) for t in ("ridge", "dense")]
        if not quick:
            for a in SEQ:
                for o in ("alt", "block"):
                    C += [cell(d=3, K=2, arch=a, order=o, init=kind, target=t, seeds=seeds, steps=steps) for t in ("cp15", "cp1", "dense")]
    return C

# ------------------------------------------------------------------ E · precision floor (no training)
def precision_diag(c, seeds=6, kind=None, thresholds=(1e-3, 1e-6, 1e-9, 1e-12, 1e-15)):
    """At initialisation, per seed: |c| and gradient norm ||d c / d theta|| of every corner, the same for the typical in-box coefficient,
    and the float64 noise floor, read off the Nyquist frequencies of the (2E+2)^d grid (exactly zero in exact arithmetic, so what is
    measured there is rounding). Plus the numerical rank of the coefficient Jacobian at relative thresholds."""
    c = {**c, "out": "fixed"}; kind = kind or c["init"]
    def go():
        m = Circ(c); d, K, E = m.d, m.K, m.E; n = 2*E+2; X = jnp.asarray(tensor_grid(n, d))
        def f(p, aux):
            x, un = ravel_pytree({"th": p["th"]}); g = lambda x: m.raw({**p, **un(x)}, aux, X); return g(x), jax.jacfwd(g)(x)
        f = jax.jit(f); k = np.fft.fftfreq(n, 1/n).round().astype(int); G = np.stack(np.meshgrid(*[k]*d, indexing="ij"), -1).reshape(-1, d)
        a = np.abs(G); corner = (a == K).all(1) & (K == E); nyq = (G == -(E+1)).any(1); inbox = ~nyq & G.any(1)
        F, idx = half_box(E, d), None; idx = tuple((F % n).T); rows = []
        for sd in range(seeds):
            p, aux = m.init(np.random.default_rng([92, sd]), kind); p = jax.tree_util.tree_map(jnp.asarray, p); aux = jax.tree_util.tree_map(jnp.asarray, aux)
            y, J = f(p, aux); y, J = np.asarray(y), np.asarray(J)
            Cy = (np.fft.fftn(y.reshape((n,)*d))/n**d).ravel(); CJ = (np.fft.fftn(J.reshape((n,)*d+(-1,)), axes=tuple(range(d)))/n**d).reshape(n**d, -1)
            gn = np.linalg.norm(CJ, axis=1); _, Jr, _ = _rows(Cy.reshape((n,)*d)[idx], CJ.reshape((n,)*d+(-1,))[idx])
            sv = _svd(Jr, compute_uv=False)
            base = dict(seed=sd, coeffs=Jr.shape[0], params=Jr.shape[1], kappa=float(sv[-1]/sv[0]) if Jr.shape[0] <= Jr.shape[1] else 0.,
                        floor_c=float(np.median(np.abs(Cy[nyq]))), floor_g=float(np.median(gn[nyq])),
                        typ_c=float(np.median(np.abs(Cy[inbox]))), typ_g=float(np.median(gn[inbox])), scale=float(np.sqrt(np.sum(np.abs(Cy[inbox])**2))),
                        **{f"rank_{t:.0e}": int((sv > t*sv[0]).sum()) for t in thresholds})
            for j in np.where(corner)[0]:
                if G[j][np.nonzero(G[j])[0][0]] < 0: continue                     # one of each +- pair
                rows.append(dict(base, pattern="".join("+" if v > 0 else "-" for v in G[j]), abs_c=float(abs(Cy[j])), grad=float(gn[j])))
        return dict(rows=rows, gates=int(m.L*m.G))
    return _cached("prec", {"c": {k: c[k] for k in CORE}, "seeds": seeds, "kind": kind, "thr": list(thresholds)}, go)

def precision_table(cases, seeds=6):
    out = []
    for lab, c, kind in cases:
        r = precision_diag(c, seeds, kind)
        for x in r["rows"]: out.append(dict(label=lab, d=c["d"], K=degree(c), arch=c["arch"], order=c["order"], init=kind, path=c["d"]*degree(c), **x))
    return pd.DataFrame(out)

def precision_cases(quick=True):
    """path length d*K up to about 40 (quick) or 60 (full)."""
    inits = ["haar", "smallmid:0.1"] + ([] if quick else ["noflip:0.1"]); C = []
    K1 = range(4, 41 if quick else 61, 4); K2 = range(2, 13 if quick else 21, 2); K3 = range(2, 7 if quick else 11, 2)
    for kind in inits:
        for K in K1:
            for a in ("serial", "ancilla"): C.append((f"1D {a}", cell(d=1, K=K, arch=a), kind))
        for K in K2:
            for a, o in (("serial", "alt"), ("ancilla", "alt"), ("ancilla", "block"), ("ancilla2", "alt"), ("perfeat", "alt")):
                if a == "ancilla2" and K > (12 if quick else 16): continue
                C.append((f"2D {a} {o}" if a != "perfeat" else "2D perfeat", cell(d=2, K=K, arch=a, order=o), kind))
        for K in K3:
            for a in ("serial", "ancilla", "perfeat"): C.append((f"3D {a}" + (" alt" if a != "perfeat" else ""), cell(d=3, K=K, arch=a), kind))
    return [x for x in C if not check(x[1])]

# ------------------------------------------------------------------ F · rank per cost (no training)
def su_cnots(n):
    """lower bound on the CNOTs of a general n-qubit unitary, ceil((4^n - 3n - 1)/4) (Shende, Markov, Bullock 2004); 0, 3, 14, 61."""
    return int(np.ceil((4**n-3*n-1)/4))
def ring_cnots(n): return 0 if n == 1 else 1 if n == 2 else n
EFF = (1e-2, 1e-3, 1e-6, 1e-9)
def cost_row(c, draws=3, kind=None):
    """rank of the coefficient Jacobian at the start, against the coefficient count, with parameters, CNOTs and encoding layers.
    Nominal rank (threshold 1e-9 of sigma_max) and effective ranks: rank at thresholds EFF, and the entropy rank exp(H(sigma/sum sigma))
    (Roy & Vetterli 2007). kappa_coeff = sigma_C / sigma_1 with C = number of coefficients (0 below full rank): how far the worst
    coefficient direction lags. Medians over `draws` starts; kind = haar | smallmid:eps | noflip:eps."""
    c = {**c, "out": "fixed"}; kind = kind or c["init"]; m = Circ(c); d, E = m.d, m.E; n = 2*E+2; X = jnp.asarray(tensor_grid(n, d)); C = (2*E+1)**d; out = []
    for s in range(draws):
        p, a = m.init(np.random.default_rng([94, s]), kind); a = jax.tree_util.tree_map(jnp.asarray, a); x, un = ravel_pytree({"th": p["th"]})
        J = np.asarray(jax.jit(jax.jacfwd(lambda x: m.raw({**jax.tree_util.tree_map(jnp.asarray, p), **un(x)}, a, X)))(x)); sv = _svd(J, compute_uv=False)
        q = sv/sv.sum(); o = dict(rank=int((sv > 1e-9*sv[0]).sum()), erank_entropy=float(np.exp(-np.sum(q[q > 0]*np.log(q[q > 0])))),
                                  kappa_coeff=float(sv[C-1]/sv[0]) if len(sv) >= C else 0.)
        o.update({f"rank_{t:.0e}": int((sv > t*sv[0]).sum()) for t in EFF}); out.append(o)
    o = {k: float(np.median([r[k] for r in out])) for k in out[0]}
    nb = m.L+1; per = su_cnots(m.n) if c["block"] == "su" else c["reps"]*ring_cnots(m.n)
    return dict(qubits=m.n, layers=m.L, encodings=int(m.L*m.G), params=int(x.size), cnots=int(nb*per), coefficients=C, init=kind, **o,
                full=o["rank"] >= C, **{f"full_{t:.0e}": o[f"rank_{t:.0e}"] >= C for t in EFF})
def cost_cases(quick=True):
    """for each (d, E): one encoded qubit with 0-3 ancillas, one qubit (+ ancilla) per feature, two qubits per feature; universal or lean blocks."""
    C = []; DE = [(2, E) for E in (2, 3, 4, 5)] + [(3, E) for E in ((2,) if quick else (2, 3))]
    for d, E in DE:
        for a in ("serial", "ancilla", "ancilla2", "ancilla3", "perfeat", "perfeat_anc", "perfeat_par2"):
            C.append((a, "su", 1, cell(d=d, K=E, arch=a)))
            if not quick: C.append((a, "su", 1, cell(d=d, K=E, arch=a, init="smallmid:0.1")))
            for r in (1, 2, 4):
                if a != "serial": C.append((a, "lean", r, cell(d=d, K=E, arch=a, block="lean", reps=r)))
    return [x for x in C if not check(x[3])]
