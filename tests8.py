"""nb8: (1) rank against the off-diagonal DLA bound, (2) do rank-sufficient circuits train reliably, (3) entangling feature maps."""
from mdlib import *
def deltas(m):
    """Delta_l = N^2 - sum_k n_k^2 per encoding layer, n_k = multiplicities of the joint eigenspaces of the layer's feature generators."""
    out = []
    for l in range(m.L):
        gen = np.einsum("gj,gb->jb", m.A[l], m.S[l])                    # generator of feature j, eigenvalue on basis state b
        _, cnt = np.unique(np.round(gen.T, 9), axis=0, return_counts=True); out.append(m.N**2-int(np.sum(cnt**2)))
    return out
def rank_row(c, draws=2):
    """generic rank of the coefficient Jacobian (fixed output, blocks only), coefficients the circuit reaches, and the bound
    sum_l Delta_l + dim g (universal blocks; for layers with different commutants this is the unchecked extension in the DLA note)."""
    c = {**c, "out": "fixed"}; m = Circ(c); d, E = m.d, m.E; n = 2*E+2; X = jnp.asarray(tensor_grid(n, d)); g = jax.jit(m.raw); rk = re = 0; cond = []
    for s in range(draws):
        p, a = m.init(np.random.default_rng(s)); a = jax.tree_util.tree_map(jnp.asarray, a)
        C = np.abs(np.fft.fftn(np.asarray(g(p, a, X)).reshape((n,)*d)))/n**d; re = max(re, int((C > 1e-10).sum()))
        x, un = ravel_pytree({"th": p["th"]}); J = np.asarray(jax.jit(jax.jacfwd(lambda x: m.raw({**p, **un(x)}, a, X)))(x)); sv = np.linalg.svd(J, compute_uv=False)
        r = int((sv > 1e-9*sv[0]).sum()); rk = max(rk, r); cond.append(sv[0]/sv[r-1])
    D = deltas(m); su = c["block"] == "su"
    return dict(qubits=m.n, layers=m.L, params=int(x.size), coefficients=(2*m.K+1)**d, box=(2*E+1)**d, reachable=re, rank=rk,
                bound=(sum(D)+m.N**2-1) if su else None, delta_per_layer=sorted(set(D)), cond=float(np.median(cond)))
# ------------------------------------------------------------------ 1 · rank law
RANK_CIRCUITS = {  # label: axes
    "1 qubit": dict(arch="serial"), "qubit + ancilla": dict(arch="ancilla"), "qubit + 2 ancillas": dict(arch="ancilla2"), "qubit + 3 ancillas": dict(arch="ancilla3"),
    "2 qubits, both encode": dict(arch="shared2"), "1 qubit per feature": dict(arch="perfeat"), "1 qubit + ancilla per feature": dict(arch="perfeat_anc"),
    "2 qubits per feature": dict(arch="perfeat_par2"), "1 per feature + XX(x_i+x_j)": dict(arch="perfeat", zz="sum"), "1 per feature + XX alternating sign": dict(arch="perfeat", zz="alt"),
    "1 per feature + XX(x_i+x_j) and XX(x_i-x_j)": dict(arch="perfeat", zz="both")}
def rank_cases(d=2, Es=(2, 3, 4, 5, 6), circuits=RANK_CIRCUITS, **kw):
    for lab, a in circuits.items():
        for E in Es:
            c = cell(d=d, K=E, **{**a, **kw})
            if not check(c): yield lab, E, c
# ------------------------------------------------------------------ 2 · rank-sufficient circuits
NESTED = {"serial teachers": ("teacher:serial", ["serial", "ancilla", "ancilla2", "ancilla3"]), "one-qubit-per-feature teachers": ("teacher:perfeat", ["perfeat", "perfeat_anc"])}
def cure_cells(Ks=(3, 4, 6), seeds=10, lm=True):
    C = []
    for K in Ks:
        for tgt, archs in NESTED.values():
            C += [cell(d=2, K=K, arch=a, target=tgt, seeds=seeds) for a in archs]
        C += [cell(d=2, K=K, arch=a, target=t, seeds=seeds) for a in ("serial", "ancilla", "ancilla2", "ancilla3", "perfeat", "perfeat_anc", "perfeat_par2") for t in ("dense", "decay")]
    if lm: C += [{**c, "opt": "lm", "lm_iters": 200} for c in C if degree(c) <= 4]
    return C
def cure_cells_3d(seeds=10):
    L = dict(d=3, K=2, block="lean", reps=2, post=True, seeds=seeds)
    return [cell(**L, arch=a, target=t) for a in ("perfeat", "perfeat_anc", "ancilla2", "ancilla3") for t in ("teacher:perfeat", "dense")]
# ------------------------------------------------------------------ 3 · entangling feature maps
ZZ_TARGETS = ["dense", "decay", "cp1", "cp2", "cp3", "ridge", "antiridge", "teacher:perfeat"]
def zz_cells(seeds=10):
    C = []
    for K, modes in ((4, ["none", "sum", "diff", "alt"]), (6, ["none", "sum", "alt", "both"])):          # same spectrum box, fewer layers with XX
        C += [cell(d=2, K=K, arch="perfeat", zz=z, target=t, seeds=seeds) for z in modes for t in ZZ_TARGETS]
    C += [cell(d=2, K=2, extra=x, arch="perfeat", zz=z, target=t, seeds=seeds) for x, z in ((0, "none"), (2, "none"), (2, "sum"), (2, "alt")) for t in ZZ_TARGETS]   # same target, 2 or 4 layers
    C += [cell(d=2, K=4, arch="perfeat_anc", zz=z, target=t, seeds=seeds) for z in ("none", "sum") for t in ("dense", "cp3", "teacher:perfeat")]
    return C
def zz_cells_3d(seeds=10):
    return [cell(d=3, K=3, arch="perfeat", zz=z, target=t, seeds=seeds) for z in ("none", "sum") for t in ("dense", "decay", "eggcarton", "ridge", "pair")]
