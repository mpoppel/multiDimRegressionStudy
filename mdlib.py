"""mdlib: exploratory engine for 'does QML regression get harder with input dimension, and what gets harder?'

Pure JAX state-vector simulation (no PennyLane), float64. One *cell* = one configuration (dict); it is run for many
seeds (each seed = own target + own initialisation) and, for Adam/GD, several learning rates. Every cell is cached as
one json file, so any notebook can be interrupted and resumed; changing a config gives a new file.

Circuit: B_0, then L times [encoding layer, B_l]. Encoding = RX(w.x), readout in Z. See DEFAULT for all axes.
"""
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import json, hashlib, itertools, time, functools, pathlib, traceback
import numpy as np, pandas as pd
import jax, jax.numpy as jnp
from jax.flatten_util import ravel_pytree
FP32 = os.environ.get("MDLIB_FP32") == "1"                          # nb15: run the whole engine in single precision (float32 / complex64)
jax.config.update("jax_enable_x64", not FP32)

VERSION = 1          # bump when a change in this file invalidates cached cells

DEFAULT = dict(
    d=2,             # number of input features
    T=6,             # series 'same circuit': T encodings in total, so target degree K = T/d. Set T=None to use K
    K=None,          # series 'same degree': target degree per feature (used if T is None)
    extra=0,         # encodings per feature beyond the target degree
    arch="ancilla",  # serial | ancilla | ancilla2 | shared2 | perfeat | perfeat_anc | perfeat_anc1 | ancilla3 | perfeat_par2 | single (one layer, d*E qubits) | mlp | linfourier
    order="alt",     # alt (x1x2x1x2) | block (x1x1x2x2) | mirror (x1x2x2x1) | repN | random   (sequential archs only)
    block="su",      # su (universal SU(2^n)) | lean (Rot + CNOT ring)
    reps=1,          # repetitions inside a lean block
    first=True,      # trainable block before the first encoding?
    enc="unary",     # unary | ternary | trainable (own weight per gate) | dense (each gate gets a trainable w.x)
    readout="z0",    # z0 | zmean | z1 (second qubit) | zlearn (trainable weights on all Z) | parity
    out="scale",     # scale (trainable scale + bias) | fixed
    init="haar",     # haar | small (near identity, sd 0.1) | gauss1 (around identity, sd 1) | smallmid:eps | noflip:eps (universal blocks; see Circ.init)
    target="dense",  # see make_target
    noise=0.0,       # label noise, sd relative to the target sd
    sampling="exact",# exact (tensor grid, or 4096 uniform points if larger) | random
    ratio=4.0,       # sampling='random': training points = ratio * (2K+1)^d
    xrange=1.0,      # inputs in [-pi*xrange, pi*xrange]; <1 only with sampling='random'
    rho=0.0,         # correlation between features (Gaussian copula); >0 only with sampling='random'
    opt="adam",      # adam | gd | lm
    lrs=(0.003, 0.01, 0.03, 0.1, 0.3), steps=3000,   # adam / gd
    lm_iters=150,
    seeds=10, seed0=0,
)
_OLD = list(DEFAULT)
# axes added later (Oh et al. 2026, arXiv:2609.35489); at their default value they do not change a cell's id, so old results stay valid
DEFAULT.update(
    ent="cnot",      # lean blocks: cnot (ring) | star (CZ from qubit 0 to all) | path (CZ chain 0-1-2-...)
    post=False,      # lean blocks: extra rotation layer after the entangler ('Expose' at the readout, 'Align' at the encoder)
    ent_first=True,  # lean blocks: entangler also before the first encoding? False = product state enters the encoder
    zz="none",       # entangling feature map (perfeat, perfeat_anc): each layer also gets RXX(x_i +- x_j) on every pair of encoding qubits;
                     # RXX commutes with the RX encodings (= ZZ on an RZ-encoded circuit). sum | diff | alt (sign alternates by layer) | both.
                     # A layer then raises each feature's degree by 1+(d-1) (both: 1+2(d-1)), so there are E/that many layers: same spectrum box.
)
CORE = list(DEFAULT)
# ------------------------------------------------------------------ circuits
class Circ:
    """Layers have shape (L, G): G encoding gates per layer, qubit index q[l,g], weights A[l,g,:] over features."""
    def __init__(s, c):
        d = c["d"]; K = degree(c); E = K + c["extra"]; s.d, s.K, s.E = d, K, E
        if c["enc"] == "ternary":
            E = int(np.ceil(np.log(2*E+1)/np.log(3) - 1e-9))
        s.Egates = E
        arch = c["arch"]
        if c["order"] == "alt": seq = list(range(d))*E
        elif c["order"] == "block": seq = [j for j in range(d) for _ in range(E)]
        elif c["order"].startswith("rep"):                        # rep4 = (x1 four times, x2 four times, ...) repeated; Perez-Salinas et al. Eq. (6)
            r = int(c["order"][3:])
            if E % r: raise ValueError("rep length must divide the encodings per feature")
            seq = [j for _ in range(E//r) for j in range(d) for _ in range(r)]
        elif c["order"] == "mirror": seq = [j for e in range(E) for j in (range(d) if e % 2 == 0 else reversed(range(d)))]
        elif c["order"].startswith("seq:"):                       # explicit order, features 1-based: seq:11212122 (nb14)
            seq = [int(ch)-1 for ch in c["order"][4:]]
            if sorted(seq) != sorted(list(range(d))*E): raise ValueError(f"order {c['order']} must use each of the {d} features exactly {E} times")
        else: seq = list(np.random.default_rng(12345).permutation(list(range(d))*E))
        if arch in ("serial", "ancilla", "ancilla2", "ancilla3"):
            s.n = {"serial": 1, "ancilla": 2, "ancilla2": 3, "ancilla3": 4}[arch]; lay = [[(0, j)] for j in seq]
        elif arch == "shared2":
            if len(seq) % 2: raise ValueError("shared2 needs an even number of encodings")
            s.n = 2; lay = [[(0, seq[i]), (1, seq[i+1])] for i in range(0, len(seq), 2)]
        elif arch == "single": s.n = d*E; lay = [[(q, q % d) for q in range(d*E)]]     # one encoding layer, every encoding on its own qubit
        elif arch == "perfeat": s.n = d; lay = [[(j, j) for j in range(d)] for _ in range(E)]
        elif arch == "perfeat_anc": s.n = 2*d; lay = [[(j, j) for j in range(d)] for _ in range(E)]
        elif arch == "perfeat_anc1": s.n = d+1; lay = [[(j, j) for j in range(d)] for _ in range(E)]     # nb19: one encoded qubit per feature + one shared ancilla (universal blocks up to d=3)
        elif arch == "perfeat_par2":
            if E % 2: raise ValueError("perfeat_par2 needs an even E")
            s.n = 2*d; lay = [[(2*j+k, j) for j in range(d) for k in (0, 1)] for _ in range(E//2)]
        else: raise ValueError(arch)
        zz = c.get("zz", "none")
        if zz != "none":
            if arch not in ("perfeat", "perfeat_anc") or c["enc"] == "ternary": raise ValueError("zz needs perfeat or perfeat_anc and no ternary encoding")
            if d < 2: raise ValueError("zz needs d >= 2")
            npf = 1+(d-1)*(2 if zz == "both" else 1)
            if E % npf: raise ValueError(f"zz={zz}: encodings per feature must be a multiple of {npf}")
            lay = lay[:E//npf]
            for l in range(len(lay)):
                sg = {"sum": [1], "diff": [-1], "alt": [1 if l % 2 == 0 else -1], "both": [1, -1]}[zz]
                lay[l] = lay[l] + [("pair", (i, j), sv) for i in range(d) for j in range(i+1, d) for sv in sg]
        if c["block"] == "su" and s.n > 4: raise ValueError("universal blocks only up to 4 qubits")
        if s.n > 8: raise ValueError("more than 8 qubits")
        s.L, s.G = len(lay), len(lay[0]); s.N = 2**s.n
        A = np.zeros((s.L, s.G, d)); q = np.zeros((s.L, s.G), int); cnt = np.zeros(d, int)
        s.bits = np.array(list(itertools.product([1., -1.], repeat=s.n)))        # (N, n) Z eigenvalues
        S = np.zeros((s.L, s.G, s.N))                                             # eigenvalues of each encoding generator (in the H frame)
        for l, gs in enumerate(lay):
            for g, e in enumerate(gs):
                if e[0] == "pair":
                    (i, j), sv = e[1], e[2]; q[l, g] = i; A[l, g, i] = 1.; A[l, g, j] = sv; S[l, g] = s.bits[:, i]*s.bits[:, j]
                else:
                    qq, j = e; q[l, g] = qq; A[l, g, j] = 3.0**cnt[j] if c["enc"] == "ternary" else 1.0; cnt[j] += 1; S[l, g] = s.bits[:, qq]
        s.A, s.q, s.S, s.c = A, q, S, c
        s.par = s.bits.prod(1)
        H = np.array([[1, 1], [1, -1]])/np.sqrt(2); s.H = functools.reduce(np.kron, [H]*s.n).astype(complex)
        s.gens = pauli_basis(s.n) if c["block"] == "su" else None                # (4^n-1, N, N)
        s.ent = entangler(s.n, c["ent"])
    # --- parameters
    def init(s, rng, kind=None):
        c = s.c; kind = kind or c["init"]; nb = s.L+1; p, aux = {}, {}
        name, _, arg = kind.partition(":")
        if name in ("smallmid", "noflip"):
            # middle blocks near no-flip (ICML paper, Section 'Starting near no-flip'); end blocks Haar. Blocks act in the frame
            # where every encoding is diagonal after conjugation by H (see raw), so B = H D H with D diagonal commutes with all encodings.
            #   smallmid:eps  middle block = exp(-i eps/2 v.P), v a random unit vector over the Pauli words (rotation by about eps)
            #   noflip:eps    middle block = H diag(e^{i phi}) H, phi uniform, tilted by exp(-i eps/2 v.P)
            if c["block"] != "su": raise ValueError("smallmid / noflip starts need universal blocks")
            eps = float(arg) if arg else (.1 if name == "smallmid" else .1); P = 4**s.n-1; gens = s.gens
            def tilt():
                v = rng.normal(size=P); v /= np.linalg.norm(v); return np.asarray(expm_fixed(jnp.asarray(-0.5j*eps*np.tensordot(v, gens, axes=1))))
            base = [haar(s.N, rng)]
            for _ in range(nb-2):
                if name == "smallmid": base.append(tilt())
                else: D = np.diag(np.exp(1j*rng.uniform(0, 2*np.pi, s.N))); base.append(tilt() @ (s.H @ D @ s.H))
            base.append(haar(s.N, rng)); aux["base"] = np.stack(base); p["th"] = np.zeros((nb, P))
        elif c["block"] == "su":
            P = 4**s.n-1
            if kind == "haar": aux["base"] = np.stack([haar(s.N, rng) for _ in range(nb)]); p["th"] = np.zeros((nb, P))
            else:
                aux["base"] = np.stack([np.eye(s.N, dtype=complex)]*nb)
                p["th"] = rng.normal(size=(nb, P))*({"small": .1, "gauss1": 1.}[kind])
        else:
            sh = (nb, c["reps"]+int(c["post"]), s.n, 3)
            p["th"] = rng.uniform(0, 2*np.pi, sh) if kind == "haar" else rng.normal(size=sh)*({"small": .1, "gauss1": 1.}[kind])
            aux["base"] = np.zeros(())
        if c["enc"] == "trainable": p["a"] = np.ones((s.L, s.G))
        if c["enc"] == "dense": p["a"] = s.A.copy()
        if c["readout"] == "zlearn": p["w"] = np.eye(s.n)[0]
        if c["out"] == "scale": p["sc"] = np.ones(()); p["b"] = np.zeros(())
        return p, aux
    def blocks(s, p, aux):
        th = p["th"]
        if s.c["block"] == "su":
            M = -0.5j*jnp.tensordot(th.astype(complex), jnp.asarray(s.gens), axes=1)
            B = expm_fixed(M) @ aux["base"]
        else:
            R = rot(th)                                           # (nb, reps, n, 2, 2)
            ent = jnp.asarray(s.ent); B = jnp.eye(s.N, dtype=complex)[None]
            for r in range(th.shape[1]):
                K = R[:, r, 0]
                for k in range(1, s.n): K = jnp.einsum("bij,bkl->bikjl", K, R[:, r, k]).reshape(K.shape[0], K.shape[1]*2, -1)
                if r == s.c["reps"]: B = K @ B                    # closing rotation layer (post=True)
                elif s.c["ent_first"]: B = (ent @ K) @ B
                else: B = jnp.concatenate([K[:1], ent @ K[1:]]) @ B
        if not s.c["first"]: B = B.at[0].set(jnp.eye(s.N))
        return B
    def raw(s, p, aux, X):
        B = s.blocks(p, aux); H = jnp.asarray(s.H)
        first = (H @ B[0])[:, 0]; mid = H @ B[1:] @ H             # RX = H RZ H; last block: undo the final H below
        A = jnp.asarray(s.A)
        if s.c["enc"] == "trainable": A = A*p["a"][..., None]
        if s.c["enc"] == "dense": A = p["a"]
        Lb = jnp.asarray(s.S)                                     # (L, G, N)
        st0 = jnp.broadcast_to(first, (X.shape[0], s.N))
        def step(st, z):
            a, b, W = z
            ph = jnp.exp(-0.5j*((X @ a.T) @ b))                   # (M, N)
            return (st*ph) @ W.T, None
        st, _ = jax.lax.scan(step, st0, (A, Lb, mid))
        st = st @ H.T
        pr = jnp.abs(st)**2
        ro = s.c["readout"]
        if ro == "parity": o = pr @ jnp.asarray(s.par)
        else:
            z = pr @ jnp.asarray(s.bits)
            o = z[:, 0] if ro == "z0" else z[:, 1] if ro == "z1" else z.mean(1) if ro == "zmean" else z @ p["w"]
        return o
    def f(s, p, aux, X):
        o = s.raw(p, aux, X)
        return p["sc"]*o + p["b"] if s.c["out"] == "scale" else o

class MLP:
    """tanh network with about as many parameters as the 'ancilla' circuit of the same cell."""
    def __init__(s, c):
        ref = Circ({**c, "arch": "ancilla", "block": "su", "enc": "unary"}); P = 15*(ref.L+1)
        s.c, s.d, s.K, s.E = c, c["d"], ref.K, ref.E
        # one hidden layer on inputs (cos x, sin x), so that periodicity is built in
        s.w = max(2, round((P-1)/(2*s.d+2))); s.n = 0; s.L = ref.L
    def init(s, rng, kind=None):
        D = 2*s.d
        return dict(W=rng.normal(size=(D, s.w))/np.sqrt(D), v=rng.uniform(-1, 1, s.w), u=rng.normal(size=s.w)/np.sqrt(s.w), b=np.zeros(())), {"base": np.zeros(())}
    def f(s, p, aux, X):
        Z = jnp.concatenate([jnp.cos(X), jnp.sin(X)], 1)
        return jnp.tanh(Z @ p["W"] + p["v"]) @ p["u"] + p["b"]
class LinFourier:
    """linear model with every Fourier feature of the box {-E..E}^d, trained with the same optimiser."""
    def __init__(s, c):
        s.c, s.d, s.K = c, c["d"], degree(c); s.E = s.K + c["extra"]; s.F = half_box(s.E, s.d)
        if len(s.F) > 3000: raise ValueError("too many Fourier features")
        s.n = 0; s.L = 0
    def init(s, rng, kind=None): return dict(a=np.zeros(len(s.F)), b=np.zeros(len(s.F))), {"base": np.zeros(())}
    def f(s, p, aux, X):
        Z = X @ jnp.asarray(s.F, float).T; return jnp.cos(Z) @ p["a"] + jnp.sin(Z) @ p["b"]
def make_model(c): return MLP(c) if c["arch"] == "mlp" else LinFourier(c) if c["arch"] == "linfourier" else Circ(c)

def degree(c):
    if c["T"] is not None:
        if c["T"] % c["d"]: raise ValueError(f"T={c['T']} not divisible by d={c['d']}")
        return c["T"]//c["d"]
    return c["K"]
def haar(N, rng):
    q, r = np.linalg.qr(rng.normal(size=(N, N))+1j*rng.normal(size=(N, N))); return q*(np.diag(r)/abs(np.diag(r)))
def pauli_basis(n):
    P = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    return np.array([functools.reduce(np.kron, t) for t in itertools.product(P, repeat=n)])[1:].astype(complex)
def cnot_ring(n):
    N = 2**n; U = np.eye(N)
    edges = [] if n == 1 else [(0, 1)] if n == 2 else [(i, (i+1) % n) for i in range(n)]
    for a, b in edges:
        M = np.zeros((N, N))
        for x in range(N): M[x ^ (((x >> (n-1-a)) & 1) << (n-1-b)), x] = 1
        U = M @ U
    return U.astype(complex)
def entangler(n, kind):
    if kind == "cnot": return cnot_ring(n)
    b = np.array(list(itertools.product([0, 1], repeat=n))); ed = [(0, k) for k in range(1, n)] if kind == "star" else [(k, k+1) for k in range(n-1)]
    return np.diag(np.prod([np.where(b[:, i] & b[:, j], -1, 1) for i, j in ed], 0) if ed else np.ones(2**n)).astype(complex)
def rot(t):
    a, b, c = t[..., 0], t[..., 1], t[..., 2]; cb, sb = jnp.cos(b/2), jnp.sin(b/2)
    return jnp.stack([jnp.stack([jnp.exp(-.5j*(a+c))*cb, -jnp.exp(-.5j*(a-c))*sb], -1),
                      jnp.stack([jnp.exp(.5j*(a-c))*sb, jnp.exp(.5j*(a+c))*cb], -1)], -2)
def expm_fixed(M, s=6, order=12):
    """exp of small anti-Hermitian matrices by fixed-order scaling and squaring (no branches, fast under vmap)."""
    M = M/2**s; I = jnp.eye(M.shape[-1], dtype=M.dtype); E = I
    for k in range(order, 0, -1): E = I + (M @ E)/k
    for _ in range(s): E = E @ E
    return E
# ------------------------------------------------------------------ targets
def box(K, d): return np.array(list(itertools.product(range(-K, K+1), repeat=d)))
def half_box(K, d):
    F = box(K, d); return F[len(F)//2:]                           # lexicographic order: second half = 0 and one of each +-pair
FOURIER = "dense decay sparse additive pair inter1 inter2 inter3 symmetric low nuis ridge antiridge eggcarton dcorner dnocorner".split()
# also: cp<mask> = equal-sized corner pairs with random phases; pair i has signs (+, s_2, ..., s_d), bit j-2 of i set when s_j = -1. cp1 = aligned corner only
def is_fourier(t): return t in FOURIER or (t.startswith("cp") and t[2:].isdigit())
TARGETS = ["teacher"] + FOURIER + ["product", "bump", "poly"]
def fourier_target(kind, K, d, rng):
    F = half_box(K, d); nz = (F != 0).sum(1); a = np.abs(F)
    w = np.ones(len(F))
    if kind == "dense": pass                                      # all coefficients, same size
    elif kind == "decay": w = 1/(1+a.sum(1))                      # 1/(1+|w|_1)
    elif kind == "sparse": w[:] = 0; w[rng.choice(np.arange(1, len(F)), min(4, len(F)-1), replace=False)] = 1
    elif kind == "additive": w = (nz <= 1)*1.                     # no feature interactions
    elif kind == "pair": w = (nz <= 2)*1.                         # at most pairwise interactions
    elif kind.startswith("inter"): w = (nz == int(kind[5:]))*1.   # interactions of exactly this order
    elif kind == "low": w = (a.max(1) <= max(1, K//2))*1.         # only the lower half of the spectrum
    elif kind == "nuis": w = (a[:, 1:].sum(1) == 0)*1.            # depends on x1 only; the other features are irrelevant
    elif kind == "symmetric": pass
    elif kind in ("ridge", "antiridge", "eggcarton") or kind.startswith("cp"): w[:] = 0
    elif kind in ("dcorner", "dnocorner"): w = (a == K).all(1)*1. if kind == "dcorner" else 1-(a == K).all(1)   # the dense target split into its corners and the rest
    else: raise ValueError(kind)
    w[nz == 0] = 0
    ca, cb = rng.normal(size=len(F))*w, rng.normal(size=len(F))*w
    if kind in ("ridge", "antiridge"):
        s = np.ones(d, int)
        if kind == "antiridge": s[1::2] = -1
        ca[:] = cb[:] = 0; i = np.where((F == K*s).all(1) | (F == -K*s).all(1))[0][0]; ca[i] = 1
    if kind == "eggcarton": ca[:] = cb[:] = 0; ca[(a == K).all(1)] = 1
    if kind.startswith("cp"):
        mask = int(kind[2:]); ca[:] = cb[:] = 0
        if not 0 < mask < 2**(2**(d-1)): raise ValueError(f"corner mask {mask} needs 1..{2**(2**(d-1))-1} for d={d}")
        idx = np.where((a == K).all(1))[0]; ph = rng.uniform(0, 2*np.pi, len(idx))
        for i, p in zip(idx, ph):
            pi = sum(1 << (j-1) for j in range(1, d) if F[i, j] < 0)
            if mask >> pi & 1: ca[i], cb[i] = np.cos(p), np.sin(p)
    if not np.any(ca) and not np.any(cb): raise ValueError(f"target {kind} is empty for d={d}, K={K}")
    keep = (ca != 0) | (cb != 0); F, ca, cb = F[keep], ca[keep], cb[keep]
    perms = list(itertools.permutations(range(d))) if kind == "symmetric" else [tuple(range(d))]
    def f(X):
        y = 0
        for pm in perms:
            for i in range(0, len(F), 512):
                Z = X[:, pm] @ F[i:i+512].T; y = y + np.cos(Z) @ ca[i:i+512] + np.sin(Z) @ cb[i:i+512]
        return y
    return f
def make_target(c, seed):
    """callable X -> y, normalised to zero mean and max|y| = 1 (teacher with out='fixed' is left as it is)."""
    kind, d, K = c["target"], c["d"], degree(c); rng = np.random.default_rng([777, seed])
    if kind.startswith("teacher"):                                # 'teacher' = same circuit; 'teacher:serial' = another one
        tc = dict(c, out="fixed"); tc["arch"] = kind.split(":")[1] if ":" in kind else c["arch"]
        if tc["arch"] in ("mlp", "linfourier"): tc["arch"] = "ancilla"; tc["block"] = "su"; tc["enc"] = "unary"
        m = Circ(tc); p, aux = m.init(rng, "haar"); g = jax.jit(m.f); raw = lambda X: np.asarray(g(p, aux, jnp.asarray(X)))
        if c["out"] == "fixed": return raw
    elif kind.startswith("match"):                                # match[T][_scr][@source circuit]
        k, _, src = kind.partition("@"); cc = {**c, "reps": 1, "block": "su", "ent": "cnot", "post": False, "ent_first": True, "order": "alt", "readout": "z0", **MATCH_SRC[src]} if src else c
        raw = matched_target(cc, seed, k.endswith("_scr"), k.startswith("matchT"))
    elif kind == "product":                                       # random separable product of 1D series
        fs = [fourier_target("dense", K, 1, rng) for _ in range(d)]; raw = lambda X: np.prod([fs[j](X[:, [j]]) for j in range(d)], 0)
    elif kind == "bump":                                          # not band-limited
        m0 = rng.uniform(-1.5, 1.5, (3, d)); a0 = rng.normal(size=3); raw = lambda X: sum(a*np.exp(-((X-m)**2).sum(1)/2) for a, m in zip(a0, m0))
    elif kind == "poly":
        Q = rng.normal(size=(d, d)); l = rng.normal(size=d); raw = lambda X: np.einsum("mi,ij,mj->m", X, Q, X)/np.pi**2 + X @ l/np.pi
    elif is_fourier(kind): raw = fourier_target(kind, K, d, rng)
    else: raise ValueError(f"unknown target {kind}")
    R = np.random.default_rng(5).uniform(-np.pi, np.pi, (4096, d))
    if len(box(K, d)) <= 4096 and (2*K+2)**d <= 8192: R = np.concatenate([R, tensor_grid(2*K+2, d)])
    y = raw(R); mu = y.mean() if kind in ("bump", "poly") else 0.; mx = np.abs(y-mu).max()
    return lambda X: (raw(X)-mu)/mx
# ---- circuit-generated targets with the same spectrum for every architecture
#  match     : output of the same circuit, at parameters optimised so that the power per group (interaction order x top frequency or not)
#              and the effective number of coefficients equal a common reference. Has an exact solution.
#  match_scr : same coefficient magnitudes, random phases. Same spectrum, no guarantee that the circuit can produce it.
#  matchT    : also the same tensor rank (stable rank of the coefficient tensor's unfoldings = how far from separable), d >= 2
#  ...@star  : the target of another circuit, e.g. match@star, so that every model is trained on identical functions
TENSOR_RANK = 2.6
MATCH_SRC = {"lean": dict(arch="perfeat", block="lean", reps=2, post=True), "star": dict(arch="single", block="lean", ent="star", post=True), "ring": dict(arch="single", block="lean", post=True), "ancilla": dict(arch="ancilla"), "serial": dict(arch="serial"), "perfeat": dict(arch="perfeat")}
def tensor_rank(C, xp=np):
    o = 0.
    for k in range(C.ndim):
        A = xp.moveaxis(C, k, 0).reshape(C.shape[k], -1); G = A @ A.conj().T; o = o + xp.real(xp.trace(G))**2/(xp.sum(xp.abs(G)**2)+1e-30)
    return o/C.ndim
def spec_groups(K, d):
    n = 2*K+2; k = np.abs(np.fft.fftfreq(n, 1/n)).round().astype(int); G = np.stack(np.meshgrid(*[k]*d, indexing="ij"), -1).reshape(-1, d)
    o = (G > 0).sum(1); mx = G.max(1); l1 = G.sum(1); inb = mx <= K; gid = np.where((o > 0) & inb, 2*(o-1)+(mx == K), -1); ids = sorted(set(gid[gid >= 0]))
    M = np.stack([gid == i for i in ids]).astype(float); w = np.where(gid >= 0, 1/(1+l1), 0.); ref = M @ w/w.sum()     # reference power ~ 1/(1+|w|_1)
    return M, ref, max(2., .27*((2*K+1)**d-1))
def spectrum_stats(y, K, d):
    M, ref, ne = spec_groups(K, d); P = np.abs(np.fft.fftn(y.reshape((2*K+2,)*d)).ravel())**2; P = P*(M.sum(0) > 0); P = P/P.sum(); return M @ P, 1/np.sum(P**2), ref, ne
def matched_params(c, block, tens=False, n=10, steps=None, lr=.03):
    steps = steps or (2500 if tens else 800)
    tc = dict(c, out="fixed", init="haar"); m = Circ(tc); d, K = c["d"], degree(c); M, ref, ne = spec_groups(K, d)
    key = hashlib.sha1(json.dumps({k: tc[k] for k in ("d", "arch", "order", "block", "reps", "first", "enc", "readout", "extra", "ent", "post", "ent_first")} | {"K": K, "b": block} | ({"tr": TENSOR_RANK, "v": 2} if tens else {}), sort_keys=True).encode()).hexdigest()[:12]
    fn = pathlib.Path("targets")/f"{key}.npz"; ini = [m.init(np.random.default_rng([777, block*n+i]), "haar") for i in range(n)]
    if fn.exists(): th = np.load(fn)["th"]
    else:
        X = jnp.asarray(tensor_grid(2*K+2, d)); Mj, rj = jnp.asarray(M), jnp.asarray(ref); inb = jnp.asarray(M.sum(0) > 0)
        def loss(th, p, ax):
            C = jnp.fft.fftn(m.raw({**p, "th": th}, ax, X).reshape((2*K+2,)*d))/len(X); P = jnp.abs(C.ravel())**2*inb; t = P.sum(); P = P/(t+1e-12)
            tr = 4*(tensor_rank(C.at[(0,)*d].set(0.), jnp)-TENSOR_RANK)**2 if tens and d > 1 else 0.
            return tr + 20*jnp.sum((Mj @ P-rj)**2) + (jnp.log(1/jnp.sum(P**2))-jnp.log(ne))**2*(d > 1) + 10*jnp.maximum(0., .15-jnp.sqrt(t+1e-16))**2   # last term: output sd at least 0.15
        def one(a):
            p, ax = a; g = jax.value_and_grad(loss)
            def st(s, t):
                th, m1, v1, bt, bl = s; l, gr = g(th, p, ax); bt = jnp.where(l < bl, th, bt); bl = jnp.minimum(l, bl); m1 = .9*m1+.1*gr; v1 = .999*v1+.001*gr*gr
                return (th-lr*(m1/(1-.9**(t+1.)))/(jnp.sqrt(v1/(1-.999**(t+1.)))+1e-8), m1, v1, bt, bl), None
            th = p["th"]; z = jnp.zeros_like(th); s, _ = jax.lax.scan(st, (th, z, z, th, jnp.inf), jnp.arange(steps)); return s[3]
        th = np.asarray(jax.jit(lambda a: jax.lax.map(one, a, batch_size=n))((stack([i[0] for i in ini]), stack([i[1] for i in ini])))); fn.parent.mkdir(exist_ok=True); np.savez(fn, th=th)
    return m, th, ini
_mp = {}
def matched_target(c, seed, scramble, tens=False):
    kk = (json.dumps({k: c[k] for k in CORE if k not in ("target", "seeds", "seed0", "lrs", "steps", "opt", "lm_iters", "noise", "out")}, sort_keys=True), seed//10, tens)
    if kk not in _mp: _mp[kk] = matched_params(c, seed//10, tens)
    m, th, ini = _mp[kk]; p, ax = ini[seed % 10]; p = {**p, "th": jnp.asarray(th[seed % 10])}; g = jax.jit(m.raw); f = lambda X: np.asarray(g(p, ax, jnp.asarray(X)))
    d, K = c["d"], degree(c); F = half_box(K, d); Xg = tensor_grid(2*K+2, d); y = f(Xg); C = np.exp(-1j*(Xg @ F.T)).T @ y/len(Xg); mean = C[0].real
    if not scramble: return lambda X: f(X)-mean
    ph = np.random.default_rng([888, seed]).uniform(0, 2*np.pi, len(F)); C = C*np.exp(1j*ph); C[0] = 0
    return lambda X: 2*np.real(np.exp(1j*(X @ F.T)) @ C)
def tensor_grid(n, d): return np.array(list(itertools.product(-np.pi+2*np.pi*np.arange(n)/n, repeat=d)))
def sample_x(c, M, rng):
    d = c["d"]
    if c["rho"] > 0:
        from scipy.stats import norm
        z = np.sqrt(c["rho"])*rng.normal(size=(M, 1)) + np.sqrt(1-c["rho"])*rng.normal(size=(M, d)); u = norm.cdf(z)
    else: u = rng.uniform(size=(M, d))
    return (2*u-1)*np.pi*c["xrange"]
def train_x(c):
    d, K = c["d"], degree(c); E = K + c["extra"]; rng = np.random.default_rng([99, d])
    if c["sampling"] == "exact":
        if c["xrange"] != 1 or c["rho"] != 0: raise ValueError("xrange/rho need sampling='random'")
        return tensor_grid(2*E+2, d) if (2*E+2)**d <= 4096 else sample_x(c, 4096, rng)
    return sample_x(c, int(min(8192, max(8, round(c["ratio"]*(2*K+1)**d)))), rng)
# ------------------------------------------------------------------ optimisers
def n_chunk(P, M, N, lm):
    per = 16.*M*max(N, 2)*(P if lm else 20)*2; return int(np.clip(MEM_BYTES/per, 1, 512))
MEM_BYTES = 2e9      # rough working memory for one batch of runs; raise on the GPU
def fit_first_order(model, kind, p0, aux, X, Y, lrs, steps, chunk, n_rec=60):
    """p0, aux: pytrees with leading run axis. Returns best params and loss curve (loss = MSE / var(y))."""
    inner = max(1, steps//n_rec)
    def one(a):
        p, ax, y, lr = a
        x, un = ravel_pytree(p); v0 = jnp.mean((y-y.mean())**2)
        L = lambda x: jnp.mean((model.f(un(x), ax, X)-y)**2)/v0
        vg = jax.value_and_grad(L)
        def st(s, _):
            x, m, v, t, bx, bl = s; l, g = vg(x); t = t+1
            bx = jnp.where(l < bl, x, bx); bl = jnp.minimum(l, bl)
            if kind == "adam":
                m = .9*m+.1*g; v = .999*v+.001*g*g
                x = x-lr*(m/(1-.9**t))/(jnp.sqrt(v/(1-.999**t))+1e-8)
            else: x = x-lr*g
            return (x, m, v, t, bx, bl), l
        def rec(s, _):
            s, l = jax.lax.scan(st, s, None, length=inner); return s, (l[0], jnp.min(l))
        l0, g0 = vg(x); z = jnp.zeros_like(x)
        s, (c, _) = jax.lax.scan(rec, (x, z, z, 0., x, jnp.inf), None, length=n_rec)
        return un(s[4]), s[5], c, jnp.linalg.norm(g0)
    return jax.jit(lambda a: jax.lax.map(one, a, batch_size=chunk))((p0, aux, Y, lrs)), inner
def fit_lm(model, p0, aux, X, Y, iters, chunk):
    def one(a):
        p, ax, y = a; x, un = ravel_pytree(p); v0 = jnp.sqrt(jnp.mean((y-y.mean())**2)*y.size)
        r = lambda x: (model.f(un(x), ax, X)-y)/v0
        jac = jax.jacfwd(r)
        def st(s, _):
            x, mu, l = s; R = r(x); J = jac(x); g = J.T @ R; A = J.T @ J
            dx = jnp.linalg.solve(A+mu*(jnp.diag(jnp.diag(A))+1e-9*jnp.trace(A)/A.shape[0]*jnp.eye(A.shape[0])+1e-14*jnp.eye(A.shape[0])), -g)
            ln = jnp.sum(r(x+dx)**2); ok = jnp.isfinite(ln) & (ln < l)
            return (jnp.where(ok, x+dx, x), jnp.clip(jnp.where(ok, mu/3, mu*4), 1e-12, 1e12), jnp.where(ok, ln, l)), l
        l0 = jnp.sum(r(x)**2); g0 = jnp.linalg.norm(2*jac(x).T @ r(x))
        s, c = jax.lax.scan(st, (x, 1e-2, l0), None, length=iters)
        return un(s[0]), s[2], c, g0
    return jax.jit(lambda a: jax.lax.map(one, a, batch_size=chunk))((p0, aux, Y))
# ------------------------------------------------------------------ diagnostics
def lsq_r2(c, X, Y, Xt, Yt):
    """classical reference: minimum-norm least squares on all Fourier features {-K..K}^d, same training points."""
    F = half_box(degree(c), c["d"])
    if len(F) > 2500: return [None]*len(Y)
    ph = lambda X: np.concatenate([np.cos(X @ F.T), np.sin(X @ F.T)[:, 1:]], 1)
    W = np.linalg.lstsq(ph(X), Y.T, rcond=1e-10)[0]; R = ph(Xt) @ W
    return [float(r2(Yt[i], R[:, i])) for i in range(len(Y))]
def r2(y, f): return 1-np.mean((y-f)**2)/np.var(y)
def coeff_groups(c, f_grid, t_grid, n, E):
    """target power and model error per interaction order and in the corners, as shares of the total target power (without the mean)."""
    d = c["d"]; C = np.fft.fftn(f_grid.reshape((n,)*d))/n**d; Tt = np.fft.fftn(t_grid.reshape((n,)*d))/n**d
    k = np.fft.fftfreq(n, 1/n).round().astype(int); G = np.stack(np.meshgrid(*[k]*d, indexing="ij"), -1)
    nz = (G != 0).sum(-1); e = np.abs(C-Tt)**2; p = np.abs(Tt)**2; tot = p[nz > 0].sum(); corner = (np.abs(G) == E).all(-1)
    out = {}
    for o in range(1, d+1): out[f"pow_o{o}"] = float(p[nz == o].sum()/tot); out[f"err_o{o}"] = float(e[nz == o].sum()/tot)
    out["pow_corner"] = float(p[corner].sum()/tot); out["err_corner"] = float(e[corner].sum()/tot)
    if d >= 2:                                                    # corners with equal signs vs. mixed signs
        same = corner & ((G > 0).all(-1) | (G < 0).all(-1)); mix = corner & ~same
        for nm, m in (("same", same), ("mixed", mix)): out[f"pow_corner_{nm}"] = float(p[m].sum()/tot); out[f"err_corner_{nm}"] = float(e[m].sum()/tot)
    supp = p > 1e-20*tot; out["err_leak"] = float(e[~supp].sum()/tot)          # error on frequencies the target does not contain
    return out
def jac_stats(model, p, aux, X, y=None):
    """rank and conditioning of d f / d theta on the sample points, and the share of the residual (y-f) inside the tangent space.
    At the end of a stuck run: share near 0 = local minimum (no first-order direction helps); share near 1 = slow, not stuck."""
    x, un = ravel_pytree(p); g = lambda x: model.f(un(x), aux, X)
    J = np.asarray(jax.jit(jax.jacfwd(g))(x)); U, s, _ = np.linalg.svd(J, full_matrices=False)
    k = int((s > 1e-9*s[0]).sum()); o = dict(rank=k, effrank=int((s > 1e-3*s[0]).sum()), cond=float(s[0]/s[max(k-1, 0)]))
    if y is not None:
        r = np.asarray(y-g(x)); o["resid_tangent"] = float(np.sum((U[:, :k].T @ r)**2)/np.sum(r**2)); 
        ke = o["effrank"]; o["resid_tangent_eff"] = float(np.sum((U[:, :ke].T @ r)**2)/np.sum(r**2))
    return o
# ------------------------------------------------------------------ running cells
def cell(**kw):
    bad = set(kw)-set(DEFAULT)
    if bad: raise KeyError(f"unknown axes: {bad}")
    c = {**DEFAULT, **kw}
    if "K" in kw and kw["K"] is not None and "T" not in kw: c["T"] = None
    return c
def cell_id(c): return hashlib.sha1(json.dumps({"v": VERSION, **{k: c[k] for k in CORE if k in _OLD or c[k] != DEFAULT[k]}}, sort_keys=True, default=list).encode()).hexdigest()[:14]
def check(c):
    """None if the cell is valid, else the reason."""
    try:
        make_model(c); train_x(c)
        if c["init"].partition(":")[0] in ("smallmid", "noflip") and (c["block"] != "su" or c["arch"] in ("mlp", "linfourier")): raise ValueError("smallmid / noflip starts need universal blocks")
        if is_fourier(c["target"]): fourier_target(c["target"], degree(c), c["d"], np.random.default_rng(0))
        elif c["target"].startswith("teacher:"): Circ(dict(c, arch=c["target"].split(":")[1]))
        if c["arch"] in ("mlp", "linfourier") and c["opt"] == "lm": pass
        return None
    except (ValueError, IndexError) as e: return str(e)
def stack(ts): return jax.tree_util.tree_map(lambda *a: jnp.asarray(np.stack(a)), *ts)
def take(t, i): return jax.tree_util.tree_map(lambda a: a[i], t)
DIAG_SEEDS = 4       # expensive Jacobian diagnostics for the first few seeds only
def run_cell(c):
    t0 = time.time(); model = make_model(c); d, K = c["d"], degree(c); E = K+c["extra"]; S = c["seeds"]; sd = [c["seed0"]+i for i in range(S)]
    X = train_x(c); Xt = sample_x(dict(c, ), 2000, np.random.default_rng([4, d]))
    tg = [make_target(c, s) for s in sd]; Yc = np.stack([t(X) for t in tg]); Yt = np.stack([t(Xt) for t in tg])
    Y = Yc + c["noise"]*np.stack([np.random.default_rng([31, s]).normal(size=len(X))*y.std() for s, y in zip(sd, Yc)])
    ini = [model.init(np.random.default_rng([1, s])) for s in sd]
    P = sum(np.size(a) for a in jax.tree_util.tree_leaves(ini[0][0])); N = getattr(model, "N", 2); Xj = jnp.asarray(X)
    recs = []; f = jax.jit(model.f)
    if c["opt"] == "lm":
        bp, bl, cv, g0 = fit_lm(model, stack([i[0] for i in ini]), stack([i[1] for i in ini]), Xj, jnp.asarray(Y), c["lm_iters"], n_chunk(P, len(X), N, True))
        runs = [(i, None, i) for i in range(S)]; inner = 1
    else:
        runs = [(i, lr, None) for lr in c["lrs"] for i in range(S)]
        (bp, bl, cv, g0), inner = fit_first_order(model, c["opt"], stack([ini[i][0] for i, _, _ in runs]), stack([ini[i][1] for i, _, _ in runs]),
              Xj, jnp.asarray(Y[[i for i, _, _ in runs]]), jnp.array([lr for _, lr, _ in runs]), c["steps"], n_chunk(P, len(X), N, False))
    bl, cv, g0 = np.asarray(bl), np.asarray(cv), np.asarray(g0); lsq = lsq_r2(c, X, Y, Xt, Yt)
    n = 2*E+2; integer = c["enc"] in ("unary",) and n**d <= 8192
    Xg = tensor_grid(n, d) if integer else None
    lr_best = None if c["opt"] == "lm" else c["lrs"][int(np.nanargmin([np.median(bl[[j for j, r in enumerate(runs) if r[1] == lr]]) for lr in c["lrs"]]))]
    Xd = X if len(X) <= 1500 else X[np.random.default_rng(0).choice(len(X), 1500, replace=False)]
    for j, (i, lr, _) in enumerate(runs):
        p, ax = take(bp, j), jax.tree_util.tree_map(jnp.asarray, ini[i][1])
        o = dict(seed=sd[i], lr=lr, lr_best=lr_best, is_best_lr=(lr is None or lr == lr_best), r2_train=float(1-bl[j]), r2_test=float(r2(Yt[i], np.asarray(f(p, ax, jnp.asarray(Xt))))),
                 r2_lsq=lsq[i], grad0=float(g0[j]), var_y=float(Yc[i].var()))
        for th in (.9, .99, .999):
            h = np.where(cv[j] <= 1-th)[0]; o[f"steps_{th}"] = int(h[0]*inner) if len(h) else None
        if o["is_best_lr"]:
            o["curve"] = [float(f"{v:.4g}") for v in cv[j][::max(1, len(cv[j])//60)]]
            if Xg is not None: o.update(coeff_groups(c, np.asarray(f(p, ax, jnp.asarray(Xg))), tg[i](Xg), n, E))
            if i < DIAG_SEEDS and P <= 1000:
                yd = jnp.asarray(tg[i](Xd)); q = jax.tree_util.tree_map(jnp.asarray, ini[i][0])
                o.update({k+"_init": v for k, v in jac_stats(model, q, ax, jnp.asarray(Xd), yd).items()})
                o.update({k+"_end": v for k, v in jac_stats(model, p, ax, jnp.asarray(Xd), yd).items()})
        recs.append(o)
    return dict(id=cell_id(c), version=VERSION, config={k: c[k] for k in CORE}, derived=dict(K=K, E=E, n_coeff=(2*K+1)**d, n_params=int(P), n_qubits=model.n, n_layers=model.L, n_train=len(X), seconds=time.time()-t0), runs=recs)
RESULTS = "results"                                   # where run_cells writes; use_folder("nb8") -> results/nb8
def use_folder(name):
    """write new cells to results/<name>. Cached cells are still found anywhere under results/; a cell found elsewhere is copied in,
    so results/<name> alone holds everything the notebook used (zip just that folder)."""
    global RESULTS; RESULTS = str(pathlib.Path("results")/name); pathlib.Path(RESULTS).mkdir(parents=True, exist_ok=True); print("writing to", RESULTS)
def _all_files(root=None):
    """json files of every cell: root itself if given, else results/ and all its subfolders (one file per cell id, the write folder first)."""
    if root is not None: return sorted(pathlib.Path(root).glob("*.json"))
    seen = {}; base = pathlib.Path("results")
    for d in [pathlib.Path(RESULTS), base] + sorted(p for p in base.glob("*") if p.is_dir()):
        for f in sorted(d.glob("*.json")): seen.setdefault(f.stem, f)
    return list(seen.values())
def run_cells(cells, root=None, tag="misc", verbose=True):
    """run all cells that are not cached yet. Invalid combinations are skipped; a failing cell is logged and skipped."""
    root = pathlib.Path(root or RESULTS); root.mkdir(parents=True, exist_ok=True); seen = set(); todo = []; skipped = []
    known = {f.stem: f for f in _all_files()}
    for c in cells:
        i = cell_id(c)
        if i in seen: continue
        seen.add(i); why = check(c)
        if why: skipped.append(why); continue
        fn = root/f"{i}.json"
        if fn.exists() or i in known:
            r = json.loads((fn if fn.exists() else known[i]).read_text())
            if tag not in r["tags"] or not fn.exists():
                if tag not in r["tags"]: r["tags"].append(tag)
                _write(fn, r)
        else: todo.append((c, fn))
    if verbose: print(f"[{tag}] {len(seen)} cells: {len(seen)-len(todo)-len(skipped)} cached, {len(todo)} to run, {len(skipped)} invalid ({'; '.join(sorted(set(skipped))[:3])})")
    t0 = time.time()
    for k, (c, fn) in enumerate(todo):
        try:
            r = run_cell(c); r["tags"] = [tag]; _write(fn, r); b = [x["r2_train"] for x in r["runs"] if x["is_best_lr"]]
            if verbose:
                diff = {a: c[a] for a in CORE if c[a] != DEFAULT[a]}
                print(f"  {k+1}/{len(todo)} {r['derived']['seconds']:.0f}s median R2={np.median(b):.3f} | {diff} | ETA {(time.time()-t0)/(k+1)*(len(todo)-k-1)/60:.0f} min", flush=True)
            if k % 10 == 9: jax.clear_caches()
        except KeyboardInterrupt: raise
        except Exception as e:
            with open(root/"errors.log", "a") as g: g.write(json.dumps(c, default=list)+"\n"+traceback.format_exc()+"\n")
            print(f"  {k+1}/{len(todo)} FAILED: {type(e).__name__}: {str(e)[:150]}", flush=True)
def _write(fn, r):
    tmp = fn.with_suffix(".tmp"); tmp.write_text(json.dumps(r, default=float)); os.replace(tmp, fn)
def grid(**axes):
    """grid(d=[1,2], arch=['serial','ancilla'], T=6) -> list of cells (full product)."""
    ks = list(axes); vs = [v if isinstance(v, list) else [v] for v in axes.values()]
    return [cell(**dict(zip(ks, t))) for t in itertools.product(*vs)]
def load(root=None, tag=None, best_lr=True):
    """one row per run. best_lr=True keeps, per cell, the learning rate with the lowest median training loss."""
    rows = []
    for fn in _all_files(root):
        r = json.loads(fn.read_text())
        if r["version"] != VERSION or (tag and tag not in r["tags"]): continue
        c = {**DEFAULT, **r["config"]}; c.pop("lrs"); c.pop("K")
        c["series"] = f"T={c['T']}" if c["T"] else f"K={r['derived']['K']}"
        for x in r["runs"]:
            if best_lr and not x["is_best_lr"]: continue
            rows.append({**c, **r["derived"], **x, "cell": r["id"]})
    return pd.DataFrame(rows)
