"""nb23, tier 2: do re-uploading circuits shaped like the data (high frequencies per feature, interactions only at frequency 1)
fit real regression data as well as a standard per-feature circuit that can reach the whole box, at the same parameter count?

Circuits (statevector, JAX). Inputs are nb22's: top-d features by mutual information, quantile-mapped to [-pi/2, pi/2].
Encodings are RZ(x_j), so a block that is diagonal in the Z basis (a CZ ring, a Z rotation) commutes with them: such a block flips no
qubit, and a start in which every middle block is close to that is a near-no-flip start (the setting of the flip-count bound).

  axis register  : one qubit per feature, E_ax encodings of that feature, general SU(2) blocks (3 angles) in between, readout <Z>;
                   a degree-E_ax Fourier series in x_j alone. Output sum_j <Z_j>. Classically simple on purpose.
  interaction    : n_I qubits, k features per qubit, every feature encoded exactly once (k encoding layers, aligned slots:
  register         layer t encodes feature t*n_I + i on qubit i). Hardware-efficient blocks (Rot on every qubit + CZ ring, D times)
                   before, between and after. Frequencies in {-1,0,1}^d: interactions of every order, at frequency 1 only.
                   Readout: Z on its first qubit (default), or trainable weights on every Z_i and Z_i Z_j (optional ablation).
  full per-feature: d qubits, feature j on qubit j, E encoding layers, hardware-efficient blocks (depth D) before, between, after;
                   readout Z on qubit 0. Frequencies: the whole box {-E..E}^d.
Every model's output is s * (readout) + b with a trainable scale s and offset b.

Arms (model = sum of the parts listed, plus a bias):
  add    : axis register only (E_ax = 4)
  S1     : axis register (E_ax = 4) + interaction register with k = 1 (n_I = d)
  S1L    : axis register (E_ax = 4) + light-cone interaction register (added 18 Dec 2026, nb23b)
  F2, F4 : full per-feature circuit with E = 2 or 4
The depth D of S1, S1L, F2, F4 is chosen so that the parameter count is as close as possible to the budget.

  light-cone     : d qubits, feature order[q] encoded once on qubit q; a hardware-efficient block of depth D_pre (Rot + CZ ring) before,
  register         and D_post = 2 rounds of Rot + CZ on the open chain after; readout sum_q <Z_q>. Lemma: with one encoding layer the
                   output term <Z_q> depends only on the features in the backward light cone of Z_q through the block after the encoding
                   (S^dag A S with A supported on C depends only on x_C, whatever the block before). One round (Rot, then CZ) leaves Z_q
                   on qubit q, each further round widens the cone by one qubit on each side: cone size 2 D_post - 1 = 3. So the register's
                   frequencies are {-1,0,1}^d restricted to at most three consecutive features: neighbouring pairs and triples only.
                   The feature order puts strongly interacting pairs next to each other (Friedman H^2 on the fit rows).
"""
import math, time, itertools, numpy as np
import jax, jax.numpy as jnp

# ----------------------------------------------------------------------------------------------------------- gates
def rz(a): return jnp.stack([jnp.exp(-0.5j*a), jnp.exp(0.5j*a)], -1)               # diagonal
def rot(t):                                                                          # RZ(t2) RY(t1) RZ(t0), t[...,3] -> [...,2,2]
    a, b, c = t[..., 0], t[..., 1], t[..., 2]
    cb, sb = jnp.cos(b/2), jnp.sin(b/2)
    e = lambda x: jnp.exp(0.5j*x)
    return jnp.stack([jnp.stack([e(-a-c)*cb, -e(a-c)*sb], -1), jnp.stack([e(c-a)*sb, e(a+c)*cb], -1)], -2)

def kron_all(mats):
    out = mats[0]
    for m in mats[1:]: out = jnp.kron(out, m)
    return out

def zbits(n): return np.array(list(itertools.product([1., -1.], repeat=n)))       # (2^n, n): Z eigenvalue of qubit i in basis state b

def cz_ring_diag(n):
    if n < 2: return np.ones(2**n)
    b = (1 - zbits(n))/2; ph = np.zeros(2**n)
    pairs = [(i, (i+1) % n) for i in range(n)] if n > 2 else [(0, 1)]
    for i, j in pairs: ph += b[:, i]*b[:, j]
    return (-1.0)**ph

# ----------------------------------------------------------------------------------------------------------- HEA register
class Register:
    """n qubits; enc[l] = list of (qubit, feature) encoded in layer l (RZ); blocks of depth D before, between and after."""
    def __init__(self, n, enc, D, d, readout="z0"):
        self.readout = readout
        self.n, self.enc, self.D, self.N = n, enc, D, 2**n
        self.L = len(enc); self.nb = self.L + 1
        self.Z = zbits(n); self.cz = cz_ring_diag(n)
        self.A = np.zeros((self.L, d, self.N))                                     # encoding phases: X @ A[l] (per basis state)
        for l, layer in enumerate(enc):
            for q, f in layer: self.A[l, f] += self.Z[:, q]                         # RZ(x) = exp(-i x Z /2): phase -x/2 * z
        self.pairs = [(i, j) for i in range(n) for j in range(i+1, n)]
        self.P_blocks = self.nb*D*n*3
        self.P_read = n + len(self.pairs) if readout == "linear" else 0
        self.P = self.P_blocks + self.P_read
    def init(self, rng, kind):
        th = rng.uniform(0, 2*np.pi, (self.nb, self.D, self.n, 3))
        if kind == "nearid" and self.nb > 2:
            th[1:-1] = rng.normal(0, 0.1, th[1:-1].shape)                          # middle blocks: small rotations (+ CZ, diagonal): near no-flip
        out = dict(th=jnp.asarray(th))
        if self.readout == "linear": out["w"] = jnp.asarray(rng.normal(0, 0.1, self.P_read))
        return out
    def block(self, th):                                                           # th (D, n, 3)
        U = jnp.eye(self.N, dtype=jnp.complex64)
        cz = jnp.asarray(self.cz, dtype=jnp.complex64)
        for r in range(self.D):
            K = kron_all([rot(th[r, q]) for q in range(self.n)]).astype(jnp.complex64)
            U = (cz[:, None]*K) @ U
        return U
    def expect(self, p, X):
        """<Z_i> and <Z_i Z_j> for every row of X: (M, n + #pairs)"""
        M = X.shape[0]; Xp = X
        st = jnp.broadcast_to(self.block(p["th"][0])[:, 0], (M, self.N))
        for l in range(self.L):
            ph = jnp.exp(-0.5j*(Xp @ jnp.asarray(self.A[l]))).astype(jnp.complex64)
            st = (st*ph) @ self.block(p["th"][l+1]).T
        pr = jnp.abs(st)**2; Z = jnp.asarray(self.Z, jnp.float32)
        if self.readout == "z0": return pr @ Z[:, :1]
        zi = pr @ Z
        zz = jnp.stack([pr @ (Z[:, i]*Z[:, j]) for i, j in self.pairs], 1) if self.pairs else jnp.zeros((M, 0))
        return jnp.concatenate([zi, zz], 1)
    def f(self, p, X):
        e = self.expect(p, X)
        return e[:, 0] if self.readout == "z0" else e @ p["w"]

class AxisRegister:
    """d independent single-qubit serial circuits, E encodings each, SU(2) blocks; output sum_j a_j <Z_j>."""
    def __init__(self, d, E, readout="z0"):
        self.d, self.E, self.readout = d, E, readout; self.P = d*(3*(E+1)) + (d if readout == "linear" else 0)
    def init(self, rng, kind):
        th = rng.uniform(0, 2*np.pi, (self.d, self.E+1, 3))
        if kind == "nearid" and self.E > 1: th[:, 1:-1] = rng.normal(0, 0.1, th[:, 1:-1].shape)
        out = dict(th=jnp.asarray(th))
        if self.readout == "linear": out["a"] = jnp.asarray(rng.normal(0, 0.1, self.d))
        return out
    def f(self, p, X):
        R = rot(p["th"]).astype(jnp.complex64)                                     # (d, E+1, 2, 2)
        st = jnp.broadcast_to(R[:, 0, :, 0][None], (X.shape[0], self.d, 2))
        for e in range(self.E):
            st = st*rz(X).astype(jnp.complex64)                                    # (M, d, 2)
            st = jnp.einsum("dij,mdj->mdi", R[:, e+1], st)
        z = jnp.abs(st[..., 0])**2 - jnp.abs(st[..., 1])**2
        return z @ p["a"] if self.readout == "linear" else z.sum(1)

class LightConeRegister:
    """d qubits, feature order[q] on qubit q, encoded once; block before: depth D_pre, Rot + CZ ring; block after: D_post rounds of
    Rot + CZ on the open chain; readout sum_q <Z_q>. Interaction order at most 2 D_post - 1 (consecutive features in `order`)."""
    def __init__(self, d, order, D_pre, D_post=2):
        self.n, self.N, self.D_pre, self.D_post = d, 2**d, D_pre, D_post
        self.Z = zbits(d); self.ring = cz_ring_diag(d)
        b = (1 - self.Z)/2; ph = sum(b[:, i]*b[:, i+1] for i in range(d-1)) if d > 1 else np.zeros(self.N); self.chain = (-1.0)**ph
        self.A = np.zeros((d, self.N))
        for q, f in enumerate(order): self.A[f] += self.Z[:, q]
        self.order = list(order); self.P = 3*d*(D_pre + D_post)
    def init(self, rng, kind):                                                     # one encoding layer: no middle block, so both starts coincide
        return dict(pre=jnp.asarray(rng.uniform(0, 2*np.pi, (self.D_pre, self.n, 3))), post=jnp.asarray(rng.uniform(0, 2*np.pi, (self.D_post, self.n, 3))))
    def _block(self, th, diag):
        U = jnp.eye(self.N, dtype=jnp.complex64); cz = jnp.asarray(diag, dtype=jnp.complex64)
        for r in range(th.shape[0]):
            K = kron_all([rot(th[r, q]) for q in range(self.n)]).astype(jnp.complex64); U = (cz[:, None]*K) @ U
        return U
    def f(self, p, X):
        st = jnp.broadcast_to(self._block(p["pre"], self.ring)[:, 0], (X.shape[0], self.N))
        st = (st*jnp.exp(-0.5j*(X @ jnp.asarray(self.A))).astype(jnp.complex64)) @ self._block(p["post"], self.chain).T
        return (jnp.abs(st)**2) @ jnp.asarray(self.Z.sum(1), jnp.float32)

def light_cone_order(H, d):
    """feature order (a path through all features) that maximises the summed H^2 of neighbouring features; H: {(j, k): H^2}."""
    best = (-1.0, list(range(d)))
    for perm in itertools.permutations(range(d)):
        if perm[0] > perm[-1]: continue                                            # a path and its reverse are the same
        s = sum(H.get((min(a, b), max(a, b)), 0.0) for a, b in zip(perm, perm[1:]))
        if s > best[0]: best = (s, list(perm))
    return best[1]

# ----------------------------------------------------------------------------------------------------------- arms
def interaction_layout(d, k):
    nI = math.ceil(d/k); enc = [[(i, t*nI+i) for i in range(nI) if t*nI+i < d] for t in range(k)]
    return nI, enc
def perfeat_layout(d, E): return d, [[(j, j) for j in range(d)] for _ in range(E)]

class Model:
    """output = s * (sum of the parts' readouts) + b, with a trainable scale s and offset b (as in the synthetic multi-dim notebooks)."""
    def __init__(self, parts): self.parts = parts; self.P = sum(pt.P for pt in parts.values()) + 2
    def init(self, rng, kind): return dict(s=jnp.ones(()), b=jnp.zeros(()), **{k: pt.init(rng, kind) for k, pt in self.parts.items()})
    def f(self, p, X): return p["s"]*sum(pt.f(p[k], X) for k, pt in self.parts.items()) + p["b"]

E_AX = 4
def build(arm, d, budget, readout="z0", order=None):
    """the arm's model with its depth chosen so the parameter count is closest to `budget` (add ignores the budget).
    readout "z0" (default): Z on the first qubit of each register, and the plain sum of <Z_j> over the axis register; no trainable
    observable weights. readout "linear": trainable weights on every Z_i and Z_iZ_j (and on every axis qubit) -- an optional ablation."""
    ax = lambda: AxisRegister(d, E_AX, readout)
    if arm == "add": return Model(dict(ax=ax())), 0
    if arm in ("S1", "S2"):
        nI, enc = interaction_layout(d, 1 if arm == "S1" else 2)
        mk = lambda D: Model(dict(ax=ax(), it=Register(nI, enc, D, d, readout)))
    elif arm == "S1L":
        order = list(range(d)) if order is None else order
        mk = lambda D: Model(dict(ax=ax(), lc=LightConeRegister(d, order, D)))
    elif arm in ("F2", "F4"):
        n, enc = perfeat_layout(d, int(arm[1]))
        mk = lambda D: Model(dict(fp=Register(n, enc, D, d, readout)))
    else: raise ValueError(arm)
    D = min(range(1, 40), key=lambda D: abs(mk(D).P - budget)); return mk(D), D

# ----------------------------------------------------------------------------------------------------------- training
def r2(y, p): return float(1 - np.mean((np.asarray(y)-np.asarray(p))**2)/np.var(np.asarray(y)))

def _compiled(model, template):
    """jitted loss, value-and-grad and 50-step Adam chunk, built once per model (reused across seeds, starts, learning rates)."""
    if getattr(model, "_jit", None) is not None: return model._jit
    from jax.flatten_util import ravel_pytree
    _, un = ravel_pytree(template)
    loss = lambda x, A, b: jnp.mean((model.f(un(x), A) - b)**2)
    vg = jax.value_and_grad(loss)
    @jax.jit
    def chunk(s, X, y, lr):
        def st(s, _):
            x, m, v, t = s; l, g = vg(x, X, y); t = t+1
            m = .9*m + .1*g; v = .999*v + .001*g*g
            return (x - lr*(m/(1-.9**t))/(jnp.sqrt(v/(1-.999**t))+1e-8), m, v, t), l
        return jax.lax.scan(st, s, None, length=50)
    model._jit = (un, jax.jit(loss), jax.jit(jax.grad(loss)), chunk); return model._jit

def train(model, p0, X, y, Xv, yv, lr, steps, patience=None):
    """full-batch Adam on the MSE; keeps the parameters with the best validation loss (checked every 50 steps).
    patience: stop once the validation loss has not improved for that many steps (None: run all steps).
    Returns best_step (where the kept parameters come from) and steps_run, so convergence can be checked."""
    from jax.flatten_util import ravel_pytree
    x0, _ = ravel_pytree(p0); X, y, Xv, yv = map(jnp.asarray, (X, y, Xv, yv))
    un, vl, gr, chunk = _compiled(model, p0)
    z = jnp.zeros_like(x0); s = (x0, z, z, 0.); best = (float(vl(x0, Xv, yv)), x0, 0); curve = []
    g0 = float(jnp.linalg.norm(gr(x0, X, y))); t = 0
    while t < steps:
        s, ls = chunk(s, X, y, lr); t += 50; v = float(vl(s[0], Xv, yv)); curve.append((t, float(ls[-1]), v))
        if not np.isfinite(v): break
        if v < best[0]: best = (v, s[0], t)
        if patience is not None and t - best[2] >= patience: break
    return un(best[1]), dict(grad0=g0, grad0_per_param=g0/np.sqrt(x0.size), best_step=best[2], steps_run=t, curve=curve[::10])

def jac_rank(model, p, X, rtol=1e-4):
    """rank of d f(X) / d theta on the rows of X (relative tolerance on the singular values; single precision)."""
    from jax.flatten_util import ravel_pytree
    x, un = ravel_pytree(p); J = jax.jacfwd(lambda x: model.f(un(x), jnp.asarray(X)))(x)
    s = np.linalg.svd(np.asarray(J, np.float64), compute_uv=False)
    return int(np.sum(s > rtol*s[0])), int(min(J.shape))
