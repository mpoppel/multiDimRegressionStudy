"""Rank theory for sequential circuits (one encoded qubit carrying the readout, N = 2^n): Gram recursion for prefix dimensions,
cut-bound prediction, and an exact generic-rank computation by forward/backward passes. Used for the working note, Section 3."""
import numpy as np, itertools
from scipy.stats import unitary_group

def herm_basis_full(n):
    out = []
    for i in range(n):
        for j in range(i, n):
            E = np.zeros((n, n), complex); E[i, j] = 1; E[j, i] = 1; out.append(E)
            if i != j:
                E = np.zeros((n, n), complex); E[i, j] = 1j; E[j, i] = -1j; out.append(E)
    return out

def gram_recursion(seq, d, Fmax):
    """gamma_c (dimension of the reachable Gram set) and |F_c| along the prefix, stopping once |F| would exceed Fmax."""
    F = [tuple([0]*d)]; T = []; gam = [0]; Fs = [1]
    for j in seq:
        newF = sorted(set(F) | {tuple(m[i]+(i == j) for i in range(d)) for m in F})
        if len(newF) > Fmax: break
        idx = {m: a for a, m in enumerate(newF)}; n0, n1 = len(F), len(newF)
        up = [idx[m] for m in F]; dn = [idx[tuple(m[i]+(i == j) for i in range(d))] for m in F]
        def T_map(dG, H):
            G2 = np.zeros((n1, n1), complex); G2[np.ix_(up, up)] += H; G2[np.ix_(dn, dn)] += dG - H; return G2
        Z = np.zeros((n0, n0), complex)
        imgs = [T_map(dG, Z) for dG in T] + [T_map(Z, H) for H in herm_basis_full(n0)]
        M = np.array([np.concatenate([g.real.ravel(), g.imag.ravel()]) for g in imgs])
        u, s, vt = np.linalg.svd(M, full_matrices=False); r = int((s > 1e-9*s[0]).sum())
        T = [(vt[k, :n1*n1] + 1j*vt[k, n1*n1:]).reshape(n1, n1) for k in range(r)]
        F = newF; gam.append(r); Fs.append(n1)
    return gam, Fs

def prefix_dims(N, seq, d):
    """d_c = 2N|F_c| - |F_c|^2 + gamma_c - 1 for every cut c where the recursion is proved valid (|F_l| <= N/2 for l < c, |F_c| <= N)."""
    gam, Fs = gram_recursion(seq, d, N); out = {}
    for c in range(len(gam)):
        if Fs[c] <= N and all(Fs[l] <= N//2 for l in range(c)): out[c] = 2*N*Fs[c] - Fs[c]**2 + gam[c] - 1
    return out

def predict(N, seq, d):
    L = len(seq); dd = prefix_dims(N, seq, d)
    b, c = min((dd[c] + (L-c)*N*N//2, c) for c in dd if c <= L-2)
    return b - (N*N//2 - 1), c

def herm_basis(N):
    B = []
    for i in range(N):
        for j in range(i+1, N):
            E = np.zeros((N, N), complex); E[i, j] = E[j, i] = 1; B.append(E)
            E = np.zeros((N, N), complex); E[i, j] = -1j; E[j, i] = 1j; B.append(E)
    for k in range(1, N):
        D = np.zeros(N); D[:k] = 1; D[k] = -k; B.append(np.diag(D).astype(complex))
    return np.array(B)

def generic_rank(N, seq, d, E, rng=None):
    """exact rank of the output Jacobian on the (2E+2)^d grid at random (Haar) blocks; derivative of block l in direction A is -2 Im<g_l, A s_l>."""
    rng = rng or np.random.default_rng(0); L = len(seq); Ws = [unitary_group.rvs(N, random_state=rng) for _ in range(L+1)]
    z = np.concatenate([np.ones(N//2), -np.ones(N//2)])
    X = np.array(list(itertools.product(*[2*np.pi*np.arange(2*E+2)/(2*E+2)]*d))); M = len(X)
    s = np.zeros((M, N), complex); s[:, 0] = 1; S_in = []
    for l in range(L+1):
        S_in.append(s.copy()); t = s @ Ws[l].T
        if l < L: s = np.exp(-0.5j*np.outer(X[:, seq[l]], z))*t
    h = t*z; Bs = herm_basis(N); cols = []
    for l in range(L, -1, -1):
        g = h @ Ws[l].conj(); As = np.einsum("kab,mb->mka", Bs, S_in[l]); cols.append(-2*np.imag(np.einsum("ma,mka->mk", g.conj(), As)))
        if l > 0: h = np.exp(+0.5j*np.outer(X[:, seq[l-1]], z))*g
    sv = np.linalg.svd(np.hstack(cols[::-1]), compute_uv=False); return int((sv > sv[0]*1e-9).sum())

def order(name, d, K):
    if name == "alt": return [j for _ in range(K) for j in range(d)]
    if name == "block": return [j for j in range(d) for _ in range(K)]
    if name == "mirror": return [j for e in range(K) for j in (range(d) if e % 2 == 0 else reversed(range(d)))]
    if name.startswith("rep"): r = int(name[3:]); return [j for b in range(K//r) for j in range(d) for _ in range(r)]
    return [int(ch)-1 for ch in name]
