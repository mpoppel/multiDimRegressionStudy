"""Exact certificates for generic ranks of sequential circuits (one encoded qubit carrying the readout Z_0, N = 2^n, universal blocks).

Idea: at a point with Gaussian-rational blocks (Cayley transform of integer Hermitian matrices, hence exactly unitary) every entry of the
complex coefficient Jacobian C[w, k] = d c_w / d a_k is a Gaussian rational. Its complex rank equals the real rank of the real Jacobian
(rows for w and -w are conjugate). Reducing modulo a prime p = 1 (mod 4) through Z[i] -> F_p, i -> iota, can only lower the rank, so
rank_p(C) is a certified LOWER bound on the rank at that point, hence on the generic rank. Arithmetic in Z[i]/(p) is done as two F_p
copies (i -> iota and i -> -iota); complex conjugation swaps the copies.
"""
import numpy as np, itertools

def _prime_1mod4(start):
    def isp(n):
        if n < 2: return False
        i = 2
        while i*i <= n:
            if n % i == 0: return False
            i += 1
        return True
    n = start
    while not (isp(n) and n % 4 == 1): n += 1
    return n
P = _prime_1mod4(2**26)                           # prime = 1 (mod 4), small enough that sums of 16 products stay below 2^63
def sqrt_m1(p):
    for g in range(2, 200):
        r = pow(g, (p-1)//4, p)
        if r*r % p == p-1: return r
IOTA = sqrt_m1(P)

def gauss(a, b):
    """element a + b i of Z[i] as its two images (a + b iota, a - b iota) mod P."""
    return np.stack([(np.asarray(a, np.int64) + np.asarray(b, np.int64)*IOTA) % P, (np.asarray(a, np.int64) - np.asarray(b, np.int64)*IOTA) % P])

def mm(A, B):
    """matrix product of two-copy arrays (2, ..., n, m) @ (2, ..., m, k) mod P (int64 safe: entries < P ~ 1e9, sums of <= 16 products)."""
    out = np.zeros(A.shape[:-1] + (B.shape[-1],), np.int64)
    for k in range(A.shape[-1]):
        out = (out + (A[..., :, k:k+1] * B[..., k:k+1, :]) % P) % P
    return out

def inv_mod(M):
    """inverse of an n x n matrix mod P (one copy), Gauss-Jordan."""
    n = M.shape[0]; A = np.concatenate([M % P, np.eye(n, dtype=np.int64)], axis=1)
    for c in range(n):
        piv = next(r for r in range(c, n) if A[r, c] % P)
        A[[c, piv]] = A[[piv, c]]; A[c] = A[c] * pow(int(A[c, c]), P-2, P) % P
        for r in range(n):
            if r != c and A[r, c]: A[r] = (A[r] - A[r, c] * A[c]) % P
    return A[:, n:]

def cayley(N, rng):
    """exactly unitary block W = (I - iA)(I + iA)^{-1}, A integer Hermitian; returned as two copies (2, N, N)."""
    Re = rng.integers(-3, 4, (N, N)); Im = rng.integers(-3, 4, (N, N))
    Re = np.triu(Re) + np.triu(Re, 1).T; Im = np.triu(Im, 1) - np.triu(Im, 1).T            # Hermitian: Re symmetric, Im antisymmetric
    A = gauss(Re, Im); I = np.stack([np.eye(N, dtype=np.int64)]*2)
    iA = np.stack([A[0]*IOTA % P, A[1]*(P-IOTA) % P])                                       # i -> iota in copy 0, -iota in copy 1
    W = np.stack([mm((I[c]-iA[c]) % P, inv_mod((I[c]+iA[c]) % P)) for c in range(2)])
    return W

def herm_basis_two_copy(N):
    """Hermitian basis with entries in {0, +-1, +-i}, as two copies, times i (the tangent direction W -> W e^{i a B}); shape (2, nB, N, N)."""
    B = []
    for i in range(N):
        for j in range(i+1, N):
            re = np.zeros((N, N), np.int64); re[i, j] = re[j, i] = 1; B.append((re, np.zeros((N, N), np.int64)))
            im = np.zeros((N, N), np.int64); im[i, j] = -1; im[j, i] = 1; B.append((np.zeros((N, N), np.int64), im))
    for k in range(1, N):
        D = np.zeros(N, np.int64); D[:k] = 1; D[k] = -k; B.append((np.diag(D), np.zeros((N, N), np.int64)))
    G = np.stack([gauss(r, i) for r, i in B], axis=1)                                         # (2, nB, N, N)
    return np.stack([G[0]*IOTA % P, G[1]*(P-IOTA) % P])                                        # multiply by i

def propagate(frame, Ws, seq, start, d):
    """frame: dict m -> two-copy array (2, ..., N) of the state entering block `start`; apply W_start, then S, W, ... to the end."""
    N = Ws[0].shape[-1]; half = N//2
    for l in range(start, len(Ws)):
        frame = {m: np.einsum("cab,c...b->c...a", Ws[l], v) % P for m, v in frame.items()}
        if l < len(seq):
            j = seq[l]; new = {}
            for m, v in frame.items():
                plus = v.copy(); plus[..., half:] = 0; minus = v.copy(); minus[..., :half] = 0
                mp = m; mn = tuple(m[i]+(i == j) for i in range(d))
                new[mp] = (new.get(mp, 0) + plus) % P; new[mn] = (new.get(mn, 0) + minus) % P
            frame = new
    return frame

def coefficient_jacobian(N, seq, d, rng):
    """certified-arithmetic complex Jacobian C (rows: frequency differences w; columns: real parameters) mod P, copy i -> iota."""
    L = len(seq); Ws = [cayley(N, rng) for _ in range(L+1)]; z = np.concatenate([np.ones(N//2, np.int64), (P-1)*np.ones(N//2, np.int64)])
    e0 = np.zeros((2, N), np.int64); e0[:, 0] = 1
    # forward frames entering each block (apply W_l then S_{l+1})
    fr = {tuple([0]*d): e0}; entering = []
    for l in range(L+1):
        entering.append(fr)
        fr = {m: np.einsum("cab,cb->ca", Ws[l], v) % P for m, v in fr.items()}
        if l < L:
            j = seq[l]; new = {}
            for m, v in fr.items():
                plus = v.copy(); plus[:, N//2:] = 0; minus = v.copy(); minus[:, :N//2] = 0
                mn = tuple(m[i]+(i == j) for i in range(d))
                new[m] = (new.get(m, 0) + plus) % P; new[mn] = (new.get(mn, 0) + minus) % P
            fr = new
    final = fr; keys = sorted(final); U = np.stack([final[m] for m in keys], axis=1)              # (2, F, N)
    diffs = sorted({tuple(a-b for a, b in zip(m, mp)) for m in keys for mp in keys}); widx = {w: i for i, w in enumerate(diffs)}
    pair_w = np.array([[widx[tuple(a-b for a, b in zip(m, mp))] for m in keys] for mp in keys])  # [m', m] -> w index
    Bi = herm_basis_two_copy(N); cols = []
    for l in range(L+1):
        # delta frame entering block l: W_l (i B) s_l, then propagate through S_{l+1}, W_{l+1}, ...
        dfr = {m: np.einsum("cab,ckb->cka", Ws[l], np.einsum("ckbd,cd->ckb", Bi, v) % P) % P for m, v in entering[l].items()}
        for ll in range(l, L):
            j = seq[ll]; new = {}
            for m, v in dfr.items():
                plus = v.copy(); plus[..., N//2:] = 0; minus = v.copy(); minus[..., :N//2] = 0
                mn = tuple(m[i]+(i == j) for i in range(d))
                new[m] = (new.get(m, 0) + plus) % P; new[mn] = (new.get(mn, 0) + minus) % P
            dfr = {m: np.einsum("cab,ckb->cka", Ws[ll+1], v) % P for m, v in new.items()}
        dU = np.stack([dfr.get(m, np.zeros((2, Bi.shape[1], N), np.int64)) for m in keys], axis=2)   # (2, nB, F, N)
        # dQ[k, m', m] = conj(dU[m'])^T Z U[m] + conj(U[m'])^T Z dU[m]; in copy 0, conj(x) is copy 1 of x
        A1 = np.einsum("kfa,ga->kfg", dU[1], (U[0]*z) % P) % P
        A2 = np.einsum("fa,kga->kfg", U[1], (dU[0]*z) % P) % P
        dQ = (A1 + A2) % P                                                                          # (nB, F', F) with [m', m]
        Ck = np.zeros((dQ.shape[0], len(diffs)), np.int64); flat = pair_w.reshape(-1); dq = dQ.reshape(dQ.shape[0], -1)
        for start in range(0, flat.size, 4096):                                                  # chunked so the int64 sums cannot overflow
            np.add.at(Ck.T, flat[start:start+4096], dq[:, start:start+4096].T); Ck %= P
        cols.append(Ck.T)
    return np.concatenate(cols, axis=1), Ws

def rank_mod_p(M):
    M = (M % P).astype(np.int64).copy(); rows, cols = M.shape; r = 0
    for c in range(cols):
        if r == rows: break
        nz = np.nonzero(M[r:, c])[0]
        if len(nz) == 0: continue
        piv = r + nz[0]
        if piv != r: M[[r, piv]] = M[[piv, r]]
        M[r] = M[r] * pow(int(M[r, c]), P-2, P) % P
        below = np.nonzero(M[r+1:, c])[0] + r + 1
        if len(below): M[below] = (M[below] - (M[below, c:c+1] * M[r][None, :]) % P) % P
        r += 1
    return r

def certify(N, seq, d, seed=0):
    rng = np.random.default_rng(seed); C, Ws = coefficient_jacobian(N, seq, d, rng)
    return rank_mod_p(C), C.shape

# ---------------------------------------------------------------- output-end cancellation, certified
def _realify_cols(Ms):
    """two-copy Hermitian-or-not matrices (2, k, N, N) -> real coordinates mod P: Re and Im of every entry, as rows; returns (2N^2, k)."""
    inv2 = pow(2, P-2, P); inv2i = pow(2*IOTA % P, P-2, P)
    re = (Ms[0] + Ms[1]) % P * inv2 % P; im = (Ms[0] - Ms[1]) % P * inv2i % P
    k = Ms.shape[1]; return np.concatenate([re.reshape(k, -1), im.reshape(k, -1)], axis=1).T % P

def _herm_full_basis(N):
    """basis of Herm(N) (real dim N^2) as two-copy matrices (2, N^2, N, N): E_ii, E_ij + E_ji, i(E_ij - E_ji)... with Im part sign as in herm basis."""
    B = []
    for i in range(N):
        e = np.zeros((N, N), np.int64); e[i, i] = 1; B.append((e, np.zeros((N, N), np.int64)))
    for i in range(N):
        for j in range(i+1, N):
            re = np.zeros((N, N), np.int64); re[i, j] = re[j, i] = 1; B.append((re, np.zeros((N, N), np.int64)))
            im = np.zeros((N, N), np.int64); im[i, j] = -1; im[j, i] = 1; B.append((np.zeros((N, N), np.int64), im))
    return np.stack([gauss(r, i) for r, i in B], axis=1)

def nullspace_mod_p(M):
    """basis of the right nullspace of M mod P (columns)."""
    M = (M % P).astype(np.int64).copy(); rows, cols = M.shape; piv_cols = []; r = 0
    for c in range(cols):
        if r == rows: break
        nz = np.nonzero(M[r:, c])[0]
        if len(nz) == 0: continue
        piv = r + nz[0]; M[[r, piv]] = M[[piv, r]]; M[r] = M[r] * pow(int(M[r, c]), P-2, P) % P
        others = np.nonzero(M[:, c])[0]; others = others[others != r]
        if len(others): M[others] = (M[others] - (M[others, c:c+1] * M[r][None, :]) % P) % P
        piv_cols.append(c); r += 1
    free = [c for c in range(cols) if c not in piv_cols]; basis = []
    for f in free:
        v = np.zeros(cols, np.int64); v[f] = 1
        for i, pc in enumerate(piv_cols): v[pc] = (-M[i, f]) % P
        basis.append(v)
    return np.array(basis).T if basis else np.zeros((cols, 0), np.int64)

def certify_end(N, seed=0):
    """certifies epsilon = dim( C_{L-1} ∩ W_{L-1}^dag (C_L ∩ K_L) W_{L-1} ) = 0 (in su(N)) at one Gaussian-rational point.
    Works in Herm(N) = u(N); the identity lies in every set, so the test is dim(C + K') = dim C + dim K' - 1."""
    rng = np.random.default_rng(seed); WL = cayley(N, rng); W = cayley(N, rng); Hb = _herm_full_basis(N)
    z = np.concatenate([np.ones(N//2, np.int64), (P-1)*np.ones(N//2, np.int64)]); Z = np.stack([np.diag(z)]*2)
    X = np.stack([mm(WL[1].T[None], mm(Z[c][None], WL[c][None]))[0] if c == 0 else mm(WL[0].T[None], mm(Z[c][None], WL[c][None]))[0] for c in range(2)])
    # X = W_L^dag Z W_L: copy 0 uses conj(W_L) = copy 1 of W_L, transposed
    def comm(E, Y): return (np.einsum("ckab,cbd->ckad", E, Y) - np.einsum("cab,ckbd->ckad", Y, E)) % P
    eqC = _realify_cols(comm(Hb, Z)); CK = nullspace_mod_p(np.concatenate([eqC, _realify_cols(comm(Hb, X))], axis=0))
    Cb = nullspace_mod_p(eqC)                                                        # commutant of Z in Herm(N)
    # K' = W^dag A W for A in C∩K (coordinates in Hb): build matrices, conjugate, back to coordinates by solving in the basis
    A = np.einsum("kj,cjab->ckab", CK.T, Hb) % P
    Wd = np.stack([W[1].transpose(), W[0].transpose()])                              # W^dagger (two-copy)
    Ap = np.stack([mm(mm(Wd[c][None], A[c]), W[c][None]) for c in range(2)])
    basis_mat = _realify_cols(Hb); targets = _realify_cols(Ap)                       # real coordinates of matrices
    # coordinates of K' in Hb: solve basis_mat @ y = targets (basis_mat is invertible on Herm)
    aug = np.concatenate([basis_mat, targets], axis=1); n = basis_mat.shape[1]
    Mx = aug.copy(); r = 0
    for c in range(n):
        nz = np.nonzero(Mx[r:, c])[0]; piv = r + nz[0]; Mx[[r, piv]] = Mx[[piv, r]]; Mx[r] = Mx[r] * pow(int(Mx[r, c]), P-2, P) % P
        others = np.nonzero(Mx[:, c])[0]; others = others[others != r]
        if len(others): Mx[others] = (Mx[others] - (Mx[others, c:c+1] * Mx[r][None, :]) % P) % P
        r += 1
    Kp = Mx[:n, n:]
    dimC, dimK = Cb.shape[1], Kp.shape[1]; dimSum = rank_mod_p(np.concatenate([Cb, Kp], axis=1).T)
    eps_upper = dimC + dimK - dimSum - 1                                               # >= epsilon over Q(i), in su(N)
    return dict(dimC_u=dimC, dimCK_u=dimK, dim_sum=dimSum, epsilon_certified_upper=eps_upper)

# ---------------------------------------------------------------- upper bounds (containment half of the Gram proposition)
def predict_upper(N, seq, d, Fmax=12):
    """cut bound using only the containment half of the prefix-dimension proposition, valid at every cut c <= L-2:
    d_c <= k(2N-k) + gamma_c - 1 with k = min(|F_c|, N), also d_c <= 2N-2 + c(N^2-1). Returns (bound, cut)."""
    import rankth as R
    gam, Fs = R.gram_recursion(seq, d, Fmax); L = len(seq); best = None
    for c in range(len(gam)):
        if c > L-2: break
        k = min(Fs[c], N); dc = min(k*(2*N-k) + gam[c] - 1, 2*N-2 + c*(N*N-1))
        b = dc + (L-c)*N*N//2 - (N*N//2 - 1)
        if best is None or b < best[0]: best = (b, c)
    return best

# ---------------------------------------------------------------- edge map (increment lemma), certified
def final_components(N, seq, d, Ws):
    """two-copy frequency components v_m of the final state W_L S ... W_0 |0> mod P."""
    e0 = np.zeros((2, N), np.int64); e0[:, 0] = 1; fr = {tuple([0]*d): e0}
    for l in range(len(seq)+1):
        fr = {m: np.einsum("cab,cb->ca", Ws[l], v) % P for m, v in fr.items()}
        if l < len(seq):
            j = seq[l]; new = {}
            for m, v in fr.items():
                p = v.copy(); p[:, N//2:] = 0; q = v.copy(); q[:, :N//2] = 0; mn = tuple(m[i]+(i == j) for i in range(d))
                new[m] = (new.get(m, 0) + p) % P; new[mn] = (new.get(mn, 0) + q) % P
            fr = new
    return fr

def edge_matrix(N, seq, d, Ws, j):
    """copy-0 matrix of K -> coefficients at the new frequencies w = m' - m - e_j (m in the top layer, m' in the bottom layer of coordinate j),
    rows w, columns the (N/2)^2 complex entries of K; returns (matrix mod P, number of new frequencies)."""
    v = final_components(N, seq, d, Ws); a = max(m[j] for m in v); h = N//2; rows = {}
    for m, vm in v.items():
        if m[j] != a: continue
        for mp, vmp in v.items():
            if mp[j] != 0: continue
            w = tuple(mp[i]-m[i]-(i == j) for i in range(d))
            rows[w] = (rows.get(w, 0) + np.outer(vm[1, h:], vmp[0, :h]).ravel() % P) % P   # conj(a) in copy 0 = copy 1 of a
    return np.array(list(rows.values())), len(rows)

def certify_edge(N, seq, d, j, seed=0):
    """certified lower bound on the generic complex rank of the edge map for appending encoding j to seq (real rank = 2 x)."""
    rng = np.random.default_rng(seed); Ws = [cayley(N, rng) for _ in range(len(seq)+1)]
    M, nw = edge_matrix(N, seq, d, Ws, j); return rank_mod_p(M), nw
