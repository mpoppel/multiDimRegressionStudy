"""nb24: one numerical check per formal statement of Section 3 (paper draft v3.2).

Circuits: n qubits, layers = list of dicts {qubit: feature} (encodings exp(-i x_j Z_q / 2)), blocks W_0..W_L (L = len(layers)),
initial state |0...0>, observable O (default Z on qubit 0). Coefficients by an exact DFT on a grid with 2E_j+1 points per feature.
Everything in numpy/scipy; sizes are small on purpose.
"""
import itertools, numpy as np
from scipy.linalg import expm
from scipy.stats import unitary_group, ks_2samp

# ------------------------------------------------------------------------------------------------ circuits
def zdiag(n): return np.array([[1 - 2*((s >> (n-1-q)) & 1) for q in range(n)] for s in range(2**n)], float)   # (N, n)
def enc_counts(layers, d): return [sum(1 for L in layers for j in L.values() if j == jj) for jj in range(d)]
def obs_z(n, q=0): return np.diag(zdiag(n)[:, q])

def outputs(Ws, layers, n, X, O):
    """g(x) for every row of X; Ws has len(layers)+1 blocks."""
    Z = zdiag(n); psi = np.tile(Ws[0][:, 0], (len(X), 1))
    for l, L in enumerate(layers):
        ph = np.zeros((len(X), 2**n))
        for q, j in L.items(): ph += np.outer(X[:, j], Z[:, q])
        psi = (np.exp(-0.5j*ph)*psi) @ Ws[l+1].T
    return np.real(np.einsum("mi,ij,mj->m", psi.conj(), O, psi))

def coeffs(Ws, layers, n, d, O):
    """dict w -> complex c_w (exact: grid of 2E_j+1 points per feature)."""
    Ej = enc_counts(layers, d)
    grids = [2*np.pi*np.arange(2*e+1)/(2*e+1) for e in Ej]
    X = np.array(list(itertools.product(*grids)))
    F = outputs(Ws, layers, n, X, O).reshape([2*e+1 for e in Ej]); C = np.fft.fftn(F)/F.size
    return {tuple(((k+e) % (2*e+1)) - e for k, e in zip(kk, Ej)): C[kk] for kk in itertools.product(*[range(2*e+1) for e in Ej])}

def cvec(Ws, layers, n, d, O):
    c = coeffs(Ws, layers, n, d, O); ks = sorted(c); v = np.array([c[k] for k in ks]); return np.r_[v.real, v.imag]

def su_basis(N):
    B = []
    for i in range(N):
        for j in range(i+1, N):
            A = np.zeros((N, N), complex); A[i, j] = A[j, i] = 1/np.sqrt(2); B.append(A)
            A = np.zeros((N, N), complex); A[i, j] = -1j/np.sqrt(2); A[j, i] = 1j/np.sqrt(2); B.append(A)
    for k in range(1, N):
        A = np.zeros((N, N), complex); A[np.arange(k), np.arange(k)] = 1; A[k, k] = -k; B.append(A/np.sqrt(k*(k+1)))
    return B

def jacobian(Ws, layers, n, d, O, h=1e-5):
    """d c / d theta, theta = Lie-algebra coordinates of right multiplication W_l -> W_l exp(i h A), central differences."""
    B = su_basis(2**n); cols = []
    for l in range(len(Ws)):
        for A in B:
            up = list(Ws); dn = list(Ws); E1 = expm(1j*h*A); E2 = expm(-1j*h*A)
            up[l] = Ws[l] @ E1; dn[l] = Ws[l] @ E2
            cols.append((cvec(up, layers, n, d, O) - cvec(dn, layers, n, d, O))/(2*h))
    return np.array(cols).T

def rank(J, rtol=1e-7):
    s = np.linalg.svd(J, compute_uv=False); return int(np.sum(s > rtol*s[0]))

def haar_blocks(L, N, rng): return [unitary_group.rvs(N, random_state=rng.integers(1 << 31)) for _ in range(L+1)]

# ------------------------------------------------------------------------------------------------ layouts
def shared(order, d, E, n=1):
    seq = [j for _ in range(E) for j in range(d)] if order == "alt" else [j for j in range(d) for _ in range(E)]
    return [{0: j} for j in seq], n
def perfeat(d, E): return [{j: j for j in range(d)} for _ in range(E)], d
def single(L): return [{0: 0} for _ in range(L)], 1

# ------------------------------------------------------------------------------------------------ Prop. 1: below full rank, no exact representation
def check_prop1(seeds=20, rng_seed=0):
    """two circuits on d=2, E=1 (K=9): shared qubit, alternating (rank < K), and one qubit per feature (full rank).
    Fit random dense targets (Gaussian coefficients, scaled into the reachable range) by least squares in the block coordinates,
    20 random restarts each; report the best relative residual."""
    from scipy.optimize import least_squares
    rng = np.random.default_rng(rng_seed); out = []
    for name, (layers, n) in (("shared, alternating", shared("alt", 2, 1)), ("one qubit per feature", perfeat(2, 1))):
        N = 2**n; O = obs_z(n); B = su_basis(N); P = len(B)*(len(layers)+1)
        W0 = haar_blocks(len(layers), N, rng); r = rank(jacobian(W0, layers, n, 2, O)); K = 9
        for t in range(3):
            # target: the output of a random circuit of the full-rank family, perturbed by a small random dense vector
            Lf, nf = perfeat(2, 1); Wt = haar_blocks(len(Lf), 4, rng); tgt = cvec(Wt, Lf, nf, 2, obs_z(nf))
            def res(th):
                Ws = [W0[l] @ expm(1j*sum(th[l*len(B)+k]*B[k] for k in range(len(B)))) for l in range(len(W0))]
                return cvec(Ws, layers, n, 2, O) - tgt
            best = min(np.linalg.norm(least_squares(res, rng.normal(0, 1, P), max_nfev=400).fun) for _ in range(seeds))
            out.append(dict(circuit=name, rank=r, K=K, target=t, rel_residual=best/np.linalg.norm(tgt)))
    return out

# ------------------------------------------------------------------------------------------------ Prop. 2: directions per block
def bound_prop2(layers, n, d):
    N = 2**n; Z = zdiag(n); tot = 0
    for L in layers:
        labels = [tuple(Z[s, q] for q in sorted(L)) for s in range(N)]
        _, cnt = np.unique(np.array(labels), axis=0, return_counts=True); tot += N**2 - np.sum(cnt**2)
    enc_q = sorted({q for L in layers for q in L}); shared_readout = enc_q == [0]
    gamma = (N//2 - 1) if shared_readout else 0
    return tot + 2*N - 1 - N**2//2 + gamma

def check_prop2(cases, draws=3, rng_seed=1):
    """generic rank = the largest rank over a few Haar draws (a single draw can sit near a lower-rank point and lose
    singular values below the numerical tolerance)."""
    rng = np.random.default_rng(rng_seed); out = []
    for name, layers, n, d in cases:
        rk = []
        for _ in range(draws):
            W = haar_blocks(len(layers), 2**n, rng); J = jacobian(W, layers, n, d, obs_z(n)); rk.append(rank(J))
        K = int(np.prod([2*e+1 for e in enc_counts(layers, d)]))
        out.append(dict(layout=name, L=len(layers), n=n, K=K, params=J.shape[1], rank=max(rk), ranks=str(rk), bound=bound_prop2(layers, n, d)))
    return out

# ------------------------------------------------------------------------------------------------ Lemma 3: corner identity
def check_lemma3(cases, reps=5, rng_seed=2):
    rng = np.random.default_rng(rng_seed); out = []
    for name, layers, n, d in cases:
        E = enc_counts(layers, d)[0]; O = obs_z(n)
        for _ in range(reps):
            W = haar_blocks(len(layers), 2**n, rng); c = coeffs(W, layers, n, d, O); err = 0
            for s in itertools.product((1, -1), repeat=d):
                M = 2*d*E + 1; t = 2*np.pi*np.arange(M)/M
                h = outputs(W, layers, n, np.outer(t, s), O); top = np.fft.fft(h)[d*E]/M
                err = max(err, abs(top - c[tuple(E*np.array(s))]))
            out.append(dict(layout=name, max_abs_diff=err))
    return out

# ------------------------------------------------------------------------------------------------ Prop. 4: corners at Haar starts
def corner_sizes(layers, n, d, samples, rng):
    E = enc_counts(layers, d)[0]; O = obs_z(n); S = list(itertools.product((1, -1), repeat=d)); out = {s: [] for s in S}
    for _ in range(samples):
        c = coeffs(haar_blocks(len(layers), 2**n, rng), layers, n, d, O)
        for s in S: out[s].append(abs(c[tuple(E*np.array(s))]))
    return {s: np.array(v) for s, v in out.items()}

def corner_grads(layers, n, d, samples, rng):
    """gradient norm of every corner (Lie-algebra coordinates of all blocks), per sign pattern."""
    E = enc_counts(layers, d)[0]; O = obs_z(n); S = list(itertools.product((1, -1), repeat=d)); out = {s: [] for s in S}
    keys = sorted(coeffs(haar_blocks(len(layers), 2**n, rng), layers, n, d, O)); nk = len(keys)
    for _ in range(samples):
        J = jacobian(haar_blocks(len(layers), 2**n, rng), layers, n, d, O)
        for s in S:
            i = keys.index(tuple(E*np.array(s))); out[s].append(np.sqrt(np.sum(J[i]**2) + np.sum(J[nk+i]**2)))
    return {s: np.array(v) for s, v in out.items()}

def check_prop4(samples=2000, grad_samples=300, rng_seed=3):
    """sign patterns: pairwise KS tests; shared qubit: corner vs the top coefficient of the 1D circuit with dE encodings."""
    rng = np.random.default_rng(rng_seed); out = []
    for name, (layers, n), d in (("shared, alternating, d=2, E=2", shared("alt", 2, 2), 2),
                                 ("shared + 1 qubit, blocked, d=2, E=2", shared("block", 2, 2, n=2), 2),
                                 ("one qubit per feature, d=2, E=2", perfeat(2, 2), 2),
                                 ("one qubit per feature, d=3, E=1", perfeat(3, 1), 3)):
        cs = corner_sizes(layers, n, d, samples, rng); S = list(cs); ref = cs[S[0]]
        for s in S[1:]:
            out.append(dict(layout=name, compare=f"{S[0]} vs {s}", ks_p=ks_2samp(ref, cs[s]).pvalue, median_a=np.median(ref), median_b=np.median(cs[s])))
        gs = corner_grads(layers, n, d, grad_samples, rng); gref = gs[S[0]]
        for s in S[1:]:
            out.append(dict(layout=name, compare=f"gradient norm {S[0]} vs {s}", ks_p=ks_2samp(gref, gs[s]).pvalue, median_a=np.median(gref), median_b=np.median(gs[s])))
        if name.startswith("shared"):
            L1 = [{0: 0} for _ in range(len(layers))]; top = corner_sizes(L1, n, 1, samples, rng)[(1,)]
            out.append(dict(layout=name, compare="corner vs 1D top coefficient, dE encodings", ks_p=ks_2samp(ref, top).pvalue,
                            median_a=np.median(ref), median_b=np.median(top)))
            gtop = corner_grads(L1, n, 1, grad_samples, rng)[(1,)]
            out.append(dict(layout=name, compare="gradient norm: corner vs 1D top coefficient", ks_p=ks_2samp(gref, gtop).pvalue,
                            median_a=np.median(gref), median_b=np.median(gtop)))
    return out

# ------------------------------------------------------------------------------------------------ Theorem 5: flip-count bound
def flip_bound(layers, n, d, deltas, normO):
    """right-hand side of Theorem 5 for every frequency: sum over pairs of paths of the product of delta over flips (DP over layers)."""
    Q = sorted({q for L in layers for q in L}); confs = list(itertools.product((1, -1), repeat=len(Q)))
    def freq(L, a, b):
        w = [0]*d
        for i, q in enumerate(Q):
            if q in L: w[L[q]] += (b[i] - a[i])//2
        return tuple(w)
    dp = {}
    for a in confs:
        for b in confs: k = (a, b, freq(layers[0], a, b)); dp[k] = dp.get(k, 0) + 1.0
    for l, L in enumerate(layers[1:], start=1):
        new = {}; dl = deltas[l-1]
        for (a0, b0, w0), v in dp.items():
            for a in confs:
                fa = dl if a != a0 else 1.0
                for b in confs:
                    fb = dl if b != b0 else 1.0; w = tuple(x+y for x, y in zip(w0, freq(L, a, b))); k = (a, b, w)
                    new[k] = new.get(k, 0) + v*fa*fb
        dp = new
    out = {}
    for (a, b, w), v in dp.items(): out[w] = out.get(w, 0) + v
    return {w: normO*v for w, v in out.items()}

def near_id_blocks(L, N, eps, rng):
    def herm():
        A = rng.normal(size=(N, N)) + 1j*rng.normal(size=(N, N)); H = (A + A.conj().T)/2; return H/np.linalg.norm(H, 2)
    return [unitary_group.rvs(N, random_state=rng.integers(1 << 31))] + [expm(1j*eps*herm()) for _ in range(L-1)] + \
           [unitary_group.rvs(N, random_state=rng.integers(1 << 31))], herm

def delta_of(W, layers, n):
    """||R|| = ||W - sum_c P_c W P_c|| for the encoded qubits."""
    Q = sorted({q for L in layers for q in L}); Z = zdiag(n)
    lab = [tuple(Z[s, q] for q in Q) for s in range(2**n)]
    same = np.array([[lab[i] == lab[j] for j in range(2**n)] for i in range(2**n)])
    return np.linalg.norm(np.where(same, 0, W), 2)

def check_thm5(cases, eps_list=(0.02, 0.08, 0.3, 1.0), seeds=3, rng_seed=4):
    """does |c_w| <= RHS hold for every w (random observable of norm 1, near-identity middle blocks, Haar ends)? report the largest ratio."""
    rng = np.random.default_rng(rng_seed); out = []
    for name, layers, n, d in cases:
        N = 2**n
        for eps in eps_list:
            for s in range(seeds):
                W, herm = near_id_blocks(len(layers), N, eps, rng); O = herm()
                deltas = [delta_of(W[l], layers, n) for l in range(1, len(layers))]
                c = coeffs(W, layers, n, d, O); B = flip_bound(layers, n, d, deltas, np.linalg.norm(O, 2))
                FLOOR = 1e-14   # absolute rounding level of the DFT coefficients in double precision
                above = [w for w in c if B.get(w, 0) > FLOOR]
                ratio = max(abs(c[w])/B[w] for w in above)
                viol = sum(abs(c[w]) > B.get(w, 0) + FLOOR for w in c)
                out.append(dict(layout=name, eps=eps, seed=s, max_ratio=ratio, violations=viol, below_floor=len(c) - len(above),
                                max_delta=max(deltas) if deltas else 0))
    return out

def check_thm5_exponents(cases, eps=(0.02, 0.08), seeds=3, rng_seed=5, h=1e-4):
    """leading order: measured exponent of |c_w| (should be kappa) and of |d c_w / d theta| for a random direction in a middle block
    (should be >= kappa - 1), grouped by kappa."""
    rng = np.random.default_rng(rng_seed); rows = []
    for name, layers, n, d in cases:
        N = 2**n; K = kappa_table(layers, n, d)
        for s in range(seeds):
            r = np.random.default_rng([rng_seed, s]); state = r.bit_generator.state
            res = {}
            for e in eps:
                r.bit_generator.state = state; W, herm = near_id_blocks(len(layers), N, e, r); O = herm()
                m = 1 + r.integers(len(layers) - 1) if len(layers) > 1 else 0; A = herm()
                c = coeffs(W, layers, n, d, O)
                Wp = list(W); Wp[m] = W[m] @ expm(1j*h*A); Wm = list(W); Wm[m] = W[m] @ expm(-1j*h*A)
                cp, cm = coeffs(Wp, layers, n, d, O), coeffs(Wm, layers, n, d, O)
                res[e] = {w: (abs(c[w]), abs(cp[w] - cm[w])/(2*h)) for w in c}
            for w in res[eps[0]]:
                if w == tuple([0]*d): continue
                (c1, g1), (c2, g2) = res[eps[0]][w], res[eps[1]][w]
                if min(c1, c2, g1, g2) < 1e-14: continue
                k = np.log(eps[1]/eps[0])
                rows.append(dict(layout=name, w=w, kappa=K[w], exp_coeff=np.log(c2/c1)/k, exp_grad=np.log(g2/g1)/k))
    return rows

# ------------------------------------------------------------------------------------------------ Corollary 6
def kappa_table(layers, n, d):
    """min number of changes (ket configs + bra configs, counted per layer boundary) for every reachable frequency w.
    Configs live on Q = encoded qubits; non-encoded qubits never need to change."""
    Q = sorted({q for L in layers for q in L}); confs = list(itertools.product((1, -1), repeat=len(Q)))
    def freq(L, a, b):
        w = [0]*d
        for i, q in enumerate(Q):
            if q in L: w[L[q]] += (b[i] - a[i])//2
        return tuple(w)
    dp = {}
    for a in confs:
        for b in confs:
            key = (a, b, freq(layers[0], a, b)); dp[key] = 0
    for L in layers[1:]:
        new = {}
        for (a0, b0, w0), c in dp.items():
            for a in confs:
                ca = c + (a != a0)
                for b in confs:
                    f = freq(L, a, b); w = tuple(x + y for x, y in zip(w0, f)); k = (a, b, w); v = ca + (b != b0)
                    if v < new.get(k, 99): new[k] = v
        dp = new
    out = {}
    for (a, b, w), c in dp.items(): out[w] = min(out.get(w, 99), c)
    return out


def kappa_formula_perfeat(w, E):
    inter = [abs(x) for x in w if 0 < abs(x) < E]
    if not inter: return 0
    best = 99
    for ch in itertools.product(*[(v, E - v) for v in inter]): best = min(best, len(set(ch)))
    return best

def switches(seq, s): return sum(1 for l in range(len(seq)-1) if s[seq[l]] != s[seq[l+1]])

def check_cor6(sizes_i=((2, 2), (2, 3), (2, 4), (2, 5), (3, 2), (3, 3), (3, 4), (3, 5)), sizes_ii=((2, 1), (2, 2), (2, 3), (3, 1), (3, 2))):
    out_i, out_ii, out_sw = [], [], []
    for d, E in sizes_i:
        layers, n = perfeat(d, E); K = kappa_table(layers, n, d)
        zero_ok = all((K[w] == 0) == all(abs(x) in (0, E) for x in w) for w in K)
        exact = sum(K[w] == kappa_formula_perfeat(w, E) for w in K); bound = all(K[w] <= E//2 for w in K)
        out_i.append(dict(d=d, E=E, frequencies=len(K), kappa0_iff_top_or_zero=zero_ok, formula_equals_kappa=exact, le_floor_E_half=bound,
                          max_kappa=max(K.values())))
    for d, E in sizes_ii:
        for order in ("block", "alt"):
            layers, n = shared(order, d, E); K = kappa_table(layers, n, d); seq = [list(L.values())[0] for L in layers]
            ok = all(K[tuple(E*np.array(s))] == 2*switches(seq, s) for s in itertools.product((1, -1), repeat=d))
            out_ii.append(dict(d=d, E=E, order=order, kappa_corner_equals_2_switches=ok))
    for d in range(2, 7):
        for E in range(1, 5):
            for order in ("block", "alt"):
                seq = [j for _ in range(E) for j in range(d)] if order == "alt" else [j for j in range(d) for _ in range(E)]
                S = list(itertools.product((1, -1), repeat=d)); m = max(switches(seq, s) for s in S)
                mixed_min = min(switches(seq, s) for s in S if len(set(s)) == 2)
                pred = d - 1 if order == "block" else (d*E - 1 if d % 2 == 0 else (d - 1)*E)
                out_sw.append(dict(d=d, E=E, order=order, max_switches=m, predicted=pred, min_over_mixed=mixed_min))
    return out_i, out_ii, out_sw
