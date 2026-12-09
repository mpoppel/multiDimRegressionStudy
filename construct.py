"""Does training find the Perez-Salinas construction? (one qubit, d=2 or 3, inputs on half a period)
1. train a circuit with tunable gates RX(w.x);  2. replace every RX(w_k x_k) by N fixed gates RX(x_k) with fitted blocks in between
   (their Lemma C1);  3. compare that circuit with the SAME circuit trained from a random start, and fine-tune both."""
from mdlib import *
from mdlib import fit_first_order, fit_lm
Xax=np.array([[0,1],[1,0]],complex)
def RXm(t): return np.cos(t/2)[...,None,None]*np.eye(2)-1j*np.sin(t/2)[...,None,None]*Xax
def fit_gates(w,N,rmax,starts=24,iters=300,seed=0):
    """SU(2) blocks V_0..V_N with V_N RX(x) ... RX(x) V_0 ~ RX(w x) on |x|<=rmax. Returns blocks and the largest spectral-norm error per gate."""
    xs=jnp.linspace(-rmax,rmax,41); G=jnp.asarray(pauli_basis(1)); RX=jnp.asarray(RXm(np.asarray(xs)))
    def prod(th):
        V=expm_fixed(-.5j*jnp.tensordot(th.reshape(-1,3).astype(complex),G,axes=1)); U=jnp.broadcast_to(V[0],(len(xs),2,2))
        for n in range(N): U=V[n+1]@(RX@U)
        return U
    class M: f=staticmethod(lambda p,ax,X:(lambda D:jnp.concatenate([D.real.ravel(),D.imag.ravel()]))(prod(p["th"])))
    rng=np.random.default_rng(seed); nw=len(w); T=np.stack([RXm(wi*np.asarray(xs)) for wi in w]); Y=np.concatenate([T.real.reshape(nw,-1),T.imag.reshape(nw,-1)],1)
    Yr=jnp.asarray(np.repeat(Y,starts,0)); p0={"th":jnp.asarray(rng.normal(size=(nw*starts,(N+1)*3))*np.tile(np.linspace(.2,2,starts),nw)[:,None])}
    p,l,_,_=fit_lm(M,p0,jnp.zeros((nw*starts,1)),None,Yr,iters,64)
    l=np.asarray(l).reshape(nw,starts); th=np.asarray(p["th"]).reshape(nw,starts,-1); best=th[np.arange(nw),l.argmin(1)]
    V=np.asarray(jax.vmap(lambda t:expm_fixed(-.5j*jnp.tensordot(t.reshape(-1,3).astype(complex),G,axes=1)))(jnp.asarray(best)))
    U=np.asarray(jax.vmap(prod)(jnp.asarray(best))); return V,np.linalg.norm(U-T,2,axis=(-2,-1)).max(1)
def run(d,E,seeds=6,Ns=(2,4,8),steps=3000,xr=.5,target="dense",K=2,M=600):
    c=cell(d=d,K=K,extra=E-K,arch="serial",enc="dense",target=target,sampling="random",xrange=xr,ratio=M/(2*K+1)**d); m=Circ(c); X=jnp.asarray(train_x(c)); out=[]
    tg=[make_target(c,s) for s in range(seeds)]; Y=jnp.asarray(np.stack([t(np.asarray(X)) for t in tg])); ini=[m.init(np.random.default_rng([1,s])) for s in range(seeds)]
    lr=jnp.full(seeds,.02); (p,l,_,_),_=fit_first_order(m,"adam",stack([i[0] for i in ini]),stack([i[1] for i in ini]),X,Y,lr,steps,seeds)
    print(f"d={d}, {m.L} tunable gates RX(w.x): R2 =",np.round(1-np.asarray(l),3),"max|w| =",round(float(jnp.abs(p["a"]).max()),2),flush=True)
    for N in Ns:
        c2=cell(**{**{k:v for k,v in c.items()},"enc":"unary","K":m.L*N,"T":None,"extra":0,"order":f"rep{N}"}); c2.update(T=None); m2=Circ(c2); bases=[];errs=[]
        for s in range(seeds):
            ps=take(p,s); B=np.asarray(m.blocks(ps,jax.tree_util.tree_map(jnp.asarray,ini[s][1]))); W=np.asarray(ps["a"])[:,0,:]   # (L,d)
            V,e=fit_gates(W.ravel(),N,np.pi*xr,seed=s); errs.append(e.max()); V=V.reshape(m.L,d,N+1,2,2); acc=B[0]; b=[]
            for j in range(m.L):
                for k in range(d):
                    b.append(V[j,k,0]@acc)
                    for n in range(1,N): b.append(V[j,k,n])
                    acc=V[j,k,N]
                acc=B[j+1]@acc
            b.append(acc); bases.append(np.stack(b))
        th=np.zeros((seeds,m2.L+1,3)); q={"th":jnp.asarray(th),"sc":p["sc"],"b":p["b"]}; aux={"base":jnp.asarray(np.stack(bases))}
        r=lambda q,aux:[float(r2(np.asarray(Y[s]),np.asarray(m2.f(take(q,s),take(aux,s),X)))) for s in range(seeds)]
        r0=r(q,aux); rnd=[m2.init(np.random.default_rng([2,s])) for s in range(seeds)]
        ft=lambda q,aux,lr:1-np.asarray(fit_first_order(m2,"adam",q,aux,X,Y,jnp.full(seeds,lr),steps,seeds)[0][1])
        fine=ft(q,aux,.002); q1,a1=stack([i[0] for i in rnd]),stack([i[1] for i in rnd]); rand=np.maximum.reduce([ft(q1,a1,l) for l in (.003,.01,.03)])
        rec=dict(d=d,N=N,gates=m2.L,tunable_gates=m.L,tunable=np.median(1-np.asarray(l)),gate_err=float(np.median(errs)),construction=np.median(r0),construction_tuned=np.median(fine),random_start=np.median(rand),wins=int((fine>rand).sum()),seeds=seeds)
        out.append(rec); print({k:(round(float(v),4)) for k,v in rec.items()},flush=True)
    return pd.DataFrame(out)
def dynamics(d=2,E=8,seeds=6,steps=3000):
    """how much training reshapes the quantum feature geometry: kernel |<psi(x)|psi(x')>|^2 at start and end"""
    rows=[]
    for arch in ("serial","ancilla"):
        for enc in ("unary","dense"):
            c=cell(d=d,K=2,extra=E-2,arch=arch,enc=enc,target="dense",sampling="random",ratio=600/5**d); m=Circ(c); X=jnp.asarray(train_x(c)); tg=[make_target(c,s) for s in range(seeds)]; Y=np.stack([t(np.asarray(X)) for t in tg]); ini=[m.init(np.random.default_rng([1,s])) for s in range(seeds)]
            (p,l,_,_),_=fit_first_order(m,"adam",stack([i[0] for i in ini]),stack([i[1] for i in ini]),X,jnp.asarray(Y),jnp.full(seeds,.02),steps,seeds)
            def ker(p,ax):
                B=m.blocks(p,ax); H=jnp.asarray(m.H); A=jnp.asarray(m.A) if enc=="unary" else p["a"]; st=jnp.broadcast_to((H@B[0])[:,0],(len(X),m.N))
                for i in range(m.L): st=(st*jnp.exp(-.5j*((X@A[i].T)@jnp.asarray(m.bits)[:,m.q[i]].T)))@(H@B[i+1]@H).T
                return np.abs(np.asarray(st@st.conj().T))**2
            cen=lambda K:K-K.mean(0)-K.mean(1)[:,None]+K.mean()
            for s in range(seeds):
                ax=jax.tree_util.tree_map(jnp.asarray,ini[s][1]); K0,K1=cen(ker(jax.tree_util.tree_map(jnp.asarray,ini[s][0]),ax)),cen(ker(take(p,s),ax)); y=Y[s]-Y[s].mean(); kta=lambda K:float(y@K@y/np.linalg.norm(K)/(y@y))
                rows.append(dict(arch=arch,enc=enc,r2=1-float(l[s]),kernel_change=np.linalg.norm(K1-K0)/np.linalg.norm(K0),align_start=kta(K0),align_end=kta(K1)))
    return pd.DataFrame(rows)
if __name__=="__main__":   # the notebook nb4_one_qubit calls run() and dynamics()
    run(2,4).to_csv("construct_d2.csv",index=False); run(3,4,Ns=(2,4)).to_csv("construct_d3.csv",index=False)
    D=dynamics(); D.to_csv("dynamics.csv",index=False); print(D.groupby(["arch","enc"]).median().round(3))
