"""Jacobian rank of Oh et al.'s own experimental circuit R C S R C R (star of CZ, Z on qubit 0, x on even and t on odd qubits) without building 2^n matrices."""
import sys; from mdlib import *
def circ(n,align_in=False):
    b=np.array(np.unravel_index(np.arange(2**n),(2,)*n)); cz=jnp.asarray(np.prod([np.where(b[0]&b[k],-1,1) for k in range(1,n)],0)); z=jnp.asarray(1.-2*b[0]); nl=4 if align_in else 3
    def app(st,U,q): st=st.reshape(2**q,2,-1); return jnp.einsum("ij,ajb->aib",U,st).reshape(-1)
    def f(th,x):
        th=th.reshape(nl,n,3); st=jnp.zeros(2**n,complex).at[0].set(1); H=jnp.array([[1,1],[1,-1]])/jnp.sqrt(2)
        def R(st,l):
            U=rot(th[l])
            for q in range(n): st=app(st,U[q],q)
            return st
        st=R(st,0)*cz; l=1
        if align_in: st=R(st,1); l=2
        for q in range(n):
            t=x[q%2]/2; st=app(st,jnp.array([[jnp.cos(t),-1j*jnp.sin(t)],[-1j*jnp.sin(t),jnp.cos(t)]]),q)
        st=R(st,l)*cz; st=R(st,l+1); return jnp.sum(jnp.abs(st)**2*z)
    return f,nl*n*3
for n in [4,6,8,10,14]:
    for al in (False,True):
        f,P=circ(n,al); K=n//2; X=jnp.asarray(tensor_grid(2*K+2,2)); th=jnp.asarray(np.random.default_rng(0).uniform(0,2*np.pi,P)); t=time.time()
        J=np.concatenate([np.asarray(jax.jit(jax.vmap(jax.grad(f),(None,0)))(th,X[i:i+16])) for i in range(0,len(X),16)]); s=np.linalg.svd(J,compute_uv=False); r=int((s>1e-9*s[0]).sum())
        print(n,"W_R^post" if al else "as in their experiments",P,"params, rank",r,"of",(2*K+1)**2,f"gap {s[r-1]/s[0]:.1e} -> {s[r]/s[0] if r<len(s) else 0:.1e}",f"{time.time()-t:.0f}s",flush=True)
