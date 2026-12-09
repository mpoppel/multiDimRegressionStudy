"""Oh et al. (2026): which coefficients a placement reaches, against how many it can control at once."""
from mdlib import *
def count(c,draws=3):
    """(reachable non-constant coefficients counted as real degrees of freedom incl. mean, Jacobian rank, parameters, total)"""
    m=Circ({**c,"out":"fixed"}); d,E=m.d,m.E; n=2*E+2; X=jnp.asarray(tensor_grid(n,d)); re=0; rk=0; P=0; g=jax.jit(m.raw)
    for s in range(draws):
        p,a=m.init(np.random.default_rng(s)); a=jax.tree_util.tree_map(jnp.asarray,a); C=np.abs(np.fft.fftn(np.asarray(g(p,a,X)).reshape((n,)*d)))/n**d; re=max(re,int((C>1e-10).sum()))
        x,un=ravel_pytree({"th":p["th"]}); P=x.size; J=np.asarray(jax.jit(jax.jacfwd(lambda x:m.raw({**p,**un(x)},a,X)))(x)); sv=np.linalg.svd(J,compute_uv=False); rk=max(rk,int((sv>1e-9*sv[0]).sum()))
    return dict(qubits=m.n,params=P,reachable=re,controllable=rk,total=(2*E+1)**d)
V={"proposed (star, expose + align)":dict(ent="star",post=True),"no expose/align (star, no closing rotation)":dict(ent="star",post=False),"path":dict(ent="path",post=True),"leaf readout":dict(ent="star",post=True,readout="z1"),"product state in":dict(ent="star",post=True,ent_first=False),"CNOT ring, no closing rotation":dict(ent="cnot",post=False),"CNOT ring + closing rotation":dict(ent="cnot",post=True)}
if __name__=="__main__":
    rows=[]
    for d,K in ((2,2),(2,3),(3,2),(2,4)):
        for nm,v in V.items():
            for reps in ((1,2,4) if nm.startswith("prop") and d*K<8 else (1,)): rows.append(dict(d=d,K=K,circuit=nm,reps=reps,**count(cell(arch="single",d=d,K=K,block="lean",reps=reps,**v),draws=2 if d*K<8 else 1)))
    rows.append(dict(d=2,K=2,circuit="universal blocks",reps=1,**count(cell(arch="single",d=2,K=2,block="su"),1)))
    for a in ("ancilla","perfeat"):
        for po in (False,True):
            for r in (1,2): rows.append(dict(d=2,K=3,circuit=f"re-upload {a}, lean, closing rotation={po}",reps=r,**count(cell(arch=a,d=2,K=3,block="lean",reps=r,post=po))))
    D=pd.DataFrame(rows);D.to_csv("placement.csv",index=False);print(D.to_string())
