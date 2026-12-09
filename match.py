from mdlib import *
ARCH={"1 qubit":dict(arch="serial"),"qubit + ancilla":dict(arch="ancilla"),"qubit + 2 ancillas":dict(arch="ancilla2"),"1 qubit per feature":dict(arch="perfeat"),
 "1 per feature, lean":dict(arch="perfeat",block="lean",reps=2,post=True),"star, 1 layer":dict(arch="single",block="lean",ent="star",post=True),"CNOT ring, 1 layer":dict(arch="single",block="lean",post=True),"star x2, 1 layer":dict(arch="single",block="lean",ent="star",post=True,reps=2)}
def spectra(d,K=2):
    rows=[]
    for nm,a in ARCH.items():
        c=cell(d=d,K=K,target="match",**a)
        if check(c): continue
        for s in range(10):
            y=matched_target(c,s,False)(tensor_grid(2*K+2,d)); g,ne,ref,nr=spectrum_stats(y,K,d); y2=matched_target(c,s,True)(tensor_grid(2*K+2,d)); g2,ne2,_,_=spectrum_stats(y2,K,d)
            rows.append(dict(d=d,arch=nm,maxdev=abs(g-ref).max(),neff=ne,neff_ref=nr,sd=y.std(),scr_same=abs(g-g2).max()+abs(ne-ne2)))
    return pd.DataFrame(rows)
def cells(d,K=2,names=ARCH): return [cell(d=d,K=K,target=t,lrs=(.01,.03,.1),steps=3000,seeds=10,**ARCH[n]) for n in names for t in ("match","match_scr")]
if __name__=="__main__":
    S=pd.concat([spectra(d) for d in (1,2,3)]);S.to_csv("match_spectra.csv",index=False)
    print(S.groupby(["d","arch"],sort=False).agg(maxdev_med=("maxdev","median"),maxdev_max=("maxdev","max"),neff_min=("neff","min"),neff_med=("neff","median"),neff_max=("neff","max"),ref=("neff_ref","first"),sd=("sd","median"),sdmin=("sd","min"),scr=("scr_same","max")).round(3).to_string(),flush=True)
