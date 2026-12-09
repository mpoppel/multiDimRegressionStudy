from match import *
ST=["ancilla","perfeat","lean","star","ring"]
def ccells(d=3,K=2): return [cell(d=d,K=K,target=f"matchT@{s}",lrs=(.01,.03,.1),steps=3000,seeds=10,**MATCH_SRC[m]) for m in ST for s in ST]
if __name__=="__main__": run_cells(ccells(),tag="R_cross")
