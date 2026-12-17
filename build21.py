exec(open('build.py').read().split('nb("nb0_checks')[0])
nb("nb21_profile_real.ipynb",[("m","""
# NB21 · Where real targets put their learnable signal (classical only, about 10–20 minutes)

**Why.** nb20 found no effect of layout, order or start on California and kin8nm, while nb19 found large effects on synthetic corner targets. This notebook measures, on the real data, the same quantities that `profile21.py` measures on every synthetic family, so the two can be compared on one scale. No circuit is trained.

**What is measured** for each dataset and size (d, E) as in nb20 (all held-out, 1500 test points):
- **Shell profile.** Test R² of a cross-validated Fourier ridge fit restricted to frequencies with |w|₁ ≤ k, for k = 0 … dE. `path90`: smallest k reaching 90 % of the full-box R². `mean path`: the signal-weighted |w|₁.
- **Interaction profile.** The same, restricted to interaction order ≤ m.
- **Corner and corner-region gain.** Test R² lost when the corners (all |w_j| = E), or the region (all |w_j| ≥ E/2), are removed from the fit. This bounds what any effect confined to those coefficients can change in test R².
- **Null.** The same gains with the training targets permuted (what noise alone gives).
- **Domain.** All of the above with the features quantile-mapped to the half window [−π/2, π/2] (as in nb20) and to the full period [−π, π].
- **Data quantity.** Box R² and region gain against the number of training points (250 … 6000): does more data reveal more high-order signal?
- **Noise ceiling.** Gradient boosting and k-nearest-neighbour R² as a rough upper reference.

Results go to `results/nb21/custom` (`profiles.jsonl`, `learning_curve.csv`, `ebudget.csv`, `ceiling.csv`); send back that folder."""),
("c",IMP+'''
import importlib, json, tests20, profile21 as P; importlib.reload(tests20); importlib.reload(P)
from tests20 import load_data
use_folder("nb21")
CUST = pathlib.Path(mdlib.RESULTS)/"custom"; CUST.mkdir(parents=True, exist_ok=True)
DATASETS = ["california", "kin8nm"]
SIZES = {2: 6, 3: 4, 4: 2}
OUT = CUST/"profiles.jsonl"
def save(rec):
    with open(OUT, "a") as f: f.write(json.dumps(rec) + "\\n")'''),
("m","""## Profiles: half window vs full period, with permutation null"""),
("c",'''
done = set()
if OUT.exists():
    for l in open(OUT): r = json.loads(l); done.add((r["source"], r["d"], r["xrange"], r["null"]))
for name in DATASETS:
    for d, E in SIZES.items():
        for xr in (0.5, 1.0):
            D = load_data(name, d, xrange=xr)
            for null in (False, True):
                if (name, d, xr, null) in done: continue
                y = np.random.default_rng(0).permutation(D["y"]) if null else D["y"]
                t0 = time.time(); o = P.profile(D["X"], y, D["Xt"], D["yt"], E)
                o.update(source=name, family="real", xrange=xr, null=null, features=D["features"], mi=D["mi"]); save(o)
                print(f"{name:10s} d={d} window={'half' if xr == .5 else 'full'} {'NULL ' if null else '     '} box R2 {o['r2_box']:.3f} (train {o['r2_box_train']:.3f})  "
                      f"path90 {o['path90']}/{d*E}  mean path {o['mean_path']:.1f}  region {o['region_gain']:+.4f}  corner {o['corner_gain']:+.4f}  ({time.time()-t0:.0f}s)", flush=True)'''),
("m","""## Data quantity: does more data reveal high-order signal?"""),
("c",'''
rows = []
for name in DATASETS:
    for d, E in SIZES.items():
        for n in (250, 500, 1000, 1500, 3000, 6000):
            D = load_data(name, d, n_train=n, n_test=1500)
            o = P.profile(D["X"], D["y"], D["Xt"], D["yt"], E)
            rows.append(dict(dataset=name, d=d, E=E, n_train=n, n_coeff=o["n_coeff"], r2_box=o["r2_box"], r2_box_train=o["r2_box_train"],
                             path90=o["path90"], mean_path=o["mean_path"], region_gain=o["region_gain"], corner_gain=o["corner_gain"]))
            print(rows[-1], flush=True)
LC = pd.DataFrame(rows); LC.to_csv(CUST/"learning_curve.csv", index=False); LC.round(4)'''),
("m","""## Frequency budget matched to the data

A synthetic check here (planar arm, `ebudget21.py`) found that kinematic targets put large held-out power in the **corners when E equals the target's own per-feature bandwidth** (E = 1: corner gain 0.08–0.53 for d = 2–4), and none once E exceeds it (E ≥ 2: corner gain ≈ 0). nb20 used E = 6, 4, 2 and quantile-mapped the features, which bends trigonometric structure in the raw angles. kin8nm is the forward kinematics of a robot arm, its features joint angles; so here it is profiled with the raw angles (no remapping) and E = 1, 2, for d up to 7, with 6000 training points. California is included as a contrast (quantile map only)."""),
("c",'''
import sklearn.datasets as skd
raw = skd.fetch_openml(name="kin8nm", version=1, as_frame=True).data.astype(float)
print("kin8nm raw feature ranges:"); print(raw.describe().loc[["min", "max", "std"]].round(3))
rows = []
for name, mapping in (("kin8nm", "raw"), ("kin8nm", "quantile"), ("california", "quantile")):
    for E, ds in ((1, (2, 3, 4, 5, 6, 7)), (2, (2, 3, 4))):
        for d in ds:
            D = load_data(name, d, n_train=6000, n_test=1500, mapping=mapping)
            for null in (False, True):
                y = np.random.default_rng(0).permutation(D["y"]) if null else D["y"]
                o = P.profile(D["X"], y, D["Xt"], D["yt"], E)
                rows.append(dict(dataset=name, mapping=mapping, d=d, E=E, null=null, n_coeff=o["n_coeff"], r2_box=o["r2_box"], r2_box_train=o["r2_box_train"],
                                 path90=o["path90"], mean_path=o["mean_path"], region_gain=o["region_gain"], corner_gain=o["corner_gain"],
                                 by_order=json.dumps(o["by_order"]), features=", ".join(D["features"])))
                print(f"{name:10s} {mapping:8s} d={d} E={E} {'NULL' if null else '    '} box R2 {o['r2_box']:.3f}  path90 {o['path90']}/{d*E}  region {o['region_gain']:+.4f}  corner {o['corner_gain']:+.4f}", flush=True)
EB = pd.DataFrame(rows); EB.to_csv(CUST/"ebudget.csv", index=False); EB.drop(columns=["by_order", "features"]).round(4)'''),
("m","""## Noise ceiling (rough): flexible classical models on the same features"""),
("c",'''
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
rows = []
for name in DATASETS:
    for d, E in SIZES.items():
        D = load_data(name, d)
        g = HistGradientBoostingRegressor(random_state=0).fit(D["X"], D["y"])
        k = max(((kk, P.r2(D["yt"], KNeighborsRegressor(kk).fit(D["X"], D["y"]).predict(D["Xt"]))) for kk in (5, 10, 20, 40)), key=lambda t: t[1])
        rows.append(dict(dataset=name, d=d, gradient_boosting=P.r2(D["yt"], g.predict(D["Xt"])), knn=k[1], knn_k=k[0]))
CE = pd.DataFrame(rows); CE.to_csv(CUST/"ceiling.csv", index=False); CE.round(4)'''),
("c",'''
R = pd.DataFrame([json.loads(l) for l in open(OUT)])
fig, axs = plt.subplots(len(DATASETS), len(SIZES), figsize=(4*len(SIZES), 3.2*len(DATASETS)), squeeze=False)
for i, name in enumerate(DATASETS):
    for j, (d, E) in enumerate(SIZES.items()):
        ax = axs[i, j]
        for (xr, null), ls in zip([(0.5, False), (1.0, False), (0.5, True)], ("-", "--", ":")):
            r = R[(R.source == name) & (R.d == d) & (R.xrange == xr) & (R.null == null)]
            if len(r): bp = r.iloc[0].by_path; ax.plot([p["k"] for p in bp], [p["r2_test"] for p in bp], ls, label=f"{'half' if xr == .5 else 'full'} window{' (permuted)' if null else ''}")
        ax.set_title(f"{name}, d={d}, E={E}"); ax.set_xlabel("max |w|₁ in fit"); ax.set_ylabel("test R²")
        if i == j == 0: ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(CUST/"nb21.png", dpi=150); plt.show()''')])
