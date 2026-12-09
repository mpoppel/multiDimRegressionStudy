"""plots and tables for the exploration. All functions take the DataFrame from mdlib.load()."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt, itertools
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 8, "figure.dpi": 110})
COL = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#555555", "#000000", "#8C6D31", "#7B4173"]
def wilson(k, n, z=1.96):
    p = k/n; a = z*z/n; c = (p+a/2)/(1+a); h = z*np.sqrt(p*(1-p)/n+a/(4*n))/(1+a); return c-h, c+h
METRICS = {"solved": ("share of runs with R² ≥ 0.99", lambda g: (g.r2_train >= .99).mean()),
           "r2": ("median training R²", lambda g: g.r2_train.median()),
           "test": ("median test R²", lambda g: g.r2_test.clip(-1).median()),
           "loss": ("median 1 − R² (training)", lambda g: max((1-g.r2_train).median(), 1e-12)),
           "steps": ("median steps to R² = 0.99 (never = ∞)", lambda g: g["steps_0.99"].fillna(np.inf).median())}
def lines(df, color, panel=None, metric="solved", x="d", title=None, hline=None):
    """one line per value of `color`, one panel per value of `panel` (a column or a list of columns)."""
    df = df.copy(); panel = [panel] if isinstance(panel, str) else (panel or [])
    df["_p"] = df[panel].astype(str).agg(" | ".join, axis=1) if panel else ""
    ps = sorted(df._p.unique()); vals = sorted(df[color].unique(), key=lambda v: (str(type(v)), v)); nc = min(4, len(ps)); nr = -(-len(ps)//nc)
    fig, ax = plt.subplots(nr, nc, figsize=(3.1*nc+.8, 2.5*nr), squeeze=False, sharey=True, layout="constrained")
    lab, fn = METRICS[metric]; off = np.linspace(-.06, .06, max(2, len(vals)))
    for a, p in itertools.zip_longest(ax.flat, ps):
        if p is None: a.axis("off"); continue
        for i, v in enumerate(vals):
            g = df[(df._p == p) & (df[color] == v)].groupby(x)
            if not len(g): continue
            xs = np.array(list(g.groups)); ys = np.array([fn(h) for _, h in g]); c = COL[i % len(COL)]
            a.plot(xs+off[i], ys, "o-", color=c, ms=4, label=str(v))
            if metric == "solved":
                ci = np.array([wilson((h.r2_train >= .99).sum(), len(h)) for _, h in g]); a.vlines(xs+off[i], ci[:, 0], ci[:, 1], color=c, lw=1, alpha=.6)
        a.set_title(p, fontsize=9, loc="left"); a.set_xlabel("input dimension d" if x == "d" else x); a.set_xticks(sorted(df[x].unique()))
        if metric == "loss": a.set_yscale("log")
        if metric == "solved": a.set_ylim(-.04, 1.04)
    for a in ax[:, 0]: a.set_ylabel(lab)
    h, l = {}, None
    for a in ax.flat:
        for hh, ll in zip(*a.get_legend_handles_labels()): h.setdefault(ll, hh)
    fig.legend(h.values(), h.keys(), title=color, loc="outside right upper")
    if title: fig.suptitle(title, fontsize=10)
    return fig
def penalty(df, axes, d_hi=None):
    """how much each level of each axis loses between d=1 and the highest d; same cells otherwise. Sorted by loss in solved share."""
    rows = []
    for ax in axes:
        for v, g in df.groupby(ax):
            s = g.groupby("d").r2_train.agg(n="size", solved=lambda r: (r >= .99).mean(), med="median")
            if 1 not in s.index or len(s) < 2: continue
            hi = d_hi or s.index.max()
            if hi in s.index: rows.append(dict(axis=ax, value=v, runs_d1=s.n[1], d_hi=hi, runs_hi=s.n[hi], solved_d1=s.solved[1], solved_hi=s.solved[hi], drop=s.solved[1]-s.solved[hi], R2_d1=s.med[1], R2_hi=s.med[hi]))
    return pd.DataFrame(rows).sort_values("drop", ascending=False).round(3) if rows else pd.DataFrame()
def summary(df, by=("series", "target", "arch", "opt", "d")):
    g = df.groupby(list(by))
    return pd.DataFrame(dict(runs=g.size(), coeffs=g.n_coeff.first(), params=g.n_params.first(), rank=g.rank_init.max(), solved=g.r2_train.apply(lambda r: (r >= .99).mean()), R2_min=g.r2_train.min(), R2_median=g.r2_train.median(), R2_max=g.r2_train.max(), test=g.r2_test.median(), lsq=g.r2_lsq.median(), stuck_tangent=g.resid_tangent_end.median())).round(3)
def by_order(df, panel="target"):
    """error divided by target power, per interaction order: 1 = not learned at all, 0 = perfect."""
    d = df[df.get("pow_o1").notna()]; ps = sorted(d[panel].unique()); ds = sorted(d.d.unique())
    fig, ax = plt.subplots(1, len(ps), figsize=(3*len(ps)+.6, 2.6), squeeze=False, sharey=True, layout="constrained")
    for a, p in zip(ax[0], ps):
        for i, (dd, g) in enumerate(d[d[panel] == p].groupby("d")):
            os = [o for o in range(1, dd+1) if f"pow_o{o}" in g and (g[f"pow_o{o}"] > 1e-6).any()]
            ys = [(g[f"err_o{o}"]/g[f"pow_o{o}"].where(g[f"pow_o{o}"] > 1e-6)).median() for o in os]
            c = COL[ds.index(dd)]; a.plot(os, ys, "o-", color=c, label=f"d={dd}")
            if "pow_corner" in g and (g.pow_corner > 1e-6).any(): a.plot(dd+.25, (g.err_corner/g.pow_corner.where(g.pow_corner > 1e-6)).median(), "*", color=c, ms=9)
        a.set_title(p, loc="left", fontsize=9); a.set_xlabel("interaction order (★ = corners)")
    ax[0, 0].set_ylabel("relative error"); ax[0, -1].legend(); return fig
def anatomy(df, color="d", panel="target"):
    """unsolved runs: is the remaining error inside the tangent space (slow) or outside it (stuck in a minimum)?"""
    d = df[df.resid_tangent_end.notna() & (df.r2_train < .999)]; ps = sorted(d[panel].unique())
    if not ps: return print("no unsolved runs")
    fig, ax = plt.subplots(1, len(ps), figsize=(3*len(ps)+.6, 2.6), squeeze=False, sharey=True, sharex=True, layout="constrained")
    for a, p in zip(ax[0], ps):
        for i, (v, g) in enumerate(d[d[panel] == p].groupby(color)): a.plot(g.resid_tangent_end.clip(1e-8), g.r2_train, "o", ms=4, alpha=.6, color=COL[i], label=f"{color}={v}")
        a.set_xscale("log"); a.set_title(p, loc="left", fontsize=9); a.set_xlabel("share of error in tangent space\n(left: stuck, right: still moving)")
    ax[0, 0].set_ylabel("final R²"); h = {}
    for a in ax[0]:
        for hh, ll in zip(*a.get_legend_handles_labels()): h.setdefault(ll, hh)
    fig.legend(h.values(), h.keys(), loc="outside right upper"); return fig
def rank_plot(df):
    """final R² against the share of coefficients the circuit can control (Jacobian rank / number of coefficients)."""
    d = df[df.rank_init.notna() & ~df.arch.isin(["mlp", "linfourier"])].copy(); d["_x"] = (d.rank_init/d.n_coeff).clip(upper=1); ts = sorted(d.target.unique())
    fig, ax = plt.subplots(figsize=(5.2, 3.2), layout="constrained")
    for i, (t, g) in enumerate(d.groupby("target")): 
        m = g.groupby("cell").agg(x=("_x", "max"), y=("r2_train", "median")); ax.plot(m.x, m.y, "o", ms=4, alpha=.7, color=COL[i % len(COL)], label=t)
    _t = np.linspace(.01, 1, 200); ax.plot(_t, _t, ":", color="grey"); ax.set_xlim(0, 1.04); ax.set_xlabel("Jacobian rank / number of coefficients (dotted: R² = ratio)"); ax.set_ylabel("median R² per cell"); fig.legend(loc="outside right upper", ncols=1+len(ts)//12); return fig
def curves(df, n=20):
    d = df[df.curve.notna() & (df.opt == "adam")]; ds = sorted(d.d.unique()); ts = sorted(d.target.unique())
    fig, ax = plt.subplots(1, len(ts), figsize=(3*len(ts)+.4, 2.5), squeeze=False, sharey=True, layout="constrained")
    for a, t in zip(ax[0], ts):
        for i, dd in enumerate(ds):
            for c in d[(d.target == t) & (d.d == dd)].curve.head(n): a.plot(np.linspace(0, 1, len(c)), c, color=COL[i], lw=.7, alpha=.5)
            a.plot([], [], color=COL[i], label=f"d={dd}")
        a.set_yscale("log"); a.set_title(t, loc="left", fontsize=9); a.set_xlabel("training progress")
    ax[0, 0].set_ylabel("1 − R²"); ax[0, -1].legend(); return fig
