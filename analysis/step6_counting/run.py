"""Step 6 - counting vehicles per 30 s from audio (limits).
Outputs: counting.csv, counting_by_volume.csv, count_windows.csv, fig_counting.png, metrics.json"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
import common as C

OUT = C.out_dir("step6_counting")
plt = C.figure_style()
ev, X, LF = C.load_data()
ok, ses, W = ev.ok.values, ev.session.values, 30
rows = []
for s in C.SESSIONS:
    x, tt = C.load_audio(s)
    centers, L = C.band_levels_1s(x, tt)
    tp = ev.tp.values[ok & (ses == s)]
    for a in np.arange(tt[0, 1] + 0.5, tt[0, 1] + len(x) / C.SR - 1.0 - W / 2, W):
        m = (centers >= a) & (centers < a + W)
        if m.sum() >= 2:
            rows.append(dict(session=s, t_start=a, n=int(((tp >= a) & (tp < a + W)).sum()), x=np.r_[L[m].mean(0), L[m].max(0), L[m].std(0)]))
D = pd.DataFrame(rows)
XC, y = np.stack(D.x.values), D.n.values.astype(float)
D["block"] = np.concatenate([i * 5 + np.minimum(np.arange(n) * 5 // n, 4) for i, n in enumerate(D.groupby("session", sort=False).size())])
ridge = lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25)))
p = np.zeros(len(D))
for b in D.block.unique():
    a = (D.block != b).values
    p[~a] = np.clip(ridge().fit(XC[a], y[a]).predict(XC[~a]), 0, None)
D["predicted"] = p


def row(name, yt, yp, base):
    return {"Check": name, "Windows": len(yt), "Mean vehicles per window": f"{yt.mean():.1f}", "r": f"{np.corrcoef(yt, yp)[0, 1]:.2f}",
            "Mean error (vehicles)": f"{np.abs(yt - yp).mean():.2f}", "Mean error when guessing the mean": f"{np.abs(yt - base).mean():.2f}"}


res = [row("Both recordings, 10 time blocks", y, p, np.array([y[(D.block != b).values].mean() for b in D.block]))]
for a, b in [("field1", "field2"), ("field2", "field1")]:
    ma, mb = (D.session == a).values, (D.session == b).values
    res.append(row(f"Train {C.DAY[a]}, test {C.DAY[b]}", y[mb], np.clip(ridge().fit(XC[ma], y[ma]).predict(XC[mb]), 0, None), y[ma].mean()))
pd.DataFrame(res).to_csv(OUT / "counting.csv", index=False)
bins = [(0, 2), (3, 5), (6, 8), (9, 99)]
sel = lambda a, b: (y >= a) & (y <= b)
pd.DataFrame([{"True vehicles in window": f"{a} to {b}" if b < 99 else f"{a} or more", "Windows": int(sel(a, b).sum()),
               "Mean true": f"{y[sel(a, b)].mean():.1f}", "Mean predicted": f"{p[sel(a, b)].mean():.1f}"} for a, b in bins]).to_csv(OUT / "counting_by_volume.csv", index=False)
D.drop(columns="x").to_csv(OUT / "count_windows.csv", index=False)
C.save_json(dict(r=res[0]["r"], mae=res[0]["Mean error (vehicles)"], mae_mean=res[0]["Mean error when guessing the mean"], windows=len(D)), OUT / "metrics.json")
print(pd.DataFrame(res).to_string(index=False))

rng = np.random.default_rng(0)
fig, ax = plt.subplots()
ax.plot(y + rng.uniform(-0.22, 0.22, len(y)), p, "o", ms=10, color=C.GREY, alpha=0.55, mec="none")
lim = float(max(y.max(), p.max())) + 1
ax.plot([0, lim], [0, lim], color="black", lw=2)
bx, by = [y[sel(a, b)].mean() for a, b in bins], [p[sel(a, b)].mean() for a, b in bins]
ax.plot(bx, by, "s-", ms=18, color=C.BLUE, lw=3, mec="white", mew=1.5, zorder=3)
ax.text(lim * 0.70, lim * 0.86, "perfect\nagreement", ha="right", va="center")
ax.text(bx[-1] + 0.6, by[-1] - 1.6, "mean prediction", color=C.BLUE, va="top")
ax.set_xlim(-0.8, lim)
ax.set_ylim(-0.5, lim)
ax.set_xlabel("Vehicles in a 30 s window, from the labels")
ax.set_ylabel("Vehicles predicted from audio")
ax.set_title(f"Audio follows traffic volume (r = {res[0]['r']})\nbut undercounts busy windows")
ax.text(0.02, 0.97, f"n = {len(y)} windows, two recordings", transform=ax.transAxes, va="top", color="#555555")
fig.savefig(OUT / "fig_counting.png")
plt.close(fig)
