"""Step 4 - can the trucks we recorded be found? (limits)
Outputs: trucks.csv, fig_truck_low_frequency.png, metrics.json"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import common as C

OUT = C.out_dir("step4_trucks")
plt = C.figure_style()
ev, X, LF = C.load_data()
ok, lab = ev.ok.values, ev.label_acoustic.values
car, bus, trk = ok & (lab == "car"), ok & (lab == "bus"), ok & (lab == "truck")
ct, y = car | trk, (lab == "truck").astype(int)
fold = np.full(len(ev), -1)
fold[car] = np.random.default_rng(0).integers(0, max(int(trk.sum()), 2), car.sum())
fold[trk] = np.arange(trk.sum())
s_loo = C.oof_scores(X, y, fold, ct)                              # every truck is scored by a model that never saw it
s_blk = C.oof_scores(X, y, ev.blk_all.values, ct)                 # the same model, validated by the 10 time blocks
top = lambda s, m=ct: f"{int((s[trk & m] >= np.percentile(s[car & m], 90)).sum())} of {int((trk & m).sum())}"
R = {"blocks": C.auc_ci(y[ct], s_blk[ct]), "loo": C.auc_ci(y[ct], s_loo[ct]), "lf": C.auc_ci(y[ct], LF[ct])}
rows = [{"Method": "Spectral model, 10 time blocks", "AUC, truck vs car": C.fmt(R["blocks"]), "Trucks above 90% of cars": top(s_blk)},
        {"Method": "Spectral model, each truck left out in turn", "AUC, truck vs car": C.fmt(R["loo"]), "Trucks above 90% of cars": top(s_loo)},
        {"Method": "Low-frequency minus tyre-band level, one feature, no training", "AUC, truck vs car": C.fmt(R["lf"]), "Trucks above 90% of cars": top(LF)}]
for v in ("raw", "preprocessed"):
    z = C.load_panns(ev, v)
    if z is not None:
        m, s = ct & np.isfinite(z[0]).all(1), z[0][:, z[2].index("Truck")]
        rows.append({"Method": f"PANNs 'Truck' output, no training ({v} audio)", "AUC, truck vs car": C.fmt(C.auc_ci(y[m], s[m])), "Trucks above 90% of cars": top(s, m)})
pd.DataFrame(rows).to_csv(OUT / "trucks.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))
sp = ev.speed_kmh.values
C.save_json(dict(n=int(trk.sum()), auc=R, found_loo=top(s_loo), lf_car=float(np.median(LF[car])), lf_bus=float(np.median(LF[bus])),
                 lf_trucks=sorted([float(v) for v in LF[trk]], reverse=True), lf_above_car_median=int((LF[trk] > np.median(LF[car])).sum()),
                 lf_slow_cars=float(np.nanmedian(LF[car & (sp < 10)])), lf_fast_cars=float(np.nanmedian(LF[car & (sp >= 35)]))), OUT / "metrics.json")

rng = np.random.default_rng(0)
fig, ax = plt.subplots()
C.box(ax, [LF[car], LF[bus]], [0, 1], [C.GREY, C.BLUE])
ax.plot(2 + rng.uniform(-0.12, 0.12, trk.sum()), LF[trk], "o", ms=18, color=C.ORANGE, mec="white", mew=1.5, zorder=3)
ax.plot([1.72, 2.28], [np.median(LF[trk])] * 2, color="black", lw=3, zorder=4)
ax.set_xticks([0, 1, 2])
ax.set_xticklabels([f"Cars\nn = {car.sum():,}", f"Buses\nn = {bus.sum()}", f"Trucks\nn = {trk.sum()}"])
ax.set_xlim(-0.6, 2.6)
ax.tick_params(axis="x", length=0)
ax.set_ylabel("Low-frequency minus\ntyre-band level (dB)")
ax.set_title("Trucks have more low-frequency engine sound,\nbut six trucks are too few for a detector")
fig.savefig(OUT / "fig_truck_low_frequency.png")
plt.close(fig)
