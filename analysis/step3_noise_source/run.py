"""Step 3 - who is the noise source? (poster result B)
Pass-by level of buses against cars: on the test set of each day, in the same lane over all data, and using only the
microphone model's own calls. Also the spectrum-shape difference the model uses.
Outputs: test_set_by_day.csv, same_lane.csv, spectrum_difference.csv, fig_resultB_testset.png (poster),
         fig_noise_by_lane.png, fig_spectrum_bus_vs_car.png (evidence), metrics.json"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import common as C

OUT = C.out_dir("step3_noise_source")
plt = C.figure_style()
ev, X, LF = C.load_data()
ok, lab, ses, te, near = ev.ok.values, ev.label_acoustic.values, ev.session.values, ev.is_test.values, ev.near.values
car, bus, trk = ok & (lab == "car"), ok & (lab == "bus"), ok & (lab == "truck")
peak = X[:, 48]                                                   # loudest moment of the pass, dB (uncalibrated)
sc = pd.read_csv(C.ROOT / "step2_bus_vs_car" / "out" / "scores.csv")   # the chosen model's calls on the test set
call = dict(zip(sc.event_uuid.astype(str), sc.called_bus_test))
called = np.array([call.get(str(u), np.nan) for u in ev.event_uuid.values], dtype=float)
all_ = np.ones(len(ev), bool)

rows = []
for name, m in [(C.DAY[s], ses == s) for s in C.SESSIONS] + [("both days", all_)]:
    b, c = bus & te & m, car & te & m
    cb, cc = te & m & (called == 1), te & m & (called == 0)
    rows.append({"Test set": name, "Cars": int(c.sum()), "Buses": int(b.sum()), "Buses, % of vehicles": f"{b.sum() / (b.sum() + c.sum()) * 100:.0f}%",
                 "Bus minus car level, video labels (dB)": C.fmt(C.median_diff_ci(peak[b], peak[c]), 1),
                 "Buses louder than the median car": f"{int((peak[b] > np.median(peak[c])).sum())} of {int(b.sum())}",
                 "Called bus minus called car, microphone only (dB)": C.fmt(C.median_diff_ci(peak[cb], peak[cc]), 1),
                 "Near-lane share, cars / buses": f"{near[c].mean() * 100:.0f}% / {near[b].mean() * 100:.0f}%"})
T = pd.DataFrame(rows)
T.to_csv(OUT / "test_set_by_day.csv", index=False)
print(T.T.to_string())
lane = []
for name, m in [("Near lane", near), ("Far lane", ~near), ("Both lanes pooled", all_)] + [(C.DAY[s], ses == s) for s in C.SESSIONS]:
    lane.append({"All data": name, "Buses": int((bus & m).sum()), "Cars": int((car & m).sum()),
                 "Bus minus car, median pass-by level (dB)": C.fmt(C.median_diff_ci(peak[bus & m], peak[car & m]), 1),
                 "Buses louder than the median car": f"{(peak[bus & m] > np.median(peak[car & m])).mean() * 100:.0f}%"})
pd.DataFrame(lane).to_csv(OUT / "same_lane.csv", index=False)
d = lambda r: float(r.split(" ")[0])
C.save_json(dict(day_db={r["Test set"]: d(r["Bus minus car level, video labels (dB)"]) for r in rows},
                 louder=rows[-1]["Buses louder than the median car"], louder_by_day={r["Test set"]: r["Buses louder than the median car"] for r in rows},
                 n_bus_by_day={r["Test set"]: r["Buses"] for r in rows},
                 mic_only=rows[-1]["Called bus minus called car, microphone only (dB)"], near=lane[0]["Bus minus car, median pass-by level (dB)"],
                 far=lane[1]["Bus minus car, median pass-by level (dB)"], pooled=lane[2]["Bus minus car, median pass-by level (dB)"],
                 bus_share=f"{bus.sum() / (car | bus | trk).sum() * 100:.1f}%"), OUT / "metrics.json")

rng = np.random.default_rng(0)
# poster figure B: test set of each day
fig, axs = plt.subplots(1, 2, figsize=(11.5, 5.8), sharey=True)
for ax, s in zip(axs, C.SESSIONS):
    m = te & (ses == s)
    c, b = peak[car & m], peak[bus & m]
    c, b = c - np.median(c), b - np.median(c)
    mins = (ev.t_end[ses == s].iloc[0] - ev.test_from[ses == s].iloc[0]) / 60
    C.box(ax, [c], [0], [C.GREY])
    ax.plot(1 + rng.uniform(-0.14, 0.14, len(b)), b, "o", ms=16, color=C.BLUE, mec="white", mew=1.5, zorder=3)
    ax.plot([0.72, 1.28], [np.median(b)] * 2, color="black", lw=3, zorder=4)
    ax.axhline(0, color="#999999", lw=1.5, ls=(0, (4, 4)), zorder=0)
    ax.text(1.36, np.median(b), f"+{np.median(b):.0f} dB", va="center", color=C.BLUE)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"Cars\nn = {len(c)}", f"Buses\nn = {len(b)}"])
    ax.set_xlim(-0.6, 1.85)
    ax.tick_params(axis="x", length=0)
    ax.set_title(f"Test set, {C.DAY[s].split(' (')[0]}\n(last {mins:.0f} min, {'daylight' if s == 'field1' else 'after dark'})")
axs[0].set_ylabel("Pass-by level relative to\nthe median car (dB)")
fig.savefig(OUT / "fig_resultB_testset.png")
plt.close(fig)

# evidence: all data by lane
ref = np.median(peak[car & ~near])
fig, axs = plt.subplots(1, 2, sharey=True)
for ax, m, title in [(axs[0], near, "Near lane (about 3 m)"), (axs[1], ~near, "Far lane (about 13 m)")]:
    c, b, t = peak[car & m] - ref, peak[bus & m] - ref, peak[trk & m] - ref
    C.box(ax, [c, b], [0, 1], [C.GREY, C.BLUE])
    ax.plot(2 + rng.uniform(-0.1, 0.1, len(t)), t, "o", ms=18, color=C.ORANGE, mec="white", mew=1.5, zorder=3)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels([f"Cars\nn = {len(c)}", f"Buses\nn = {len(b)}", f"Trucks\nn = {len(t)}"])
    ax.set_xlim(-0.6, 2.6)
    ax.set_title(title)
    ax.tick_params(axis="x", length=0)
    ax.text(1, np.percentile(b, 95) + 0.8, f"+{np.median(b) - np.median(c):.1f} dB\nvs cars", ha="center", va="bottom", color=C.BLUE)
axs[0].set_ylabel("Pass-by level relative to\na far-lane car (dB)")
axs[0].margins(y=0.12)
fig.suptitle("All data: a bus is louder than a car in the same lane", fontsize=24, x=0.02, ha="left")
fig.savefig(OUT / "fig_noise_by_lane.png")
plt.close(fig)

# evidence: spectrum shape, bus minus car
S = X[:, :48]
dd = S[bus].mean(0) - S[car].mean(0)
se = 1.96 * np.sqrt(S[bus].var(0, ddof=1) / bus.sum() + S[car].var(0, ddof=1) / car.sum())
pd.DataFrame({"band_centre_hz": C.BAND_HZ.round(0), "bus_minus_car_db": dd.round(2), "ci95_half_width_db": se.round(2)}).to_csv(OUT / "spectrum_difference.csv", index=False)
fig, ax = plt.subplots()
ax.axhline(0, color="black", lw=1.5)
ax.fill_between(C.BAND_HZ, dd - se, dd + se, color=C.BLUE, alpha=0.25, lw=0)
ax.plot(C.BAND_HZ, dd, color=C.BLUE, lw=4)
ax.set_xscale("log")
ax.set_xticks([100, 200, 500, 1000, 2000, 5000])
ax.set_xticklabels(["100", "200", "500", "1,000", "2,000", "5,000"])
ax.minorticks_off()
ax.set_xlim(75, 8200)
ax.text(0.01, 0.03, f"{bus.sum()} buses, {car.sum():,} cars; 0 = same as cars; band = 95% interval", transform=ax.transAxes, fontsize=18, color="#555555")
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Bus minus car, loudness removed (dB)")
ax.set_title("What the model hears: a bus has a different\nspectrum shape from a car, not only more level")
fig.savefig(OUT / "fig_spectrum_bus_vs_car.png")
plt.close(fig)
