"""Step 2 - bus vs car from audio (poster result A).
Every method is trained on the front part of both recordings and scored once on the same test set.
Outputs: methods.csv (all methods), robustness.csv (chosen model under other checks), scores.csv (score of every vehicle),
         fig_resultA_methods.png (poster), fig_robustness.png (evidence), metrics.json"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import common as C

OUT = C.out_dir("step2_bus_vs_car")
plt = C.figure_style()
ev, X, LF = C.load_data()
ok, lab, ses, te, near = ev.ok.values, ev.label_acoustic.values, ev.session.values, ev.is_test.values, ev.near.values
car, bus = ok & (lab == "car"), ok & (lab == "bus")
bc, y, tr = car | bus, (lab == "bus").astype(int), ~te
panns = {v: C.load_panns(ev, v) for v in ("raw", "preprocessed")}
have_panns = all(z is not None for z in panns.values())
com = bc.copy()                                                   # vehicles every method can score
if have_panns:
    for z in panns.values():
        com &= np.isfinite(z[1]).all(1)
gtr, gall = ev.blk_train.values, ev.blk_all.values

# name -> (features or ready-made score, trained?, shown on the poster?)
methods = {"Spectral model (48 bands + 4 level features)": (X, True, True),
           "Spectrum shape only (48 bands)": (X[:, :48], True, False), "Level only (4 features)": (X[:, 48:], True, False)}
if have_panns:
    for v, z in panns.items():
        methods[f"PANNs, no training ({v} audio)"] = (z[0][:, z[2].index("Bus")], False, v == "raw")
        methods[f"PANNs + our classifier ({v} audio)"] = (z[1], True, v == "raw")
val, tst, rows = {}, {}, []
for name, (F, trained, _) in methods.items():
    F = np.nan_to_num(F)
    if trained:
        val[name] = C.oof_scores(F, y, gtr, com & tr)
        tst[name] = np.full(len(ev), np.nan)
        tst[name][com & te] = C.model(F.shape[1]).fit(F[com & tr], y[com & tr]).decision_function(F[com & te])
    else:
        val[name] = tst[name] = F
if have_panns:                                                    # ensemble = mean of the two standardised scores
    a, b = "Spectral model (48 bands + 4 level features)", "PANNs + our classifier (preprocessed audio)"
    zs = lambda n, s: (s - np.nanmean(val[n][com & tr])) / np.nanstd(val[n][com & tr])
    methods["Ensemble: spectral model and PANNs (preprocessed)"] = (None, True, False)
    val["Ensemble: spectral model and PANNs (preprocessed)"] = (zs(a, val[a]) + zs(b, val[b])) / 2
    tst["Ensemble: spectral model and PANNs (preprocessed)"] = (zs(a, tst[a]) + zs(b, tst[b])) / 2
thr, res = {}, {}
for name, (_, trained, poster) in methods.items():
    mtr, mte = com & tr, com & te
    thr[name] = C.balanced_threshold(y[mtr], val[name][mtr])
    t10 = np.percentile(val[name][mtr & car], 90)
    f = lambda t: f"{int((tst[name][mte & bus] >= t).sum())}/{int((mte & bus).sum())}, {int((tst[name][mte & car] >= t).sum())}/{int((mte & car).sum())}"
    res[name] = dict(val=C.auc_ci(y[mtr], val[name][mtr]), test=C.auc_ci(y[mte], tst[name][mte]))
    rows.append({"Method": name, "On the poster": "yes" if poster else "", "Trained on our data": "yes" if trained else "no",
                 "Validation AUC (training part)": C.fmt(res[name]["val"]), "Test AUC": C.fmt(res[name]["test"]),
                 "Buses found, cars flagged": f(thr[name]), "Same at 10% false alarms": f(t10)})
T = pd.DataFrame(rows)
single = [n for n, (F, trained, _) in methods.items() if trained and n not in ("Spectrum shape only (48 bands)", "Level only (4 features)")]
chosen = max(single, key=lambda n: res[n]["val"][0])              # best validation score; the test set plays no part
T.insert(1, "Chosen on validation", ["yes" if n == chosen else "" for n in T.Method])
T.to_csv(OUT / "methods.csv", index=False)
print(T.to_string(index=False))

# the chosen spectral model on every bus and car (also the few without PANNs outputs), and under other checks
M = C.model().fit(X[bc & tr], y[bc & tr])
s_te = np.full(len(ev), np.nan)
s_te[bc & te] = M.decision_function(X[bc & te])
pool = C.oof_scores(X, y, gall, bc)
checks = [("Test set (all buses and cars)", C.auc_ci(y[bc & te], s_te[bc & te]), int((bus & te).sum())),
          ("Both recordings, 10 time blocks", C.auc_ci(y[bc], pool[bc]), int(bus.sum()))]
for a, b in [("field1", "field2"), ("field2", "field1")]:
    s = C.model().fit(X[bc & (ses == a)], y[bc & (ses == a)]).decision_function(X[bc & (ses == b)])
    checks.append((f"Train {C.DAY[a]}, test {C.DAY[b]}", C.auc_ci(y[bc & (ses == b)], s), int((bus & (ses == b)).sum())))
for name, m in [("Test set, near lane", near), ("Test set, far lane", ~near)] + [(f"Test set, {C.DAY[s]}", ses == s) for s in C.SESSIONS]:
    checks.append((name, C.auc_ci(y[bc & te & m], s_te[bc & te & m]), int((bus & te & m).sum())))
pd.DataFrame([{"Check": c[0], "AUC, bus vs car": C.fmt(c[1]), "Buses": c[2]} for c in checks]).to_csv(OUT / "robustness.csv", index=False)
called = (tst[chosen] >= thr[chosen]) & com & te                 # called bus on the test set by the chosen model
pd.DataFrame({"event_uuid": ev.event_uuid, "session": ses, "label": lab, "test_set": te, "near_lane": near, "score_test": tst[chosen],
              "called_bus_test": np.where(com & te, called, np.nan), "score_pooled_cv": pool})[bc].to_csv(OUT / "scores.csv", index=False)
sp, pn, pc = "Spectral model (48 bands + 4 level features)", "PANNs, no training (raw audio)", "PANNs + our classifier (raw audio)"
C.save_json(dict(chosen=chosen, n_test_bus=int((com & te & bus).sum()), n_test_car=int((com & te & car).sum()),
                 n_train_bus=int((com & tr & bus).sum()), n_train_car=int((com & tr & car).sum()),
                 found=int((called & bus).sum()), flagged=int((called & car).sum()),
                 test={n: res[n]["test"] for n in res}, val={n: res[n]["val"] for n in res},
                 cross_12=checks[2][1], cross_21=checks[3][1], pooled=checks[1][1], near=checks[4][1], far=checks[5][1], have_panns=have_panns), OUT / "metrics.json")

# poster figure A: methods on one test set
show = [("Spectral model", sp)] + ([("PANNs, no training", pn), ("PANNs + our classifier", pc)] if have_panns else [])
fig, ax = plt.subplots(figsize=(9.2, 1.2 + 1.2 * len(show)))
for i, (short, name) in enumerate(show):
    a, yy, c = res[name]["test"], len(show) - 1 - i, C.BLUE if i == 0 else C.GREY
    ax.plot(a[1:], [yy, yy], color=c, lw=6, solid_capstyle="round")
    ax.plot(a[0], yy, "o", ms=20, color=c, mec="white", mew=1.5)
    ax.text(a[2] + 0.012, yy, f"{a[0]:.2f}", va="center", color=c, fontsize=22, fontweight="bold" if i == 0 else "normal")
ax.set_yticks(range(len(show))[::-1])
ax.set_yticklabels([s[0] for s in show])
ax.set_xlim(0.65, 1.0)
ax.set_xticks([0.7, 0.8, 0.9, 1.0])
ax.set_ylim(-0.6, len(show) - 0.4)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("AUC, bus vs car")
ax.set_title(f"On the continuous test set\n({int((com & te & bus).sum())} buses, {int((com & te & car).sum())} cars)")
fig.savefig(OUT / "fig_resultA_methods.png")
plt.close(fig)

# evidence figure: the chosen model under four checks
fig, ax = plt.subplots(figsize=(11, 5.6))
for i, (name, a, _) in enumerate(checks[:4]):
    yy = 3 - i
    ax.plot(a[1:], [yy, yy], color=C.BLUE, lw=6, solid_capstyle="round")
    ax.plot(a[0], yy, "o", ms=20, color=C.BLUE, mec="white", mew=1.5)
    ax.text(a[2] + 0.012, yy, f"{a[0]:.2f}", va="center", color=C.BLUE, fontsize=22)
ax.set_yticks(range(4)[::-1])
ax.set_yticklabels(["Test set", "Both days, time blocks", "Train day 1, test day 2", "Train day 2, test day 1"])
ax.set_xlim(0.65, 1.0)
ax.set_ylim(-0.6, 3.6)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("AUC, bus vs car")
ax.set_title("The spectral model holds across days")
fig.savefig(OUT / "fig_robustness.png")
plt.close(fig)
