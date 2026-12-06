"""Step 7 - audio-only streaming, no camera at run time (preliminary; next steps and demo).
The spectral model of step 2 (trained on 3 s clips of the training part) is slid through the test audio in 0.5 s steps.
A bus alarm is a peak of the bus score above a level chosen on the training audio, at most one per 4 s.
An alarm counts as right when a bus is in the camera's view at that moment (track enter to exit, 2 s margin).
Note: the test audio was looked at several times while this step was developed, so these numbers are preliminary.
Outputs: operating_points.csv (buses found against false alarms for five alarm levels), streaming.csv (three scoring rules at one level), alarms.csv, alarm_review.csv, fig_streaming_example.png, metrics.json"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import common as C

OUT = C.out_dir("step7_streaming")
plt = C.figure_style()
ev, X, LF = C.load_data()
ok, lab, ses, te = ev.ok.values, ev.label_acoustic.values, ev.session.values, ev.is_test.values
bc, y = ok & np.isin(lab, ["car", "bus"]), (lab == "bus").astype(int)
STEP = 50                                                         # frames between windows = 0.5 s
S = {}
for s in C.SESSIONS:                                              # sliding features of the whole recording, cached
    cache = OUT / f"sliding_{s}.npz"
    if not cache.exists():
        print(f"sliding features for {s} ...", flush=True)
        x, tt = C.load_audio(s)
        n = 1 + (len(x) - C.NFFT) // C.HOP
        M = np.vstack([C.mel_frames(x[a * C.HOP:(min(n, a + 20000) - 1) * C.HOP + C.NFFT]) for a in range(0, n, 20000)])
        starts = np.arange(0, len(M) - C.N_WIN, STEP)
        np.savez(cache, t=np.interp((starts + C.N_WIN / 2) * C.HOP, tt[:, 0], tt[:, 1]), X=np.array([C.features_from_mel(M[j:j + C.N_WIN]) for j in starts]))
    z = np.load(cache)
    S[s] = (z["t"], z["X"])
M_bus = C.model().fit(X[bc & ~te], y[bc & ~te])                   # the same spectral model as in step 2


def peaks(t, p, thr, dist=4.0):
    q = np.convolve(p, np.ones(3) / 3, "same")
    idx = sorted([i for i in range(1, len(q) - 1) if q[i] >= thr and q[i] >= q[i - 1] and q[i] > q[i + 1]], key=lambda i: -q[i])
    keep = []
    for i in idx:
        if all(abs(t[i] - t[j]) >= dist for j in keep):
            keep.append(i)
    return np.array(sorted(keep), int)


def alarms_for(test_part, thr):
    """One row per alarm, and one row per bus, for the training or the test audio."""
    A, B = [], []
    for s in C.SESSIONS:
        t, Xs = S[s]
        cut = ev.test_from[ses == s].iloc[0]
        m = (t >= cut) if test_part else (t < cut)
        tt_, sc = t[m], M_bus.decision_function(Xs[m])
        a = tt_[peaks(tt_, sc, thr)]
        b = ev[(ses == s) & ~ev.excluded.values & (lab == "bus") & (ev.tp >= tt_.min()) & (ev.tp <= tt_.max())]
        for x in a:
            A.append(dict(session=s, t=x, crossing=bool(len(b) and np.abs(b.tp.values - x).min() <= 2),
                          in_view=bool(((x >= b.view_from.values - 2) & (x <= b.view_to.values + 2)).any())))
        for r in b.itertuples():
            B.append(dict(session=s, crossing=bool(len(a) and np.abs(a - r.tp).min() <= 2), in_view=bool(((a >= r.view_from - 2) & (a <= r.view_to + 2)).any())))
    return pd.DataFrame(A), pd.DataFrame(B)


train_scores = np.concatenate([M_bus.decision_function(S[s][1][S[s][0] < ev.test_from[ses == s].iloc[0]]) for s in C.SESSIONS])
minutes = sum((ev.t_end[ses == s].iloc[0] - ev.test_from[ses == s].iloc[0]) / 60 for s in C.SESSIONS)
best, curve = None, []
for q in (85, 90, 93, 95, 97):                                    # alarm levels = percentiles of the bus score on the training audio
    thr = np.percentile(train_scores, q)
    A, B = alarms_for(False, thr)
    f1 = 2 * B.in_view.sum() / (len(B) + len(A)) if len(A) else 0
    if best is None or f1 > best[0]:
        best = (f1, thr, q)
    At, Bt = alarms_for(True, thr)
    curve.append({"Alarm level (percentile of training scores)": q, "Training audio: F1 of alarms": f"{f1:.2f}",
                  "Test audio: buses with an alarm while in view": f"{int(Bt.in_view.sum())} of {len(Bt)}", "Alarms": len(At),
                  "Alarms with no bus in view": int((~At.in_view).sum()), "False alarms per minute": f"{(~At.in_view).sum() / minutes:.2f}"})
pd.DataFrame(curve).to_csv(OUT / "operating_points.csv", index=False)
thr = best[1]                                                     # level with the best F1 on the training audio; the F1 is nearly flat, see operating_points.csv
A, B = alarms_for(True, thr)
rev = pd.read_csv(C.ROOT / "labels" / "alarm_review.csv")
day = {"field1": "2026-11-24", "field2": "2026-12-01"}
rev["t"] = [pd.Timestamp(f"{day[r.session]} {r.local_time}", tz="America/New_York").timestamp() for r in rev.itertuples()]
A["reviewed"] = ""
for i, r in A.iterrows():                                         # hand-checked moments that coincide with an alarm of this run
    k = rev[(rev.session == r.session) & (np.abs(rev.t - r.t) <= 3)]
    if len(k):
        A.loc[i, "reviewed"] = "bus present" if (k.bus_present == "yes").any() else "no bus: " + k.seen_in_video.iloc[0]
A["with_review"] = A.in_view | (A.reviewed == "bus present")
rows = []
for name, hit, okc in [("Line crossing: alarm within 2 s of the bus crossing the count line", B.crossing, A.crossing),
                       ("In view: alarm while the camera tracks the bus (2 s margin)", B.in_view, A.in_view),
                       ("In view, plus hand-checked alarms where the video shows a bus the camera did not log then", B.in_view, A.with_review)]:
    rows.append({"Scoring rule": name, "Buses with an alarm": f"{int(hit.sum())} of {len(B)}", "Alarms": len(A), "Alarms with a bus": int(okc.sum()),
                 "Alarms without a bus": int((~okc).sum()), "False alarms per minute": f"{(~okc).sum() / minutes:.2f}"})
pd.DataFrame(rows).to_csv(OUT / "streaming.csv", index=False)
A.assign(local_time=[pd.Timestamp(t, unit="s", tz="UTC").tz_convert("America/New_York").strftime("%H:%M:%S") for t in A.t]).to_csv(OUT / "alarms.csv", index=False)
rev.drop(columns="t").to_csv(OUT / "alarm_review.csv", index=False)

# per vehicle without exact alignment: best window within 1.5 s of the crossing
ev_s = np.full(len(ev), np.nan)
for s in C.SESSIONS:
    t, sc = S[s][0], M_bus.decision_function(S[s][1])
    for i in np.where(bc & te & (ses == s))[0]:
        w = np.abs(t - ev.tp.values[i]) <= 1.5
        if w.any():
            ev_s[i] = sc[w].max()
k = bc & te & np.isfinite(ev_s)
per_vehicle = C.auc_ci(y[k], ev_s[k])
C.save_json(dict(minutes=minutes, per_vehicle_auc=per_vehicle, found_range=f"{curve[-1]['Test audio: buses with an alarm while in view'].split(' ')[0]} to {curve[1]['Test audio: buses with an alarm while in view']}",
                 fa_range=f"{curve[-1]['False alarms per minute']} to {curve[1]['False alarms per minute']}", in_view=rows[1], crossing=rows[0], with_review=rows[2], threshold_percentile=best[2],
                 reviewed_total=len(rev), reviewed_bus=int((rev.bus_present == "yes").sum())), OUT / "metrics.json")
print(pd.DataFrame(curve).to_string(index=False))
print(pd.DataFrame(rows).to_string(index=False))
print("per vehicle, no exact alignment: AUC", C.fmt(per_vehicle))

# example stretch (the one used for the day-2 demo clip): bus score over 75 s
s, t0, LEN = "field2", pd.Timestamp("2026-12-01 17:56:55", tz="America/New_York").timestamp(), 75
t, Xs = S[s]
m = (t >= t0 - 2) & (t <= t0 + LEN + 2)
sc = np.convolve(M_bus.decision_function(Xs[m]), np.ones(3) / 3, "same")
b = ev[(ses == s) & ~ev.excluded.values & (lab == "bus") & (ev.view_to > t0) & (ev.view_from < t0 + LEN)]
c = ev[(ses == s) & ~ev.excluded.values & (lab != "bus") & (ev.tp > t0) & (ev.tp < t0 + LEN)]
fig, (ax, ax2) = plt.subplots(2, 1, figsize=(13.33, 6), sharex=True, gridspec_kw=dict(height_ratios=[4, 1]))
ax.plot(t[m] - t0, sc, color=C.ORANGE, lw=3)
ax.axhline(thr, color="#333333", lw=1.5, ls=(0, (4, 3)))
ax.text(LEN, thr, " alarm level", va="center", fontsize=18)
for x in A[(A.session == s) & (A.t >= t0) & (A.t <= t0 + LEN)].t:
    ax.plot(x - t0, sc.max() * 1.08, "v", color=C.ORANGE, ms=14, clip_on=False)
ax.set_ylabel("Bus score\n(microphone only)")
ax.set_title("Audio-only streaming on the test set: bus alarms (triangles)\nagainst buses seen in the video (blue)")
for r in b.itertuples():
    w = max(r.view_to - r.view_from, 1.5)
    ax2.barh(0.7, w, left=(r.view_from + r.view_to) / 2 - w / 2 - t0, height=0.5, color=C.BLUE)
ax2.vlines(c.tp - t0, 0, 0.4, color="#555555", lw=2)
ax2.set_ylim(-0.05, 1)
ax2.set_yticks([0.2, 0.7])
ax2.set_yticklabels(["other", "bus"])
ax2.set_xlim(0, LEN)
ax2.set_xlabel("Seconds (day 2 test set, from 17:56:55)")
fig.savefig(OUT / "fig_streaming_example.png")
plt.close(fig)
