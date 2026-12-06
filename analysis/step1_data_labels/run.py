"""Step 1 - data, labels and features.
Computes the 52 audio features of every labelled vehicle (cached in out/features_*.npz), then writes the data-set table,
the train/test split and the check of the camera labels against the reviewed video labels.
Outputs: data.csv, split.csv, label_audit.csv, metrics.json"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import common as C

OUT = C.out_dir("step1_data_labels")
ev = C.load_events()
for s in C.SESSIONS:                                             # features, once per recording
    k = np.where(ev.session.values == s)[0]
    cache = OUT / f"features_{s}.npz"
    if cache.exists() and list(np.load(cache)["event_uuid"]) == [str(u) for u in ev.event_uuid.values[k]]:
        continue
    print(f"computing features for {s} ({len(k)} events) ...", flush=True)
    x, _ = C.load_audio(s)
    X, LF = np.full((len(k), 52), np.nan), np.full(len(k), np.nan)
    for j, i in enumerate(k):
        try:                                                     # an event at the very edge of the recording has no full window
            X[j], LF[j] = C.clip_features(x, int(ev["sample"].values[i])), C.low_frequency_feature(x, int(ev["sample"].values[i]))
        except (ValueError, IndexError):
            pass
    np.savez(cache, event_uuid=np.array([str(u) for u in ev.event_uuid.values[k]]), X=X, LF=LF)

ev, X, LF = C.load_data()
ok, lab, ses, te = ev.ok.values, ev.label_acoustic.values, ev.session.values, ev.is_test.values
n = lambda m: int((ok & m).sum())
rows, split = [], []
for s in list(C.SESSIONS) + ["both"]:
    m = (ses == s) if s != "both" else np.ones(len(ev), bool)
    mins = sum((ev.t_end[ses == q].iloc[0] - ev.t_start[ses == q].iloc[0]) / 60 for q in C.SESSIONS if s in (q, "both"))
    rows.append({"Recording": C.DAY.get(s, "both"), "Minutes": f"{mins:.0f}", "Cars": n(m & (lab == "car")), "Buses": n(m & (lab == "bus")),
                 "Trucks": n(m & (lab == "truck"))})
    tm = sum((ev.t_end[ses == q].iloc[0] - ev.test_from[ses == q].iloc[0]) / 60 for q in C.SESSIONS if s in (q, "both"))
    split.append({"Recording": C.DAY.get(s, "both"), "Training minutes": f"{mins - tm:.1f}", "Test minutes": f"{tm:.1f}",
                  "Training cars / buses / trucks": f"{n(m & ~te & (lab == 'car'))} / {n(m & ~te & (lab == 'bus'))} / {n(m & ~te & (lab == 'truck'))}",
                  "Test cars / buses / trucks": f"{n(m & te & (lab == 'car'))} / {n(m & te & (lab == 'bus'))} / {n(m & te & (lab == 'truck'))}"})
pd.DataFrame(rows).to_csv(OUT / "data.csv", index=False)
pd.DataFrame(split).to_csv(OUT / "split.csv", index=False)

cam, added = ev.vehicle_class.astype(str).values, ev.added.values.astype(bool)
c = lambda camera, video: n(~added & (cam == camera) & np.isin(lab, video))
audit = [("Camera said car, video shows a bus", c("car", ["bus"])), ("Camera said car, video shows a truck", c("car", ["truck"])),
         ("Buses the camera did not log at all (added from video)", n(added & (lab == "bus"))),
         ("Camera said truck, video shows a bus", c("truck", ["bus"])),
         ("Camera said truck, video shows a car, SUV, pickup or van", c("truck", ["car"])),
         ("Camera said truck, video shows a truck", c("truck", ["truck"])), ("Camera said bus, video shows a bus", c("bus", ["bus"]))]
pd.DataFrame(audit, columns=["Label check against video", "Events"]).to_csv(OUT / "label_audit.csv", index=False)
C.save_json(dict(minutes=rows[-1]["Minutes"], cars=rows[-1]["Cars"], buses=rows[-1]["Buses"], trucks=rows[-1]["Trucks"],
                 vehicles=rows[-1]["Cars"] + rows[-1]["Buses"] + rows[-1]["Trucks"],
                 wrong_class=audit[0][1] + audit[1][1], buses_not_logged=audit[2][1], camera_truck_total=audit[3][1] + audit[4][1] + audit[5][1], camera_truck_true=audit[5][1],
                 split={r["Recording"]: r for r in split}), OUT / "metrics.json")
print(pd.DataFrame(rows).to_string(index=False))
print(pd.DataFrame(split).to_string(index=False))
