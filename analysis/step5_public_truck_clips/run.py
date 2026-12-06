"""Step 5 - do public truck recordings fill the truck gap? (limits; skipped when the public clips are missing)
28 truck clips and 28 car clips from IDMT-Traffic (20 for training, 8 for the test set, from different original recordings)
are equalised so that public cars match the average spectrum of our cars, then (a) mixed into vehicle-free moments of our
audio, (b) the same but each lowered by a random 5-10 dB, (c) used on their own. The public cars are the control: same
processing, label car. A model that learned "truck" must not call them truck.
Outputs: public_truck_clips.csv, confusion_*.csv, mixed_in_clips.csv, mixed_examples/*.wav, metrics.json"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.metrics import confusion_matrix
import common as C

OUT = C.out_dir("step5_public_truck_clips")
clips = sorted(C.IDMT_DIR.glob("*.flac")) if C.IDMT_DIR.exists() else []
if len(clips) < 100 or not C.can_read_clips():
    why = f"no public clips in {C.IDMT_DIR}" if len(clips) < 100 else "cannot read flac files - run  pip install soundfile"
    print("step 5 skipped:", why)
    C.save_json(dict(skipped=why), OUT / "metrics.json")
    sys.exit(0)
ev, X, LF = C.load_data()
ok, lab, ses, te = ev.ok.values, ev.label_acoustic.values, ev.session.values, ev.is_test.values
tr, car, SR = ~te, ok & (lab == "car"), C.SR
audio = {s: C.load_audio(s) for s in C.SESSIONS}
parts = [f.stem.split("_") for f in clips]
I = pd.DataFrame({"file": clips, "rec": [p[0] for p in parts], "speed": [p[2] for p in parts], "veh": [p[6][0] for p in parts]})
TEST_REC, FILL_REC = "2019-10-23-08-35", "2019-11-18-15-45"       # test clips come from a recording not used for training


def pick(veh):
    t = I[(I.veh == veh) & (I.rec == TEST_REC)].sample(8, random_state=1)
    a = I[(I.veh == veh) & (I.speed == "30Kmh") & (I.rec != TEST_REC)]
    a = a.sample(min(15, len(a)), random_state=1)
    b = I[(I.veh == veh) & (I.rec == FILL_REC)].sample(20 - len(a), random_state=1)
    return [pd.concat([a, b]).assign(part="train"), t.assign(part="test")]


def absspec(x, c):                                                # mel power of the loudest 0.3 s around sample c
    M = C.mel_frames(x[max(0, c - int(1.5 * SR)):max(0, c - int(1.5 * SR)) + 3 * SR])
    k = int(np.argmax(M.sum(1)))
    return M[max(0, k - 15):k + 16].mean(0)


sel = pd.concat(pick("T") + pick("C")).reset_index(drop=True)
g = np.random.default_rng(20261203)


def gaps(s, lo, hi, n, taken):                                    # moments with no labelled vehicle within 3 s
    e, out = ev.tp.values[ses == s], []
    for _ in range(20000):
        if len(out) == n:
            break
        t = g.uniform(lo, hi)
        if np.abs(e - t).min() >= 3 and all(abs(t - u) >= 5 for u in taken + out):
            out.append(t)
    return out


span = {s: (ev.t_start[ses == s].iloc[0] + 5, ev.test_from[ses == s].iloc[0], ev.t_end[ses == s].iloc[0] - 5) for s in C.SESSIONS}
# calibration from cars only, training material only
ours = np.mean([absspec(audio[ses[i]][0], int(ev["sample"].values[i])) for i in np.where(car & tr)[0][::2]], 0)
bg = np.mean([absspec(audio[s][0], int(C.time_to_sample(t, audio[s][1]))) for s in C.SESSIONS for t in gaps(s, span[s][0], span[s][1], 40, [])], 0)
theirs = {spd: np.mean([absspec(C.read_clip(f), SR) for f in I[(I.veh == "C") & (I.speed == spd) & (I.rec != TEST_REC) & ~I.file.isin(sel.file)].sample(100, random_state=0).file], 0)
          for spd in ("30Kmh", "50Kmh")}
gain_mix = {spd: 10 * np.log10(np.maximum(ours - bg, 0.1 * ours) / theirs[spd]) for spd in theirs}   # clip + our background = our car
gain_alone = {spd: 10 * np.log10(ours / theirs[spd]) for spd in theirs}                                # clip alone = our car


def process(f, gain):
    y = C.read_clip(f)
    y = np.fft.irfft(np.fft.rfft(y) * 10 ** (np.interp(np.fft.rfftfreq(len(y), 1 / SR), C.BAND_HZ, gain) / 20), len(y))
    n = int(0.15 * SR)
    w = np.ones(len(y))
    w[:n], w[-n:] = np.linspace(0, 1, n), np.linspace(1, 0, n)
    return y * w


rows, taken = [], {s: [] for s in C.SESSIONS}
for part, alloc in [("train", {"field1": 5, "field2": 15}), ("test", {"field1": 3, "field2": 5})]:
    for veh in ("T", "C"):
        cl = sel[(sel.veh == veh) & (sel.part == part)].sample(frac=1, random_state=3).reset_index(drop=True)
        j = 0
        for s, n in alloc.items():
            lo, hi = (span[s][0], span[s][1] - 5) if part == "train" else (span[s][1] + 5, span[s][2])
            ts = gaps(s, lo, hi, n, taken[s])
            assert len(ts) == n, "not enough vehicle-free moments"
            taken[s] += ts
            for t in ts:
                rows.append(dict(session=s, part=part, vehicle="truck" if veh == "T" else "car", t=t, file=cl.file[j], speed=cl.speed[j], recording=cl.rec[j]))
                j += 1
inj = pd.DataFrame(rows)
inj["lowered_db"] = np.random.default_rng(77).uniform(5, 10, len(inj))
segs = []
for r in inj.itertuples():
    x, tt = audio[r.session]
    y = process(r.file, gain_mix[r.speed])
    a = int(C.time_to_sample(r.t, tt)) - len(y) // 2
    segs.append((x[a - 3 * SR:a + len(y) + 3 * SR].astype(np.float64), y))
(OUT / "mixed_examples").mkdir(exist_ok=True)
from scipy.io import wavfile
real = ok
gtr = ev.blk_train.values
res, K = [], {}
for setting, mode in [("mixed in, level matched to our cars", "mix"), ("mixed in, each clip lowered by a random 5-10 dB", "low"), ("clips alone, equalised to our cars", "alone")]:
    FI, shown = [], {"truck": 0, "car": 0}
    for (base, y), r in zip(segs, inj.itertuples()):
        if mode == "alone":
            ya = process(r.file, gain_alone[r.speed])
            FI.append(C.clip_features(ya, len(ya) // 2))
            continue
        att = r.lowered_db if mode == "low" else 0.0
        seg = base.copy()
        seg[3 * SR:3 * SR + len(y)] += y * 10 ** (-att / 20)
        FI.append(C.clip_features(seg, 3 * SR + len(y) // 2))
        if r.part == "train" and shown[r.vehicle] < 2:            # listening examples, scaled to the same background level
            shown[r.vehicle] += 1
            k = 0.05 / np.sqrt((base[:3 * SR] ** 2).mean())
            tag = "matched" if mode == "mix" else f"lowered_{att:.0f}dB"
            wavfile.write(OUT / "mixed_examples" / f"{r.vehicle}_{shown[r.vehicle]}_{tag}.wav", SR, (np.clip(seg * k, -1, 1) * 32767).astype(np.int16))
    XX = np.vstack([X[real], np.array(FI)])
    y3 = np.r_[[C.CLASSES.index(l) for l in lab[real]], [C.CLASSES.index(v) for v in inj.vehicle]]
    tes = np.r_[te[real], (inj.part == "test").values]
    src = np.r_[np.repeat("field", real.sum()), np.repeat("public", len(inj))]
    gg = np.r_[gtr[real], np.arange(len(inj)) % 8]                 # public training clips are spread over the validation blocks
    Pv = np.zeros((len(y3), 3))
    for b in np.unique(gg[~tes]):
        a_, c_ = ~tes & (gg != b), ~tes & (gg == b)
        Pv[c_] = C.model().fit(XX[a_], y3[a_]).predict_proba(XX[c_])
    Pt = C.model().fit(XX[~tes], y3[~tes]).predict_proba(XX)
    for part, m, P in [("validation (training part)", ~tes, Pv), ("test set", tes, Pt)]:
        pred, t_, c_ = P.argmax(1), y3 == 2, y3 == 0
        cnt = lambda a: f"{int((pred[m & a] == 2).sum())} of {int((m & a).sum())}"
        ctl = m & (t_ | (c_ & (src == "public")))
        row = {"Setting": setting, "Part": part, "Public trucks found": cnt(t_ & (src == "public")), "Field trucks found": cnt(t_ & (src == "field")),
               "Public cars called truck (control)": cnt(c_ & (src == "public")), "Field cars called truck": cnt(c_ & (src == "field")),
               "Buses called truck": cnt(y3 == 1), "AUC truck vs all others": C.fmt(C.auc_ci(t_[m], P[m, 2])),
               "AUC truck vs public cars (control)": C.fmt(C.auc_ci(t_[ctl], P[ctl, 2])),
               "AUC bus vs car": C.fmt(C.auc_ci((y3 == 1)[m & (y3 < 2)], P[m & (y3 < 2), 1]))}
        res.append(row)
        if part == "test set":
            K[mode] = row
            pd.DataFrame(confusion_matrix(y3[m], pred[m], labels=[0, 1, 2]), index=["true " + c for c in C.CLASSES],
                         columns=["called " + c for c in C.CLASSES]).reset_index(names="").to_csv(OUT / f"confusion_{mode}.csv", index=False)
pd.DataFrame(res).to_csv(OUT / "public_truck_clips.csv", index=False)
inj.assign(file=inj.file.map(lambda f: Path(f).name)).to_csv(OUT / "mixed_in_clips.csv", index=False)
C.save_json(dict(test=K), OUT / "metrics.json")
print(pd.DataFrame(res).to_string(index=False))
