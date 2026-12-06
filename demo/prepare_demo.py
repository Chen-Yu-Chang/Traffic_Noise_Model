"""Prepare the bus-vs-car demo: train the model and cut quiz clips from the test set.

Run it where the teammate's analysis folder (analysis_v2, with common.py) and the field audio are:

    python demo/prepare_demo.py --analysis path/to/analysis_v2

What it does
  1. Loads the reviewed labels and cached features exactly like the analysis (common.load_data).
  2. Trains the "spectrum shape only" model (48 bands -> StandardScaler -> PCA(16) -> logistic regression,
     test AUC 0.86 in step 2) on the TRAINING part only, and picks the bus/car threshold on the training part.
     Shape only, because it ignores loudness: the speaker volume in the classroom does not matter.
  3. Saves it as demo/bus_model.json (plain numbers, so the Jetson needs only numpy).
  4. Cuts 10 s clips centred on buses and cars from the TEST part (never seen in training),
     preferring vehicles with no other vehicle within +-4 s, and writes demo/clips/quiz_XX.wav + answers.json.

--model-only skips step 4 (no audio needed; the split then comes from step2_bus_vs_car/out/scores.csv).
"""
import argparse
import json
import sys
import wave
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features as Fz  # noqa: E402

SESSIONS = ("field1", "field2")


def import_common(analysis):
    sys.path.insert(0, str(Path(analysis).resolve()))
    import common
    return common


def load_without_audio(C):
    """Labels + cached features + the test split recorded by step 2 (no WAV files needed)."""
    ev = []
    X = []
    for s in SESSIONS:
        v = pd.read_csv(C.ROOT / "labels" / s / "vehicle_events_reviewed.csv")
        v["session"] = s
        z = np.load(C.ROOT / "step1_data_labels" / "out" / f"features_{s}.npz", allow_pickle=False)
        assert list(z["event_uuid"]) == [str(u) for u in v.event_uuid], f"features cache does not match labels ({s})"
        ev.append(v)
        X.append(z["X"])
    ev = pd.concat(ev, ignore_index=True)
    X = np.vstack(X)
    ev["tp"] = C._unix(ev.t_pass)
    ev["excluded"] = C._flag(ev.exclude)
    ev["ok"] = ~ev.excluded & ev.label_acoustic.isin(C.CLASSES) & np.isfinite(X).all(1)
    sc = pd.read_csv(C.ROOT / "step2_bus_vs_car" / "out" / "scores.csv")
    test = dict(zip(sc.event_uuid, sc.test_set.astype(str).str.lower().eq("true")))
    ev["is_test"] = [bool(test.get(u, False)) for u in ev.event_uuid]
    ev["blk_train"] = -1
    for i, s in enumerate(SESSIONS):                       # 4 time blocks per recording inside the training part
        k = np.where(ev.ok.values & (ev.session.values == s) & ~ev.is_test.values)[0]
        r = np.argsort(np.argsort(ev.tp.values[k]))
        ev.loc[k, "blk_train"] = i * 4 + np.minimum(r * 4 // len(k), 3)
    return ev, X


def export_model(pipe, n, thr, extra):
    sc, last = pipe.steps[0][1], pipe.steps[-1][1]
    pca = pipe.steps[1][1] if len(pipe.steps) == 3 else None
    return dict(n_features=n, scaler_mean=sc.mean_.tolist(), scaler_scale=sc.scale_.tolist(),
                pca_mean=pca.mean_.tolist() if pca is not None else None,
                pca_components=pca.components_.tolist() if pca is not None else None,
                coef=last.coef_[0].tolist(), intercept=float(last.intercept_[0]), threshold=thr, **extra)


def write_wav16(path, x):
    x = np.asarray(x, float)
    peak = np.abs(x).max() or 1.0
    y = np.round(x / peak * 10 ** (-1 / 20) * 32767).astype("<i2")      # peak at -1 dBFS for playback
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(Fz.SR)
        w.writeframes(y.tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", required=True, help="teammate's analysis folder (the one with common.py)")
    ap.add_argument("--out", default=str(HERE), help="where bus_model.json and clips/ go (default: this folder)")
    ap.add_argument("--features", choices=["shape", "full"], default="shape",
                    help="shape = 48 bands, ignores loudness (default, best for a speaker demo); full = 48 + 4 level features")
    ap.add_argument("--n-bus", type=int, default=5)
    ap.add_argument("--n-car", type=int, default=5)
    ap.add_argument("--clip-seconds", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--car-false-alarm", type=float, default=None,
                    help="optional stricter threshold: allow this share of TRAINING cars to be called bus, e.g. 0.15 "
                         "(default: the balanced threshold of the analysis)")
    ap.add_argument("--model-only", action="store_true", help="only train + export the model (no audio needed)")
    a = ap.parse_args()

    C = import_common(a.analysis)
    from sklearn.metrics import roc_auc_score
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.model_only:
        ev, X = load_without_audio(C)
        exact = False
    else:
        ev, X, _ = C.load_data()
        exact = True
    lab, te, ok = ev.label_acoustic.values, ev.is_test.values.astype(bool), ev.ok.values.astype(bool)
    bc = ok & np.isin(lab, ["car", "bus"])
    y = (lab == "bus").astype(int)
    tr = bc & ~te
    n = 48 if a.features == "shape" else 52
    F = X[:, :n]

    # threshold on the training part only (out-of-fold scores over time blocks), like step 2
    oof = C.oof_scores(F, y, ev.blk_train.values, tr)
    thr = C.balanced_threshold(y[tr], oof[tr])
    if a.car_false_alarm is not None:
        thr = float(np.percentile(oof[tr & (y == 0)], 100 * (1 - a.car_false_alarm)))
    pipe = C.model(n).fit(F[tr], y[tr])
    s_te = pipe.decision_function(F[bc & te])
    auc = float(roc_auc_score(y[bc & te], s_te))
    found = int((s_te[y[bc & te] == 1] >= thr).sum())
    flagged = int((s_te[y[bc & te] == 0] >= thr).sum())
    info = dict(name="bus vs car, " + ("spectrum shape only (48 bands)" if n == 48 else "48 bands + 4 level features"),
                trained_on=f"{int(tr.sum())} training vehicles ({int(y[tr].sum())} buses)",
                test_auc=round(auc, 3), test_buses_found=f"{found} of {int(y[bc & te].sum())}",
                test_cars_flagged=f"{flagged} of {int((bc & te).sum() - y[bc & te].sum())}",
                exact_split=exact)
    model = export_model(pipe, n, thr, info)
    (out / "bus_model.json").write_text(json.dumps(model, indent=1))

    bm = Fz.BusModel(out / "bus_model.json")                     # check the numpy copy against sklearn
    k = np.where(bc)[0][:50]
    diff = max(abs(bm.score(X[i]) - pipe.decision_function(F[i:i + 1])[0]) for i in k)
    assert diff < 1e-6, f"exported model differs from sklearn by {diff}"
    print(f"Model saved: {out / 'bus_model.json'}")
    print(f"  {info['name']}; trained on {info['trained_on']}")
    print(f"  test set: AUC {auc:.3f}, buses found {info['test_buses_found']}, cars flagged {info['test_cars_flagged']}")
    if not exact:
        print("  (split taken from step2 scores.csv; run without --model-only where the audio is for the exact one)")
    if a.model_only:
        return

    # ------------------------------------------------ quiz clips from the test part
    motor = ~ev.excluded.values & np.isin(lab, C.CLASSES)
    iso = np.zeros(len(ev), bool)
    for i in np.where(bc & te)[0]:
        same = (ev.session.values == ev.session.values[i]) & motor
        d = np.abs(ev.tp.values[same] - ev.tp.values[i])
        iso[i] = (d <= 4).sum() == 1                               # only itself within +-4 s
    rng = np.random.default_rng(a.seed)
    picks = []
    for cls, nwant in (("bus", a.n_bus), ("car", a.n_car)):
        cand = np.where(bc & te & (lab == cls) & iso)[0]
        if len(cand) < nwant:                                       # not enough clean ones: allow neighbours
            extra = np.setdiff1d(np.where(bc & te & (lab == cls))[0], cand)
            cand = np.r_[cand, rng.permutation(extra)[:nwant - len(cand)]]
        picks += list(rng.choice(cand, size=min(nwant, len(cand)), replace=False))
    picks = list(rng.permutation(picks))

    clip_dir = out / "clips"
    clip_dir.mkdir(exist_ok=True)
    for old in clip_dir.glob("quiz_*.wav"):
        old.unlink()
    half = int(a.clip_seconds / 2 * Fz.SR)
    audio = {}
    answers = []
    for j, i in enumerate(picks, 1):
        s = ev.session.values[i]
        if s not in audio:
            print(f"loading audio of {s} ...", flush=True)
            audio[s] = C.load_audio(s)[0]
        x = audio[s]
        c = int(ev["sample"].values[i])
        seg = x[max(0, c - half):c + half].astype(np.float64)
        name = f"quiz_{j:02d}.wav"
        write_wav16(clip_dir / name, seg)
        sc = bm.score(Fz.centre_features(seg, len(seg) / Fz.SR / 2))
        answers.append(dict(file=name, label=lab[i], session=s, t_pass=str(ev.t_pass.values[i]),
                            event_uuid=str(ev.event_uuid.values[i]), isolated=bool(iso[i]),
                            speed_kmh=None if pd.isna(ev.speed_kmh.values[i]) else float(ev.speed_kmh.values[i]),
                            direction=str(ev.direction.values[i]),
                            model_centre="BUS" if sc >= bm.thr else "CAR", model_centre_prob=round(bm.prob(sc), 3)))
    (clip_dir / "answers.json").write_text(json.dumps(dict(model=info, clips=answers), indent=1))
    right = sum(c["model_centre"].lower() == c["label"] for c in answers)
    print(f"\n{len(answers)} quiz clips in {clip_dir}  (model right on {right} of {len(answers)} at the pass)")
    for c in answers:
        mark = "ok " if c["model_centre"].lower() == c["label"] else "MISS"
        print(f"  {c['file']}  camera: {c['label']:<4}  model: {c['model_centre']:<4} ({c['model_centre_prob']:.0%})  {mark}"
              f"  {'' if c['isolated'] else '(another vehicle nearby)'}")


if __name__ == "__main__":
    main()
