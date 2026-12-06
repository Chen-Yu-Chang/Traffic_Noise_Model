"""Bus-vs-car demo: the sound features, the trained model and the live detector.

Only numpy is needed, so this runs on the Jetson and on a laptop.
The feature code is copied line for line from the analysis (analysis_v2/common.py:
_mel_fb, mel_frames, features_from_mel), so the demo sees exactly what the model was trained on.
"""
import json
from pathlib import Path

import numpy as np

SR, NFFT, HOP = 16000, 1024, 160
WIN_S = 3.0                                   # the model looks at 3 s of audio
N_WIN = 1 + (3 * SR - NFFT) // HOP            # frames in a 3 s window (294)


# ---------------------------------------------------------------- features (same as analysis_v2/common.py)
def _mel_fb(n_mels=48, fmin=50, fmax=8000):
    hz2m = lambda f: 2595 * np.log10(1 + f / 700)
    m2hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = m2hz(np.linspace(hz2m(fmin), hz2m(fmax), n_mels + 2))
    fr = np.fft.rfftfreq(NFFT, 1 / SR)
    W = np.zeros((n_mels, len(fr)))
    for i in range(n_mels):
        l, c, r = pts[i:i + 3]
        W[i] = np.clip(np.minimum((fr - l) / (c - l), (r - fr) / (r - c)), 0, None)
    return W / W.sum(1, keepdims=True), pts[1:-1]


W_MEL, BAND_HZ = _mel_fb()
WIN = np.hanning(NFFT)


def mel_frames(seg):
    """Mel power of every frame of an audio segment, shape (frames, 48)."""
    n = 1 + (len(seg) - NFFT) // HOP
    fr = np.lib.stride_tricks.sliding_window_view(seg.astype(np.float64), NFFT)[::HOP][:n] * WIN
    return (np.abs(np.fft.rfft(fr, axis=1)) ** 2) @ W_MEL.T


def features_from_mel(M):
    """52 features from the mel frames of one 3 s window.
    48 spectrum-shape values: the loudest 0.3 s in dB with the mean over the bands removed (no loudness left);
    4 level values: peak level, peak minus median, seconds within 6 dB of the peak, level at the centre minus median."""
    e = 10 * np.log10(M.sum(1) + 1e-12)
    k, n = int(np.argmax(e)), len(e)
    spec = 10 * np.log10(M[max(0, k - 15):k + 16].mean(0) + 1e-12)
    return np.r_[spec - spec.mean(), e.max(), e.max() - np.median(e), (e > e.max() - 6).mean() * 3,
                 e[n // 2 - 15:n // 2 + 16].mean() - np.median(e)]


# ---------------------------------------------------------------- model (numpy copy of the sklearn pipeline)
class BusModel:
    """StandardScaler -> PCA(16) -> logistic regression, exported to JSON by prepare_demo.py."""

    def __init__(self, path):
        d = json.loads(Path(path).read_text())
        self.info = d
        self.n = int(d["n_features"])
        self.mu, self.sd = np.array(d["scaler_mean"]), np.array(d["scaler_scale"])
        self.pca_mean = np.array(d["pca_mean"]) if d.get("pca_components") else None
        self.comps = np.array(d["pca_components"]) if d.get("pca_components") else None
        self.w, self.b = np.array(d["coef"]), float(d["intercept"])
        self.thr = float(d["threshold"])

    def score(self, f52):
        """Decision score (same as sklearn decision_function) from the 52 features."""
        x = (np.asarray(f52, float)[:self.n] - self.mu) / self.sd
        if self.comps is not None:
            x = (x - self.pca_mean) @ self.comps.T
        return float(x @ self.w + self.b)

    def prob(self, score):
        """0..1 'bus score' for display: 0.5 = exactly at the decision threshold."""
        return float(1 / (1 + np.exp(-(score - self.thr))))


def centre_features(x, centre_s):
    """52 features of the 3 s centred on centre_s - exactly how the training clips were cut."""
    a = max(0, int(round((centre_s - 1.5) * SR)))
    return features_from_mel(mel_frames(np.asarray(x[a:a + 3 * SR], float)))


# ---------------------------------------------------------------- live detector
class Detector:
    """Gets the newest 3 s of audio every 0.5 s and decides 'vehicle passing?' and 'bus or car?'.

    - A vehicle is passing when the loudest moment of the window stands out from its median
      by at least gate_db (the same 'peak minus median' feature the model uses).
    - The verdict for one pass uses the window whose loudest moment is closest to its centre,
      i.e. 3 s centred on the pass - exactly how the training clips were cut.
    """

    def __init__(self, model, gate_db=6.0, min_level_dbfs=-75.0, hold_s=6.0):
        self.m, self.gate_db, self.min_level, self.hold_s = model, gate_db, min_level_dbfs, hold_s
        self.event = None
        self.last = None                      # last finished verdict
        self.recent = []                      # last scores, for a little smoothing

    def step(self, t, window):
        """t = time (s) of the window's end; window = float audio, full scale 1.0, >= 3 s long."""
        x = np.asarray(window[-int(WIN_S * SR):], float)
        M = mel_frames(x)
        f = features_from_mel(M)
        e = 10 * np.log10(M.sum(1) + 1e-12)
        k, n = int(np.argmax(e)), len(e)
        prominence = float(f[49])
        level = float(10 * np.log10(np.mean(x[-SR // 2:] ** 2) + 1e-20))       # last 0.5 s, dBFS
        score = self.m.score(f)
        self.recent = (self.recent + [score])[-3:]
        smooth = float(np.mean(self.recent))
        present = prominence >= self.gate_db and level > self.min_level
        centred = abs(k - n / 2) <= 50                                           # loudest moment within +-0.5 s of the centre
        final = None
        if present:
            if self.event is None:
                self.event = dict(start=t, best_peak=-1e9, best_score=None, max_score=score, quiet_since=None)
            ev = self.event
            ev["quiet_since"] = None
            ev["max_score"] = max(ev["max_score"], score)
            if centred and f[48] > ev["best_peak"]:
                ev["best_peak"], ev["best_score"] = float(f[48]), score
        elif self.event is not None and self.event["quiet_since"] is None:
            self.event["quiet_since"] = t
        if self.event is not None and (
                (self.event["quiet_since"] is not None and t - self.event["quiet_since"] >= 1.0)
                or t - self.event["start"] > 10):
            final = self.finish(t)
        return self._state(t, score, smooth, level, prominence, present, final)

    def finish(self, t):
        """Close the current pass (also called at the end of a clip)."""
        if self.event is None:
            return None
        ev, self.event = self.event, None
        s = ev["best_score"] if ev["best_score"] is not None else ev["max_score"]
        self.last = dict(t=t, label="BUS" if s >= self.m.thr else "CAR", prob=self.m.prob(s), score=s)
        return self.last

    def _state(self, t, score, smooth, level, prominence, present, final):
        if self.event is not None:
            s = self.event["best_score"] if self.event["best_score"] is not None else self.event["max_score"]
            show = dict(label="BUS" if s >= self.m.thr else "CAR", prob=self.m.prob(s), sure=False)
        elif self.last is not None and t - self.last["t"] <= self.hold_s:
            show = dict(label=self.last["label"], prob=self.last["prob"], sure=True)
        else:
            show = dict(label=None, prob=None, sure=False)
        return dict(t=round(t, 3), prob=round(self.m.prob(smooth), 4), score=round(score, 3),
                    level_dbfs=round(level, 1), prominence_db=round(prominence, 1), present=present,
                    show=show, final=final)


def run_on_clip(model, x, step_s=0.5, **kw):
    """Run the detector over a whole clip, as if it streamed in. Returns the list of states."""
    det = Detector(model, **kw)
    out, w = [], int(WIN_S * SR)
    hop = int(step_s * SR)
    for end in range(w, len(x) + 1, hop):
        out.append(det.step(end / SR, x[end - w:end]))
    fin = det.finish(len(x) / SR)
    if fin is not None:
        out[-1]["final"] = fin
    return out, det.last
