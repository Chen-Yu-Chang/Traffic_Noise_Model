"""
Shared code for analysis_v2: both recordings together, bus vs car, one protocol for every step.

Folder layout (paths relative to this file)
  labels/field1|field2/vehicle_events_reviewed.csv   reviewed labels (copied from ../analysis/labels after the second review)
  labels/alarm_review.csv                            12 audio alarms checked against video by hand (step 7)
  stepN_*/run.py -> stepN_*/out/                     one step each; tables (*.csv), key numbers (metrics.json), figures (fig_*.png)
  report/run.py  -> report/out/                      REPORT_full, POSTER_data, EVIDENCE (html + md) and all figures
  ../data/audio/                                     field WAV + CSV files from the Jetson (read only)
  ../analysis/prep/out*/panns_*.npz                  PANNs outputs from the first analysis folder (read only; optional)
  ../data/external/IDMT_subset_16k/                  public clips for step 5 (optional; or set TNM_IDMT_DIR)

Protocol
  classes      car (incl. SUVs, pickups, vans), bus (incl. shuttles), truck; bicycles, motorcycles, excluded events left out
  test set     the back part of each recording: day 1 = last 8 minutes of audio, day 2 = last fifth of the events
  validation   time blocks inside the front (training) part, 4 per recording
  pooled CV    5 time blocks per recording, 10 in all
  features     48 mel-band spectrum shape + 4 level features of the 3 s around a pass, raw audio
  model        StandardScaler -> PCA(16) -> logistic regression (C = 0.05, balanced classes)
The test set is scored once per model; no setting is chosen on it.
"""
from pathlib import Path
import glob, json, os, subprocess, wave
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
AUDIO_DIR = PROJECT / "data" / "audio"
PANNS_DIR = PROJECT / "analysis" / "prep"
IDMT_DIR = Path(os.environ.get("TNM_IDMT_DIR", PROJECT / "data" / "external" / "IDMT_subset_16k"))
SESSIONS = {
    "field1": dict(audio_from="audio_20261124T211158", audio_to="audio_20261124T2359", panns="out", day="day 1 (24 Nov)"),
    # the 3-second failed start at 21:34 UTC is left out by audio_from
    "field2": dict(audio_from="audio_20261201T214130", audio_to="audio_20261201T2359", panns="out_field2", day="day 2 (1 Dec)"),
}
DAY = {s: c["day"] for s, c in SESSIONS.items()}
CLASSES = ["car", "bus", "truck"]
SR, NFFT, HOP = 16000, 1024, 160
TEST_MIN = 8.0
N_BOOT = 1000
BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "#8a8a8a"


def out_dir(step):
    d = ROOT / step / "out"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")


def load_json(step):
    f = ROOT / step / "out" / "metrics.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def load_csv(step, name):
    f = ROOT / step / "out" / name
    return pd.read_csv(f, dtype=str, keep_default_na=False) if f.exists() else None


# ---------------------------------------------------------------- audio
def audio_files(session):
    cfg = SESSIONS[session]
    files = [f for f in sorted(glob.glob(str(AUDIO_DIR / "audio_*.wav")))
             if cfg["audio_from"] <= os.path.basename(f) <= cfg["audio_to"]]
    if not files:
        raise SystemExit(f"no audio files for {session} in {AUDIO_DIR}")
    return files


def audio_timeline(session):
    """Sample index -> unix time table (from the per-file CSVs) and total number of samples, without reading audio."""
    tt, off = [], 0
    for f in audio_files(session):
        with wave.open(f) as w:
            n = w.getnframes()
        c = pd.read_csv(f[:-4] + ".csv")
        tt.append(np.c_[c.file_sample_start.values + off, c.t_fitted.values])
        off += n
    return np.vstack(tt), off


def load_audio(session):
    """All WAV files of one recording, float32 full scale 1.0, and the sample -> time table."""
    from scipy.io import wavfile
    xs = []
    for f in audio_files(session):
        sr, x = wavfile.read(f)
        assert sr == SR, f
        xs.append(x.astype(np.float32) / (2 ** 31 if x.dtype == np.int32 else 2 ** 15))
    return np.concatenate(xs), audio_timeline(session)[0]


def time_to_sample(t, tt):
    return np.interp(t, tt[:, 1], tt[:, 0]).astype(np.int64)


# ---------------------------------------------------------------- features (same definition as features48.py of the first analysis)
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
N_WIN = 1 + (3 * SR - NFFT) // HOP                               # frames in a 3 s window (294)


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


def clip_features(x, center):
    a = max(0, center - int(1.5 * SR))
    return features_from_mel(mel_frames(x[a:a + 3 * SR]))


def low_frequency_feature(x, center):
    """Level in 50-200 Hz minus level in 800-3000 Hz (dB) in the loudest 1 s of the 6 s around the pass."""
    a = max(0, center - 3 * SR)
    seg = x[a:a + 6 * SR].astype(np.float64)
    n = 1 + (len(seg) - NFFT) // HOP
    P = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(seg, NFFT)[::HOP][:n] * WIN, axis=1)) ** 2
    k = int(np.argmax(np.convolve(P.sum(1), np.ones(100), "valid")))
    p, f = P[k:k + 100].mean(0), np.fft.rfftfreq(NFFT, 1 / SR)
    return 10 * np.log10(p[(f >= 50) & (f < 200)].sum() + 1e-20) - 10 * np.log10(p[(f >= 800) & (f < 3000)].sum() + 1e-20)


def band_levels_1s(x, tt):
    """Level per second in four bands (dB) and the time of each second; used for counting."""
    from scipy.signal import butter, sosfilt
    L = []
    for lo, hi in [(50, 300), (300, 1000), (1000, 3000), (3000, 7000)]:
        y = sosfilt(butter(4, [lo, hi], btype="band", fs=SR, output="sos"), x)
        n = len(y) // SR
        L.append(10 * np.log10((y[:n * SR].astype(np.float64) ** 2).reshape(n, SR).mean(1) + 1e-15))
    L = np.array(L).T
    return np.interp(np.arange(len(L)) * SR + SR // 2, tt[:, 0], tt[:, 1]), L


# ---------------------------------------------------------------- events, split, cached features
def _flag(col):
    return col.astype(str).str.lower().eq("true")


def _unix(col):
    return (pd.to_datetime(col, format="ISO8601", errors="coerce") - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().values


def load_events():
    """One row per labelled event of both recordings. keep = car / bus / truck events that are analysed."""
    rows = []
    for s in SESSIONS:
        tt, n = audio_timeline(s)
        v = pd.read_csv(ROOT / "labels" / s / "vehicle_events_reviewed.csv")
        v["session"] = s
        v["tp"] = _unix(v.t_pass)
        v["excluded"] = _flag(v.exclude)
        v["keep"] = ~v.excluded & v.label_acoustic.isin(CLASSES)
        v["near"] = v.direction.eq("left_to_right")
        v["added"] = _flag(v.added_by_review) if "added_by_review" in v else False
        v["sample"] = time_to_sample(v.tp.values, tt)
        v["t_start"], v["t_end"] = tt[0, 1], tt[0, 1] + n / SR
        a, b = _unix(v.t_enter), _unix(v.t_exit)                   # time the camera tracked the vehicle
        short = ~np.isfinite(a) | ~np.isfinite(b) | (b - a < 1)
        v["view_from"], v["view_to"] = np.where(short, v.tp - 2, a), np.where(short, v.tp + 2, b)
        rows.append(v)
    return pd.concat(rows, ignore_index=True)


def load_data(need_features=True):
    """Events with the split, plus X (52 features) and LF (low-frequency feature) from step 1's cache."""
    ev = load_events()
    X, LF = np.full((len(ev), 52), np.nan), np.full(len(ev), np.nan)
    for s in SESSIONS:
        k = np.where(ev.session.values == s)[0]
        cache = ROOT / "step1_data_labels" / "out" / f"features_{s}.npz"
        z = np.load(cache, allow_pickle=False) if cache.exists() else None
        if z is not None and list(z["event_uuid"]) == [str(u) for u in ev.event_uuid.values[k]]:
            X[k], LF[k] = z["X"], z["LF"]
        elif need_features:
            raise SystemExit("features are missing or the labels changed - run step1_data_labels/run.py first")
    ev["ok"] = ev.keep.values & np.isfinite(X).all(1)
    ev["is_test"], ev["blk_train"], ev["blk_all"], ev["test_from"] = False, -1, -1, np.nan
    for i, s in enumerate(SESSIONS):
        k = np.where(ev.ok.values & (ev.session.values == s))[0]
        if not len(k):
            continue
        t = ev.tp.values[k]
        cut = ev.t_end.values[k[0]] - TEST_MIN * 60 if s == "field1" else np.sort(t)[int(round(len(k) * 0.8))]
        ev.loc[ev.session == s, "test_from"] = cut
        ev.loc[k, "is_test"] = t >= cut
        ev.loc[k, "blk_all"] = i * 5 + np.minimum(np.argsort(np.argsort(t)) * 5 // len(k), 4)
        ktr = k[t < cut]
        ev.loc[ktr, "blk_train"] = i * 4 + np.minimum(np.argsort(np.argsort(ev.tp.values[ktr])) * 4 // len(ktr), 3)
    return ev, X, LF


def load_panns(ev, variant):
    """PANNs event outputs aligned to ev (NaN rows where an event has none). Returns (prob, log-embedding, class names) or None."""
    prob = emb = names = None
    for s, cfg in SESSIONS.items():
        f = PANNS_DIR / cfg["panns"] / f"panns_{variant}.npz"
        if not f.exists():
            return None
        z = np.load(f, allow_pickle=True)
        names = [str(n) for n in z["class_names"]]
        if prob is None:
            prob, emb = np.full((len(ev), len(names)), np.nan), np.full((len(ev), z["ev_emb"].shape[1]), np.nan)
        pos = {str(u): i for i, u in enumerate(z["event_uuid"])}
        for i in np.where(ev.session.values == s)[0]:
            j = pos.get(str(ev.event_uuid.values[i]))
            if j is not None:
                prob[i], emb[i] = z["ev_prob"][j].astype(np.float64), z["ev_emb"][j].astype(np.float64)
    return prob, np.log1p(emb), names


# ---------------------------------------------------------------- model and metrics
def model(n_features=52):
    """The classifier of every trained row; the PCA step is dropped when there are fewer than 16 features."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    steps = [StandardScaler()] + ([PCA(16, random_state=0)] if n_features >= 16 else [])
    return make_pipeline(*steps, LogisticRegression(C=0.05, class_weight="balanced", max_iter=5000))


def oof_scores(X, y, groups, mask):
    """Out-of-fold decision scores for the rows in mask, one fold per group value."""
    s = np.full(len(y), np.nan)
    for g in np.unique(groups[mask]):
        tr, te = mask & (groups != g), mask & (groups == g)
        s[te] = model(X.shape[1]).fit(X[tr], y[tr]).decision_function(X[te])
    return s


def auc_ci(y, s, n=N_BOOT, seed=0):
    from sklearn.metrics import roc_auc_score
    y, s = np.asarray(y).astype(bool), np.asarray(s, dtype=float)
    if y.sum() < 1 or (~y).sum() < 1:
        return [float("nan")] * 3
    r, a = np.random.default_rng(seed), []
    for _ in range(n):
        i = r.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            a.append(roc_auc_score(y[i], s[i]))
    return [float(roc_auc_score(y, s)), float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def fmt(t, d=2):
    """'0.86 [0.80, 0.92]' from (value, low, high)."""
    return "n/a" if t[0] != t[0] else f"{t[0]:.{d}f} [{t[1]:.{d}f}, {t[2]:.{d}f}]"


def balanced_threshold(y, s):
    """Threshold with the largest (hit rate - false alarm rate)."""
    from sklearn.metrics import roc_curve
    fpr, tpr, th = roc_curve(y, s)
    return float(th[np.argmax(tpr - fpr)])


def median_diff_ci(a, b, n=N_BOOT, seed=0):
    r = np.random.default_rng(seed)
    d = [np.median(r.choice(a, len(a))) - np.median(r.choice(b, len(b))) for _ in range(n)]
    return [float(np.median(a) - np.median(b)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def read_clip(path):
    """Mono float64 audio at 16 kHz from a flac/wav file (soundfile if installed, else ffmpeg)."""
    try:
        import soundfile as sf
        y, sr = sf.read(str(path), dtype="float64", always_2d=True)
        y = y.mean(1)
        if sr != SR:
            from scipy.signal import resample_poly
            y = resample_poly(y, SR, sr)
        return y
    except ImportError:
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                             capture_output=True, check=True).stdout
        return np.frombuffer(raw, np.float32).astype(np.float64)


def can_read_clips():
    import importlib.util, shutil
    return importlib.util.find_spec("soundfile") is not None or shutil.which("ffmpeg") is not None


# ---------------------------------------------------------------- figures and reports
def figure_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 20, "axes.titlesize": 24, "axes.labelsize": 22, "xtick.labelsize": 18, "ytick.labelsize": 18,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False,
                         "savefig.dpi": 200, "savefig.bbox": "tight", "figure.figsize": (13.33, 7.5), "figure.constrained_layout.use": True})
    return plt


def box(ax, data, positions, colors):
    bx = ax.boxplot(data, positions=positions, widths=0.55, patch_artist=True, showfliers=False, whis=(5, 95),
                    medianprops=dict(color="black", lw=3))
    for p, c in zip(bx["boxes"], colors):
        p.set_facecolor(c), p.set_alpha(0.55), p.set_edgecolor(c)


class Report:
    """Collects headings, text, tables and figures and writes them as markdown and as one self-contained html file."""

    def __init__(self, out):
        self.out, self.md, self.html = Path(out), [], []

    @staticmethod
    def _inline(t):
        import html, re
        t = html.escape(t, quote=False)
        return re.sub(r"`(.+?)`", r"<code>\1</code>", re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t))

    def h(self, text, level=2):
        self.md.append("#" * level + " " + text)
        self.html.append(f"<h{level}>{self._inline(text)}</h{level}>")

    def p(self, text):
        self.md.append(text)
        self.html.append(f"<p>{self._inline(text)}</p>")

    def bullets(self, items):
        self.md.append("\n".join("- " + i for i in items))
        self.html.append("<ul>" + "".join(f"<li>{self._inline(i)}</li>" for i in items) + "</ul>")

    def table(self, df):
        if df is None:
            return self.p("(table not available - the step that makes it was skipped)")
        df = df.astype(str)
        head = "| " + " | ".join(df.columns) + " |\n|" + "|".join(" --- " for _ in df.columns) + "|\n"
        self.md.append(head + "\n".join("| " + " | ".join(r) + " |" for r in df.values))
        self.html.append(df.to_html(index=False, border=0, escape=True))

    def fig(self, name, caption):
        import base64
        if not (self.out / name).exists():
            return self.p(f"(figure {name} not available)")
        self.md.append(f"![{caption}]({name})\n\n{caption}")
        b = base64.b64encode((self.out / name).read_bytes()).decode()
        self.html.append(f'<figure><img src="data:image/png;base64,{b}" alt="{caption}"><figcaption>{self._inline(caption)}</figcaption></figure>')

    def save(self, stem, title):
        (self.out / f"{stem}.md").write_text("# " + title + "\n\n" + "\n\n".join(self.md) + "\n", encoding="utf-8")
        css = ("body{font-family:Segoe UI,Arial,sans-serif;max-width:980px;margin:32px auto;padding:0 20px;line-height:1.5;color:#1a1a1a}"
               "table{border-collapse:collapse;margin:12px 0;font-size:14px}th,td{border-bottom:1px solid #ccc;padding:5px 10px;text-align:left;vertical-align:top}"
               "th{border-bottom:2px solid #444}img{max-width:100%}figure{margin:18px 0}figcaption{font-size:13px;color:#444}"
               "code{background:#f1f1f1;padding:1px 4px}h2{margin-top:36px;border-bottom:1px solid #ddd;padding-bottom:4px}")
        (self.out / f"{stem}.html").write_text(
            f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>{title}</title><style>{css}</style></head>"
            f"<body><h1>{title}</h1>" + "\n".join(self.html) + "</body></html>", encoding="utf-8")
