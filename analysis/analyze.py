"""Street Noise Monitor - analysis + model training on collected data.

Runs on your laptop (no Jetson, no GPU). Input = what `./laptop.sh pull` copied:

    results/export/*.csv    (vehicle_events, audio_levels, audio_clips, sessions, system_status)
    results/clips/*.wav     (one 5 s clip per vehicle)

    python analysis/analyze.py --data results --out analysis_out
    python analysis/analyze.py --data results --hand-counts hand_counts.csv   # + detection accuracy

Writes analysis_out/report.md (all numbers) + fig*.png. Six parts:

  1. Summary + system health
  2. Detection check against your hand counts (if given)
  3. How loud each vehicle type is (isolated vehicles only)
  4. Per-vehicle regression: peak dB(A) ~ heavy vehicle + distance + speed
  5. Per-minute energy model: how much noise ENERGY one car / one bus-or-truck adds
  6. Microphone only: (a) counting vehicles from dB peaks, (b) car vs. heavy vehicle
     classifier trained on the camera-labelled clips, with a learning curve

Every model is tested on TIME BLOCKS it was not trained on (never on a random split:
clips next to each other in time share sound and background, which would leak).
"""

from __future__ import annotations

import argparse
import math
import os
import wave
from pathlib import Path

import numpy as np
import pandas as pd

MOTOR = ["car", "bus", "truck", "motorcycle"]
HEAVY = ["bus", "truck"]
COLORS = {"car": "#257de0", "bus": "#f47230", "truck": "#00b894", "bicycle": "#f2a600",
          "heavy": "#f47230", "camera": "#257de0", "mic": "#f47230"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ISOLATION_S = 3.0          # "isolated" = no other motor vehicle passes within ±3 s
PEAK_WINDOW_S = 2.0        # a vehicle's peak = loudest 125 ms block within ±2 s of t_pass


# ====================================================================== loading
def load(data: Path, session_filter: str | None, min_vehicles: int):
    ex = data / "export"
    ev = pd.read_csv(ex / "vehicle_events.csv", parse_dates=["t_enter", "t_pass", "t_exit"])
    lv = pd.read_csv(ex / "audio_levels.csv", parse_dates=["ts"])
    se = pd.read_csv(ex / "sessions.csv", parse_dates=["started_at", "ended_at"])
    cl = pd.read_csv(ex / "audio_clips.csv", parse_dates=["t_start", "t_end"])
    st = pd.read_csv(ex / "system_status.csv", parse_dates=["ts"]) \
        if (ex / "system_status.csv").exists() else pd.DataFrame()
    if "label_override" in ev:
        ev["vehicle_class"] = ev["label_override"].fillna(ev["vehicle_class"])

    counts = ev.groupby("session_id").size()
    if session_filter:
        keep = se[se["notes"].fillna("").str.contains(session_filter, case=False)].session_id
    else:
        keep = counts[counts >= min_vehicles].index
    se = se[se.session_id.isin(keep)].sort_values("started_at")
    if se.empty:
        raise SystemExit("No session selected (use --session, or lower --min-vehicles)")
    ids = set(se.session_id)
    ev = ev[ev.session_id.isin(ids)].sort_values("t_pass").reset_index(drop=True)
    lv = lv[lv.session_id.isin(ids)].sort_values("ts").reset_index(drop=True)
    cl = cl[cl.session_id.isin(ids)].reset_index(drop=True)
    st = st[st.session_id.isin(ids)] if not st.empty else st
    return se, ev, lv, cl, st


def add_vehicle_noise(ev: pd.DataFrame, lv: pd.DataFrame) -> pd.DataFrame:
    """Peak dB(A) per vehicle, isolation flag, lane."""
    ev = ev.copy()
    peaks = []
    for sid, grp in ev.groupby("session_id"):
        l = lv[lv.session_id == sid]
        t = l.ts.values.astype("datetime64[ns]").astype(np.int64) / 1e9
        v = l.laeq_db.values
        for i, row in grp.iterrows():
            tp = row.t_pass.value / 1e9
            a, b = np.searchsorted(t, tp - PEAK_WINDOW_S), np.searchsorted(t, tp + PEAK_WINDOW_S)
            peaks.append((i, v[a:b].max() if b > a else np.nan))
    ev["peak_db"] = pd.Series(dict(peaks))
    motor = ev.vehicle_class.isin(MOTOR)
    tp = ev.t_pass.values.astype("datetime64[ns]").astype(np.int64) / 1e9
    iso = []
    for i in range(len(ev)):
        others = motor.values & (np.abs(tp - tp[i]) <= ISOLATION_S) & \
            (ev.session_id.values == ev.session_id.values[i])
        others[i] = False
        iso.append(not others.any())
    ev["isolated"] = iso
    ev["heavy"] = ev.vehicle_class.isin(HEAVY)
    # lane from distance: the two lanes form two clusters of min_distance_m
    d = ev.min_distance_m.dropna()
    split = float(np.median(d)) if len(d) else 8.0
    if len(d) > 20:
        lo, hi = np.percentile(d, 20), np.percentile(d, 80)
        split = (lo + hi) / 2
    ev["lane"] = np.where(ev.min_distance_m.isna(), "unknown",
                          np.where(ev.min_distance_m < split, "near", "far"))
    ev.attrs["lane_split_m"] = split
    return ev


# ====================================================================== plotting
def _style(ax, title, xlabel=None, ylabel=None):
    import matplotlib.pyplot as plt  # noqa: F401
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b3b3b3")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)


def _save(fig, out: Path, name: str) -> str:
    fig.tight_layout()
    fig.savefig(out / name, dpi=160, facecolor="white")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return name


# ====================================================================== 1. summary
def part_summary(se, ev, lv, st, rep):
    rep.append("## 1. Data summary\n")
    rows = []
    for _, s in se.iterrows():
        e = ev[ev.session_id == s.session_id]
        l = lv[lv.session_id == s.session_id]
        dur = (l.ts.max() - l.ts.min()).total_seconds() / 60 if len(l) else float("nan")
        rows.append([s.started_at.tz_convert("America/New_York").strftime("%Y-%m-%d %H:%M"),
                     s.notes, s.location_name, f"{dur:.1f}", len(e),
                     ", ".join(f"{k} {v}" for k, v in e.vehicle_class.value_counts().items())])
    rep.append(_md_table(["start (local)", "notes", "location", "minutes", "vehicles", "by type"], rows))
    total_min = sum(float(r[3]) for r in rows)
    rep.append(f"\n**{len(ev)} vehicles in {total_min:.0f} min** "
               f"({len(ev) / total_min:.1f} per minute). Median time between vehicles: "
               f"{ev.t_pass.diff().dt.total_seconds().median():.1f} s.\n")
    if not st.empty:
        lost = st.groupby("session_id").audio_lost_samples.max().sum() \
            + st.groupby("session_id").audio_esp_lost.max().fillna(0).sum()
        n_samples = 16000 * 60 * total_min
        rep.append(f"System health: YOLO median **{st.det_fps.median():.1f} fps**; "
                   f"microphone measured **{st.audio_fs_hz.median():.0f} Hz**; "
                   f"audio lost **{lost / 16000:.2f} s** ({100 * lost / n_samples:.3f} % of the audio, "
                   f"filled with silence); CRC errors {int(st.audio_crc_errors.max())}.\n")
    rep.append(f"Audio level over the whole recording: median **{lv.laeq_db.median():.1f} dB(A)**, "
               f"L90 (background, exceeded 90 % of the time) {lv.laeq_db.quantile(0.10):.1f}, "
               f"L10 (peaks) {lv.laeq_db.quantile(0.90):.1f}. "
               "*Absolute dB values are only correct after `./nm calibrate`; differences between "
               "vehicles are valid either way.*\n")


def fig_traffic(ev, out):
    import matplotlib.pyplot as plt
    e = ev.copy()
    e["minute"] = e.t_pass.dt.tz_convert("America/New_York").dt.floor("min")
    tab = e.pivot_table(index="minute", columns="vehicle_class", values="track_id",
                        aggfunc="count", fill_value=0)
    order = [c for c in ["car", "bus", "truck", "bicycle", "motorcycle"] if c in tab]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    bottom = np.zeros(len(tab))
    x = np.arange(len(tab))
    for c in order:
        ax.bar(x, tab[c].values, bottom=bottom, width=0.8, color=COLORS.get(c, "#6a4ce2"),
               label=c, edgecolor="white", linewidth=1)
        bottom += tab[c].values
    step = max(1, len(tab) // 10)
    ax.set_xticks(x[::step], [m.strftime("%H:%M") for m in tab.index[::step]])
    _style(ax, "Vehicles counted per minute, by type", "local time", "vehicles / min")
    ax.yaxis.set_major_locator(__import__("matplotlib").ticker.MaxNLocator(integer=True))
    ax.legend(frameon=False, fontsize=9, ncol=len(order), loc="lower right",
              bbox_to_anchor=(1.0, 1.0), borderaxespad=0.2)
    return _save(fig, out, "fig1_traffic_per_minute.png")


def fig_timeline(ev, lv, out, minutes=5.0):
    import matplotlib.pyplot as plt
    sid = ev.session_id.value_counts().index[0]
    l = lv[lv.session_id == sid]
    t0 = l.ts.min() + pd.Timedelta(minutes=2)
    t1 = t0 + pd.Timedelta(minutes=minutes)
    l = l[(l.ts >= t0) & (l.ts <= t1)]
    e = ev[(ev.session_id == sid) & (ev.t_pass >= t0) & (ev.t_pass <= t1)]
    tz = "America/New_York"
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(l.ts.dt.tz_convert(tz), l.laeq_db, color="#9c9c9c", linewidth=1, label="sound level (125 ms)")
    for c in ["car", "bus", "truck"]:
        ec = e[e.vehicle_class == c]
        ax.scatter(ec.t_pass.dt.tz_convert(tz), ec.peak_db, s=26, color=COLORS[c], zorder=3,
                   edgecolor="white", linewidth=1, label=f"{c} passing (camera)")
    import matplotlib.dates as mdates
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S", tz=tz))
    _style(ax, f"Sound level with vehicles detected by the camera ({minutes:.0f}-minute excerpt)",
           "local time", "dB(A)")
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left")
    return _save(fig, out, "fig2_sound_and_vehicles.png")


# ====================================================================== 2. hand counts
def part_hand_counts(ev, path: Path | None, rep):
    rep.append("## 2. Detection check against hand counts\n")
    if path is None or not path.exists():
        rep.append("No hand counts given. Make a CSV like this and run again with "
                   "`--hand-counts hand_counts.csv`:\n\n```csv\nstart_local,end_local,cars,heavy\n"
                   "2026-11-24 16:20,2026-11-24 16:30,95,6\n```\n")
        return
    hc = pd.read_csv(path)
    rows = []
    for _, r in hc.iterrows():
        a = pd.Timestamp(r.start_local, tz="America/New_York")
        b = pd.Timestamp(r.end_local, tz="America/New_York")
        e = ev[(ev.t_pass >= a) & (ev.t_pass < b)]
        cars, heavy = (e.vehicle_class == "car").sum(), e.vehicle_class.isin(HEAVY).sum()
        rows.append([f"{a:%H:%M}-{b:%H:%M}", r.cars, cars, f"{100 * (cars - r.cars) / max(r.cars, 1):+.0f} %",
                     r.heavy, heavy])
    rep.append(_md_table(["window", "cars (hand)", "cars (camera)", "error", "bus+truck (hand)",
                          "bus+truck (camera)"], rows))
    rep.append("")


# ====================================================================== 2b. sync / audibility
def part_alignment(ev, lv, out, rep):
    """Average sound level around the moment each vehicle passes (t_pass = 0)."""
    import matplotlib.pyplot as plt
    rep.append("## 2b. Does the sound line up with the camera?\n")
    lags = np.arange(-6, 6.01, 0.125)
    groups = {}
    for sid in ev.session_id.unique():
        l = lv[lv.session_id == sid]
        t = l.ts.values.astype("datetime64[ns]").astype(np.int64) / 1e9
        v = l.laeq_db.values
        e = ev[(ev.session_id == sid) & ev.vehicle_class.isin(MOTOR) & ev.isolated]
        for name, sub in [("near lane", e[e.lane == "near"]), ("far lane", e[e.lane == "far"])]:
            tp = sub.t_pass.values.astype("datetime64[ns]").astype(np.int64) / 1e9
            if len(tp) == 0:
                continue
            m = np.array([v[np.clip(np.searchsorted(t, tp + lag), 0, len(t) - 1)] for lag in lags])
            groups.setdefault(name, []).append(m)
    rows = []
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for name, color in [("near lane", COLORS["car"]), ("far lane", COLORS["bus"])]:
        if name not in groups:
            continue
        m = np.concatenate(groups[name], axis=1).mean(1)
        rise = m[np.abs(lags) <= 0.5].max() - np.r_[m[:8], m[-8:]].mean()
        rows.append([name, np.concatenate(groups[name], axis=1).shape[1],
                     f"{lags[m.argmax()]:+.2f} s", f"{rise:+.1f} dB"])
        ax.plot(lags, m, color=color, linewidth=2, label=f"{name} (isolated vehicles)")
    ax.axvline(0, color=INK2, linestyle="--", linewidth=1)
    _style(ax, "Average sound level around the moment a vehicle passes",
           "seconds from t_pass (camera)", "average dB(A)")
    ax.legend(frameon=False, fontsize=8)
    rep.append("Averaging the sound level around every isolated vehicle's `t_pass` (the moment it "
               "crossed the image centre) shows whether sound and video line up, and which lane the "
               "microphone actually hears.\n")
    rep.append(_md_table(["vehicles", "n", "loudest moment", "rise above ±6 s"], rows))
    rep.append("\nIf the loudest moment is within about ±0.25 s of 0, sound and video are in sync. A "
               "small rise means that lane is hard to hear over the background.\n")
    return _save(fig, out, "fig3_sound_around_pass.png")


# ====================================================================== 3. loudness by type
def part_loudness(ev, out, rep):
    import matplotlib.pyplot as plt
    rep.append("## 3. How loud is each vehicle type?\n")
    iso = ev[ev.isolated & ev.peak_db.notna()]
    rep.append(f"Only **isolated** vehicles are used (no other motor vehicle within ±{ISOLATION_S:.0f} s), "
               f"so each peak belongs to one vehicle: {len(iso)} of {ev.peak_db.notna().sum()} vehicles.\n")
    rows = []
    for c in ["car", "bus", "truck", "bicycle"]:
        x = iso[iso.vehicle_class == c].peak_db
        if len(x):
            rows.append([c, len(x), f"{x.median():.1f}", f"{x.quantile(.25):.1f} - {x.quantile(.75):.1f}"])
    rep.append(_md_table(["type", "n", "median peak dB(A)", "middle 50 %"], rows))
    for lane in ["near", "far"]:
        x = iso[(iso.lane == lane) & (iso.vehicle_class == "car")].peak_db
        if len(x):
            rep.append(f"\n- Cars in the **{lane}** lane: median {x.median():.1f} dB(A) (n={len(x)})")
    rep.append(f"\n(Lanes split at {ev.attrs['lane_split_m']:.1f} m from the camera.)\n")

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    cats = [c for c in ["car", "bus", "truck"] if (iso.vehicle_class == c).any()]
    rng = np.random.default_rng(0)
    for i, c in enumerate(cats):
        y = iso[iso.vehicle_class == c].peak_db.values
        ax.boxplot(y, positions=[i], widths=0.5, showfliers=False,
                   medianprops=dict(color=INK, linewidth=2), boxprops=dict(color="#b3b3b3"),
                   whiskerprops=dict(color="#b3b3b3"), capprops=dict(color="#b3b3b3"))
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(y)), y, s=18, color=COLORS[c], alpha=0.8,
                   edgecolor="white", linewidth=0.8, zorder=3)
    ax.set_xticks(range(len(cats)), [f"{c}\nn={(iso.vehicle_class == c).sum()}" for c in cats])
    _style(ax, "Peak sound level per vehicle (isolated vehicles)", None, "peak dB(A) within ±2 s")
    return _save(fig, out, "fig4_peak_by_type.png")


# ====================================================================== 4. regression
def ols(X: np.ndarray, y: np.ndarray, names: list[str]):
    X1 = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    resid = y - X1 @ beta
    dof = max(1, len(y) - X1.shape[1])
    s2 = resid @ resid / dof
    cov = s2 * np.linalg.pinv(X1.T @ X1)
    se = np.sqrt(np.diag(cov))
    from scipy import stats
    tcrit = stats.t.ppf(0.975, dof)
    r2 = 1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))
    table = [[n, f"{b:+.2f}", f"[{b - tcrit * s:+.2f}, {b + tcrit * s:+.2f}]"]
             for n, b, s in zip(["intercept"] + names, beta, se)]
    return beta, table, r2, math.sqrt(s2)


def part_regression(ev, out, rep):
    import matplotlib.pyplot as plt
    rep.append("## 4. Per-vehicle model: what makes a vehicle loud?\n")
    d = ev[ev.isolated & ev.peak_db.notna() & ev.min_distance_m.notna() & ev.speed_kmh.notna()
           & ev.vehicle_class.isin(MOTOR) & (ev.min_distance_m > 0.5)].copy()
    d["log2_dist"] = np.log2(d.min_distance_m)
    X = np.column_stack([d.heavy.astype(float), d.log2_dist, d.speed_kmh / 10])
    names = ["bus or truck (vs car)", "per doubling of distance", "per +10 km/h"]
    beta, table, r2, rmse = ols(X, d.peak_db.values, names)
    rep.append(f"Linear regression on {len(d)} isolated vehicles with distance + speed "
               f"({int(d.heavy.sum())} buses/trucks). R² = **{r2:.2f}**, typical error ±{rmse:.1f} dB.\n")
    rep.append(_md_table(["effect on peak dB(A)", "estimate (dB)", "95 % range"], table))
    rep.append("\nHow to read it: holding the other two fixed, a bus/truck is "
               f"**{beta[1]:+.1f} dB** louder than a car; every doubling of distance changes the peak by "
               f"**{beta[2]:+.1f} dB** (sound physics predicts about −3 to −6 dB); "
               f"+10 km/h changes it by **{beta[3]:+.1f} dB**. "
               "A wide 95 % range means more data is needed before trusting that number. "
               "If the distance effect is much weaker than physics predicts, the far lane is "
               "probably masked by other noise (see section 2b): its 'peak' is partly background.\n")

    fig, ax = plt.subplots(figsize=(8, 3.8))
    for c in ["car", "bus", "truck"]:
        dc = d[d.vehicle_class == c]
        ax.scatter(dc.min_distance_m, dc.peak_db, s=22, color=COLORS[c], alpha=0.85,
                   edgecolor="white", linewidth=0.8, label=c, zorder=3)
    xs = np.linspace(d.min_distance_m.min(), d.min_distance_m.max(), 50)
    ys = beta[0] + beta[2] * np.log2(xs) + beta[3] * d.speed_kmh.median() / 10
    ax.plot(xs, ys, color=INK2, linewidth=2, label=f"car model at {d.speed_kmh.median():.0f} km/h")
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_formatter(__import__("matplotlib").ticker.ScalarFormatter())
    _style(ax, "Peak level vs. distance from the camera (isolated vehicles)",
           "closest distance (m, log scale)", "peak dB(A)")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    return _save(fig, out, "fig5_peak_vs_distance.png")


# ====================================================================== 5. per-minute model
def part_minute_model(ev, lv, out, rep):
    import matplotlib.pyplot as plt
    rep.append("## 5. Per-minute model: predicting the street's noise from the traffic\n")
    rows = []
    for sid in ev.session_id.unique():
        l = lv[lv.session_id == sid].assign(minute=lambda d: d.ts.dt.floor("min"))
        e = ev[ev.session_id == sid].assign(minute=lambda d: d.t_pass.dt.floor("min"))
        g = l.groupby("minute").laeq_db
        full = g.count() >= 0.9 * 8 * 60                     # only complete minutes
        leq = g.apply(lambda v: 10 * np.log10(np.mean(10 ** (v / 10))))[full]
        mx = g.max()[full]
        cn = e[(e.vehicle_class == "car") & (e.lane == "near")].groupby("minute").size()
        cf = e[(e.vehicle_class == "car") & (e.lane != "near")].groupby("minute").size()
        hv = e[e.heavy].groupby("minute").size()
        for m in leq.index:
            rows.append((m, leq[m], mx[m], cn.get(m, 0), cf.get(m, 0), hv.get(m, 0)))
    df = pd.DataFrame(rows, columns=["minute", "leq", "max", "cars_near", "cars_far", "heavy"])
    names = ["per car, near lane", "per car, far lane", "per bus/truck"]
    X = df[["cars_near", "cars_far", "heavy"]].values.astype(float)
    y = df.leq.values
    beta, table, r2, _ = ols(X, y, names)
    loo, base = [], []
    X1 = np.column_stack([np.ones(len(df)), X])
    for i in range(len(df)):
        idx = np.r_[0:i, i + 1:len(df)]
        b, *_ = np.linalg.lstsq(X1[idx], y[idx], rcond=None)
        loo.append(X1[i] @ b - y[i])
        base.append(y[idx].mean() - y[i])
    rmse, rmse0 = np.sqrt(np.mean(np.square(loo))), np.sqrt(np.mean(np.square(base)))
    pred = X1 @ beta
    n_all = df[["cars_near", "cars_far", "heavy"]].sum(axis=1)
    r = np.corrcoef(n_all, df.leq)[0, 1]
    rep.append(f"{len(df)} complete minutes. The minute's noise level (Leq) rises with the number of "
               f"vehicles in it (correlation **r = {r:.2f}**). Linear model: "
               "*Leq = base + a·(near-lane cars) + b·(far-lane cars) + c·(buses/trucks)*, R² = "
               f"{r2:.2f}.\n")
    rep.append(_md_table(["each extra vehicle in a minute adds", "dB", "95 % range"], table[1:]))
    rep.append(f"\nTested on minutes it was not trained on (leave-one-out): error **±{rmse:.1f} dB**, "
               f"vs. ±{rmse0:.1f} dB for just guessing the average minute"
               + (" - traffic explains part of the noise." if rmse < rmse0 else
                  " - not better yet; more minutes are needed.") + "\n")
    loud = df[df["max"] > 100]
    if len(loud):
        rep.append("\nMinutes with very loud short events (>100 dB(A); horn, siren, brakes or "
                   "something near the mic?). Check the video at these times:\n")
        rep.append(_md_table(["minute (local)", "loudest 125 ms", "vehicles"],
                             [[m.tz_convert("America/New_York").strftime("%H:%M"), f"{v:.1f} dB(A)",
                               int(n)] for m, v, n in zip(loud.minute, loud["max"], n_all[loud.index])]))
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(df.leq, pred, s=26, color=COLORS["car"], edgecolor="white", linewidth=0.8, zorder=3)
    lo, hi = min(df.leq.min(), pred.min()) - 0.5, max(df.leq.max(), pred.max()) + 0.5
    ax.plot([lo, hi], [lo, hi], color=INK2, linewidth=1.5, linestyle="--", label="perfect prediction")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    _style(ax, "Minute noise level: measured vs. from traffic", "measured Leq, dB(A)",
           "predicted Leq, dB(A)")
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, out, "fig6_minute_model.png")


# ====================================================================== 6a. mic-only counting
def detect_peaks(lv_s: pd.DataFrame, prominence: float):
    from scipy.signal import find_peaks
    t = lv_s.ts.values.astype("datetime64[ns]").astype(np.int64) / 1e9
    idx, _ = find_peaks(lv_s.laeq_db.values, prominence=prominence, distance=8)  # >= 1 s apart
    return t[idx]


def match(det, truth, tol=1.0):
    """Greedy one-to-one matching of times within ±tol s. Returns true positives."""
    used = np.zeros(len(truth), bool)
    tp = 0
    for d in det:
        j = np.searchsorted(truth, d)
        best, bdist = None, tol
        for k in (j - 2, j - 1, j, j + 1):
            if 0 <= k < len(truth) and not used[k] and abs(truth[k] - d) <= bdist:
                best, bdist = k, abs(truth[k] - d)
        if best is not None:
            used[best] = True
            tp += 1
    return tp, used


def part_mic_counter(ev, lv, out, rep):
    import matplotlib.pyplot as plt
    rep.append("## 6a. Counting vehicles with the microphone alone\n")
    sid = ev.session_id.value_counts().index[0]
    l = lv[lv.session_id == sid].reset_index(drop=True)
    e = ev[(ev.session_id == sid) & ev.vehicle_class.isin(MOTOR)]
    truth = np.sort(e.t_pass.values.astype("datetime64[ns]").astype(np.int64) / 1e9)
    half_t = l.ts.iloc[len(l) // 2]
    first, second = l[l.ts < half_t], l[l.ts >= half_t]
    h = half_t.value / 1e9

    def f1(seg, prom, lo, hi):
        tr = truth[(truth >= lo) & (truth < hi)]
        det = detect_peaks(seg, prom)
        tp, _ = match(det, tr)
        p, r = tp / max(len(det), 1), tp / max(len(tr), 1)
        return (2 * p * r / max(p + r, 1e-9)), p, r, len(det), len(tr)

    t_lo = l.ts.iloc[0].value / 1e9
    t_hi = l.ts.iloc[-1].value / 1e9 + 1
    proms = np.arange(1.0, 12.1, 0.5)
    best = max(proms, key=lambda p: f1(first, p, t_lo, h)[0])
    F, P, R, nd, nt = f1(second, best, h, t_hi)
    rep.append(f"A vehicle is counted when the dB(A) curve has a peak that stands out by at least "
               f"**{best:.1f} dB** (tuned on the first half of the recording, tested on the second half). "
               f"A peak counts as correct if a camera-detected vehicle passed within ±1 s.\n")
    rep.append(_md_table(["second half (unseen)", "value"], [
        ["vehicles seen by the camera", nt], ["peaks found by the microphone", nd],
        ["precision (peaks that were real vehicles)", f"{100 * P:.0f} %"],
        ["recall (vehicles the microphone caught)", f"{100 * R:.0f} %"], ["F1", f"{F:.2f}"]]))
    det_all = detect_peaks(l, best)
    _, used = match(det_all, truth)
    e_sorted = e.assign(tp=e.t_pass.values.astype("datetime64[ns]").astype(np.int64) / 1e9).sort_values("tp")
    e_sorted["caught"] = used
    rows = []
    for key, grp in list(e_sorted.groupby("lane")) + list(e_sorted.groupby("vehicle_class")):
        if key in ("unknown",):
            continue
        rows.append([key, len(grp), f"{100 * grp.caught.mean():.0f} %"])
    rep.append("\nWhich vehicles the microphone catches (whole recording):\n")
    rep.append(_md_table(["group", "vehicles", "caught by mic"], rows))
    rep.append("\nVehicles passing close together merge into one peak, and far-lane vehicles are "
               "quieter, so recall is the hard part.\n")
    rep.append("\n**Conclusion:** on a busy two-lane road, separate vehicles can't be counted reliably "
               "from loudness peaks alone (many peaks have other causes, and vehicles close together "
               "merge). The camera is needed for counting; the microphone measures the noise.\n")
    return None


# ====================================================================== 6b. classifier
def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path)) as w:
        fs, n, sw = w.getframerate(), w.getnframes(), w.getsampwidth()
        raw = np.frombuffer(w.readframes(n), np.uint8)
    if sw == 3:
        b = raw.reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = (v ^ 0x800000) - 0x800000
        return v.astype(np.float32) / 2 ** 23, fs
    return np.frombuffer(raw.tobytes(), "<i2").astype(np.float32) / 2 ** 15, fs


def mel_filterbank(fs, n_fft, n_mels=48, fmin=50, fmax=7500):
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700)  # noqa: E731
    mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)  # noqa: E731
    pts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2))
    bins = np.fft.rfftfreq(n_fft, 1 / fs)
    fb = np.zeros((n_mels, len(bins)))
    for i in range(n_mels):
        lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.clip(np.minimum((bins - lo) / (c - lo), (hi - bins) / (hi - c)), 0, None)
    return fb


_FB = {}


def clip_features(x: np.ndarray, fs: int, center_s: float = 3.0) -> np.ndarray:
    """Spectral 'fingerprint' of the middle 3 s of a clip (vehicle passing):
    48 mel-band levels (mean) + their variation (std) + 8 overall shape numbers."""
    n = len(x)
    c = int(center_s * fs)
    x = x[max(0, n // 2 - c // 2): n // 2 + c // 2]
    x = x - x.mean()
    n_fft, hop = 1024, 256
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop] * np.hanning(n_fft)
    P = np.abs(np.fft.rfft(frames, axis=1)) ** 2 + 1e-12
    if (fs, n_fft) not in _FB:
        _FB[(fs, n_fft)] = mel_filterbank(fs, n_fft)
    M = 10 * np.log10(P @ _FB[(fs, n_fft)].T + 1e-12)            # frames x mels (dB)
    freqs = np.fft.rfftfreq(n_fft, 1 / fs)
    centroid = (P * freqs).sum(1) / P.sum(1)
    cum = np.cumsum(P, 1) / P.sum(1, keepdims=True)
    rolloff = freqs[np.argmax(cum >= 0.85, axis=1)]
    flat = np.exp(np.mean(np.log(P), 1)) / P.mean(1)
    energy = 10 * np.log10(P.sum(1))
    low = P[:, freqs < 250].sum(1) / P.sum(1)
    shape = [centroid.mean() / 1000, centroid.std() / 1000, rolloff.mean() / 1000,
             np.log10(flat.mean() + 1e-12), np.percentile(energy, 90) - np.percentile(energy, 10),
             energy.max(), low.mean(), low.std()]
    return np.concatenate([M.mean(0), M.std(0), shape])


def yamnet_embeddings(waves: list[np.ndarray]) -> np.ndarray:   # optional (--yamnet)
    import tensorflow as tf
    import tensorflow_hub as hub
    model = hub.load("https://tfhub.dev/google/yamnet/1")
    out = []
    for x in waves:
        _, emb, _ = model(tf.constant(x, tf.float32))
        out.append(emb.numpy().mean(0))
    return np.array(out)


def block_folds(times: np.ndarray, k: int = 5) -> np.ndarray:
    """Split the recording into k contiguous time blocks (one fold each)."""
    order = np.argsort(times)
    fold = np.empty(len(times), int)
    for f, idx in enumerate(np.array_split(order, k)):
        fold[idx] = f
    return fold


def evaluate(make_model, X, y, folds, train_mask=None):
    from sklearn.base import clone  # noqa: F401
    proba = np.full(len(y), np.nan)
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        if train_mask is not None:
            tr &= train_mask
        if len(np.unique(y[tr])) < 2:
            continue
        m = make_model()
        m.fit(X[tr], y[tr])
        proba[te] = m.predict_proba(X[te])[:, 1]
    return proba


def scores(y, proba, thr=0.5):
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
    ok = ~np.isnan(proba)
    y, p = y[ok], proba[ok]
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"n": int(ok.sum()), "heavy": int(y.sum()),
            "balanced_acc": balanced_accuracy_score(y, pred),
            "recall_heavy": tp / max(tp + fn, 1), "precision_heavy": tp / max(tp + fp, 1),
            "auc": roc_auc_score(y, p) if len(np.unique(y)) == 2 else float("nan"),
            "cm": (tn, fp, fn, tp)}


def part_classifier(ev, cl, clips_dir: Path, out, rep, use_yamnet: bool, seed: int = 0):
    import matplotlib.pyplot as plt
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rep.append("## 6b. Sound-only classifier: car vs. heavy vehicle (bus/truck)\n")
    d = cl.merge(ev[["event_uuid", "vehicle_class", "t_pass", "isolated", "peak_db", "lane"]],
                 on="event_uuid", how="inner")
    d = d[d.vehicle_class.isin(["car", "bus", "truck"])].copy()
    d["path"] = [clips_dir / os.path.basename(p) for p in d.file_path]
    d = d[[p.exists() for p in d.path]].reset_index(drop=True)
    if d.empty:
        rep.append("No clips found.\n")
        return None
    waves, feats = [], []
    for p in d.path:
        x, fs = read_wav(p)
        waves.append(x)
        feats.append(clip_features(x, fs))
    X = np.array(feats)
    y = d.vehicle_class.isin(HEAVY).astype(int).values
    times = d.t_pass.values.astype("datetime64[ns]").astype(np.int64) / 1e9
    folds = block_folds(times, 5)
    iso = d.isolated.values

    rep.append(f"{len(d)} vehicle clips labelled by the camera: {int((y == 0).sum())} cars, "
               f"**{int(y.sum())} buses/trucks** ({int(y[iso].sum())} of them isolated). "
               "The model hears 3 s of sound around the moment the vehicle passed, turned into a "
               "spectral fingerprint (48 frequency bands). It is trained and tested with **5 time "
               "blocks**: train on 4 blocks, test on the 5th, repeat.\n")
    if y.sum() < 5:
        rep.append("Too few heavy vehicles to train. Collect more sessions.\n")
        return None

    models = {
        "always 'car' (baseline)": (lambda: DummyClassifier(strategy="most_frequent"), X),
        "loudness only (peak dB)": (lambda: make_pipeline(StandardScaler(), LogisticRegression(
            class_weight="balanced", max_iter=2000)), d[["peak_db"]].fillna(d.peak_db.median()).values),
        "spectral fingerprint + logistic regression": (lambda: make_pipeline(
            StandardScaler(), LogisticRegression(C=0.05, class_weight="balanced", max_iter=5000)), X),
        "spectral fingerprint + random forest": (lambda: RandomForestClassifier(
            n_estimators=400, min_samples_leaf=2, class_weight="balanced_subsample",
            random_state=seed), X),
    }
    if use_yamnet:
        E = yamnet_embeddings(waves)
        models["YAMNet embeddings + logistic regression"] = (lambda: make_pipeline(
            StandardScaler(), LogisticRegression(C=0.05, class_weight="balanced", max_iter=5000)), E)

    rows, results = [], {}
    for name, (mk, feats_) in models.items():
        p = evaluate(mk, feats_, y, folds)
        s = scores(y, p)
        si = scores(y[iso], p[iso])
        results[name] = (p, s)
        rows.append([name, f"{s['balanced_acc']:.2f}", f"{100 * s['recall_heavy']:.0f} %",
                     f"{100 * s['precision_heavy']:.0f} %", f"{s['auc']:.2f}",
                     f"{si['balanced_acc']:.2f}"])
    rep.append(_md_table(["model", "balanced accuracy", "heavy found (recall)",
                          "heavy correct (precision)", "AUC", "bal. acc. (isolated only)"], rows))
    rep.append("\n*Balanced accuracy* averages the hit rate for cars and for heavy vehicles, so "
               "always answering 'car' scores 0.50. *AUC* = chance that a random heavy vehicle gets "
               "a higher score than a random car (0.5 = guessing, 1.0 = perfect).\n")
    lr_name = "spectral fingerprint + logistic regression"
    lane_rows = []
    for lane in ["near", "far"]:
        m = (d.lane == lane).values
        if y[m].sum() >= 4 and (y[m] == 0).sum() >= 4:
            p = evaluate(models[lr_name][0], X[m], y[m], block_folds(times[m], 5))
            s = scores(y[m], p)
            lane_rows.append([f"{lane} lane only", int(m.sum()), int(y[m].sum()),
                              f"{s['balanced_acc']:.2f}", f"{s['auc']:.2f}"])
    if lane_rows:
        rep.append("\nSame model trained and tested on one lane at a time (the near lane is much "
                   "louder at the microphone):\n")
        rep.append(_md_table(["data", "clips", "heavy", "balanced accuracy", "AUC"], lane_rows))
    best_name = max((n for n in results if "baseline" not in n), key=lambda n: results[n][1]["auc"])
    tn, fp, fn, tp = results[best_name][1]["cm"]
    rep.append(f"\nBest model: **{best_name}**. Confusion table (all test blocks together):\n")
    rep.append(_md_table(["", "predicted car", "predicted heavy"],
                         [["actual car", tn, fp], ["actual heavy", fn, tp]]))

    # learning curve: how many heavy training clips does it need?
    mk, feats_ = models[best_name]
    heavy_idx = np.where(y == 1)[0]
    rng = np.random.default_rng(seed)
    sizes = [s for s in (2, 4, 6, 8, 12, 16, 20) if s < len(heavy_idx)] + [len(heavy_idx)]
    curve = []
    for s in sizes:
        aucs = []
        for _ in range(20 if s < len(heavy_idx) else 1):
            keep = np.ones(len(y), bool)
            drop = rng.choice(heavy_idx, len(heavy_idx) - s, replace=False) if s < len(heavy_idx) else []
            keep[drop] = False
            p = evaluate(mk, feats_, y, folds, train_mask=keep)
            aucs.append(scores(y, p)["auc"])
        curve.append((s * 4 / 5, np.nanmean(aucs), np.nanstd(aucs)))
    rep.append("\nLearning curve (how the AUC grows with more heavy-vehicle training clips):\n")
    rep.append(_md_table(["heavy clips used for training (≈)", "AUC (mean)", "spread"],
                         [[f"{a:.0f}", f"{b:.2f}", f"±{c:.2f}"] for a, b, c in curve]))
    still_rising = len(curve) > 2 and curve[-1][1] - curve[-3][1] > 0.02
    rep.append("\nThe curve is " + ("**still rising**: more bus/truck clips should still improve the model."
                                    if still_rising else "**flattening**: more data would help only a little.")
               + "\n")

    fig, ax = plt.subplots(figsize=(6, 3.8))
    xs, m, s = zip(*curve)
    m, s = np.array(m), np.array(s)
    ax.fill_between(xs, m - s, m + s, color=COLORS["car"], alpha=0.15, linewidth=0)
    ax.plot(xs, m, color=COLORS["car"], linewidth=2, marker="o", markersize=5, label=best_name)
    ax.axhline(0.5, color=INK2, linestyle="--", linewidth=1.2, label="guessing")
    ax.set_ylim(0.4, 1.0)
    _style(ax, "Learning curve: car vs. heavy vehicle, from sound only",
           "heavy-vehicle clips used for training", "AUC on unseen time blocks")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    return _save(fig, out, "fig7_classifier_learning_curve.png")


# ====================================================================== helpers / main
def _md_table(header, rows) -> str:
    s = "| " + " | ".join(map(str, header)) + " |\n| " + " | ".join("---" for _ in header) + " |\n"
    return s + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="results", help="folder with export/ and clips/")
    ap.add_argument("--out", default="analysis_out")
    ap.add_argument("--session", default=None, help="only sessions whose notes contain this text")
    ap.add_argument("--min-vehicles", type=int, default=50, help="skip short test sessions")
    ap.add_argument("--hand-counts", default=None, help="CSV: start_local,end_local,cars,heavy")
    ap.add_argument("--yamnet", action="store_true", help="also try YAMNet (needs tensorflow + internet)")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    se, ev, lv, cl, st = load(data, args.session, args.min_vehicles)
    ev = add_vehicle_noise(ev, lv)
    ev.to_csv(out / "vehicles_with_noise.csv", index=False)

    rep = ["# Street Noise Monitor - analysis report\n",
           f"Sessions: {', '.join(se.notes.fillna('?'))}\n"]
    figs = []
    part_summary(se, ev, lv, st, rep)
    figs += [fig_traffic(ev, out), fig_timeline(ev, lv, out)]
    rep.append(f"\n![traffic]({figs[0]})\n\n![timeline]({figs[1]})\n")
    part_hand_counts(ev, Path(args.hand_counts) if args.hand_counts else None, rep)
    f = part_alignment(ev, lv, out, rep)
    rep.append(f"\n![alignment]({f})\n")
    f = part_loudness(ev, out, rep)
    rep.append(f"\n![loudness]({f})\n")
    f = part_regression(ev, out, rep)
    rep.append(f"\n![regression]({f})\n")
    f = part_minute_model(ev, lv, out, rep)
    rep.append(f"\n![minute model]({f})\n")
    part_mic_counter(ev, lv, out, rep)
    f = part_classifier(ev, cl, data / "clips", out, rep, args.yamnet)
    if f:
        rep.append(f"\n![learning curve]({f})\n")
    rep.append("\n---\nGenerated by `analysis/analyze.py`. Per-vehicle table: `vehicles_with_noise.csv`.\n")
    (out / "report.md").write_text("\n".join(rep))
    print("\n".join(rep))
    print(f"\nWrote {out / 'report.md'} and {len(list(out.glob('*.png')))} figures.")


if __name__ == "__main__":
    main()
