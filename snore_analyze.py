"""Cross snoring and night-time noises with Garmin sleep data (stages, SpO2, HR, movement, breathing).

Snoring input, any of:
  * loudness CSVs written by snore_record.py           (snore/*.csv, default)
  * an events CSV from any app or written by hand, with columns
        start,end            e.g. 2025-01-17T02:10:00,2025-01-17T02:15:00
     or start,duration_s     (times in local time)

Garmin input: the latest exports/csv_* folder from garmin_exporter.py
(export the night first:  uv run garmin_exporter.py --start <date> --end <date>).

Usage:
    uv run snore_analyze.py
    uv run snore_analyze.py --snore snore/2025-01-16_2300.csv
    uv run snore_analyze.py --events mis_ronquidos.csv
    uv run snore_analyze.py --garmin exports/csv_2025-01-01_2025-01-17 --threshold 8

Output (snore/analysis/):
    nights.csv     one row per night: snoring minutes, per stage, SpO2 / HR while snoring vs not
    episodes.csv   every snoring episode with its sleep stage, SpO2 drop, HR change, movement
    noises.csv     every other loud noise while asleep (knocks, doors, neighbours...) and whether
                   you reacted: woke up, sleep got lighter, or HR jump + movement
    minutes.csv    minute-by-minute timeline (stage, SpO2, HR, breathing, movement, snoring)
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

STAGES = {0: "deep", 1: "light", 2: "rem", 3: "awake"}


# --------------------------------------------------------------------------- #
# Snoring from loudness logs
# --------------------------------------------------------------------------- #
def detect_snoring(loud: pd.DataFrame, threshold_db: float, min_low_ratio: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Find snore bursts (loud, low-pitched 0.3-4 s sounds) and group rhythmic ones into episodes.

    Snoring repeats with each breath, so an episode is >= 3 bursts whose onsets are
    2-12 s apart. Isolated noises (a door, a car, talking) don't form episodes.
    """
    df = loud.sort_values("time").set_index("time")
    background = df.db.rolling("10min", min_periods=20).quantile(0.2)
    is_loud = (df.db > background + threshold_db) & (df.low_ratio >= min_low_ratio)

    runs = (is_loud != is_loud.shift()).cumsum()[is_loud]
    bursts = []
    for _, r in runs.groupby(runs):
        s, e = r.index[0], r.index[-1] + pd.Timedelta(seconds=0.5)
        dur = (e - s).total_seconds()
        if 0.3 <= dur <= 4:
            bursts.append({"start": s, "end": e, "peak_db": df.db.loc[r.index].max()})
    bursts = pd.DataFrame(bursts, columns=["start", "end", "peak_db"])

    episodes, current = [], []
    for b in bursts.itertuples():
        if current and not (2 <= (b.start - current[-1].start).total_seconds() <= 12):
            if len(current) >= 3:
                episodes.append(current)
            current = []
        current.append(b)
    if len(current) >= 3:
        episodes.append(current)

    ep = pd.DataFrame(
        [{"start": c[0].start, "end": c[-1].end, "bursts": len(c),
          "peak_db": max(x.peak_db for x in c),
          "loudness_above_bg_db": round(max(x.peak_db for x in c) - background.asof(c[0].start), 1)}
         for c in episodes],
        columns=["start", "end", "bursts", "peak_db", "loudness_above_bg_db"],
    )
    return bursts, ep


def recording_spans(loud: pd.DataFrame, max_gap_s: float = 10) -> list[tuple]:
    """Continuous recorded stretches; a jump > max_gap_s (Mac asleep, mic lost) splits them."""
    t = loud.time.sort_values().reset_index(drop=True)
    if t.empty:
        return []
    cut = t.diff() > pd.Timedelta(seconds=max_gap_s)
    return [(g.iloc[0], g.iloc[-1]) for _, g in t.groupby(cut.cumsum())]


def load_loudness(paths: list[Path]) -> pd.DataFrame:
    frames = [pd.read_csv(p, parse_dates=["time"]) for p in paths]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["time", "db", "low_ratio"])


def load_events(path: Path) -> pd.DataFrame:
    ev = pd.read_csv(path)
    ev.columns = [c.strip().lower() for c in ev.columns]
    ev["start"] = pd.to_datetime(ev["start"])
    if "end" in ev:
        ev["end"] = pd.to_datetime(ev["end"])
    elif "duration_s" in ev:
        ev["end"] = ev.start + pd.to_timedelta(ev.duration_s, unit="s")
    else:
        sys.exit("Events CSV needs columns start,end or start,duration_s")
    ev["bursts"] = np.nan
    return ev[["start", "end", "bursts"]]


# --------------------------------------------------------------------------- #
# Other noises (neighbours, doors, knocks, traffic...)
# --------------------------------------------------------------------------- #
def detect_noises(loud: pd.DataFrame, snore_eps: pd.DataFrame, threshold_db: float) -> pd.DataFrame:
    """Loud sounds that are NOT part of a snoring episode, merged when < 3 s apart."""
    df = loud.sort_values("time").set_index("time")
    background = df.db.rolling("10min", min_periods=20).quantile(0.2)
    above = df.db - background
    is_loud = above > threshold_db
    for e in snore_eps.itertuples():
        is_loud[(is_loud.index >= e.start - pd.Timedelta("1s")) & (is_loud.index <= e.end + pd.Timedelta("1s"))] = False
    times = is_loud.index[is_loud.values]
    if len(times) == 0:
        return pd.DataFrame(columns=["start", "end", "duration_s", "above_bg_db", "low_ratio", "impulsive_db", "kind"])

    groups = (pd.Series(times).diff() > pd.Timedelta("3s")).cumsum()
    rows = []
    for _, g in pd.Series(times).groupby(groups.values):
        s, e = g.iloc[0], g.iloc[-1] + pd.Timedelta("0.5s")
        seg = df.loc[s:g.iloc[-1]]
        dur = (e - s).total_seconds()
        imp = float((seg.peak_db - seg.db).max()) if "peak_db" in seg else np.nan
        low = float(seg.low_ratio.mean())
        if dur <= 2 and (np.isnan(imp) or imp >= 12):
            kind = "golpe / portazo"
        elif dur <= 2:
            kind = "ruido corto"
        elif dur >= 20:
            kind = "ruido continuo (voces, música, tráfico)" if low < 0.6 else "ruido grave continuo (música, bajos, motor)"
        else:
            kind = "ruido intermitente"
        rows.append({"start": s, "end": e, "duration_s": round(dur, 1),
                     "above_bg_db": round(float(above.loc[s:g.iloc[-1]].max()), 1),
                     "low_ratio": round(low, 2), "impulsive_db": round(imp, 1) if not np.isnan(imp) else None,
                     "kind": kind})
    return pd.DataFrame(rows)


def arousal_at(minutes: pd.DataFrame, t: pd.Timestamp) -> dict | None:
    """Did the body react in the 3 minutes after t? Uses Garmin stage, HR and movement."""
    t0 = t.floor("min")
    before = minutes[(minutes.index >= t0 - pd.Timedelta("6min")) & (minutes.index < t0)]
    after = minutes[(minutes.index >= t0) & (minutes.index <= t0 + pd.Timedelta("3min"))]
    if before.empty or after.empty:
        return None
    stage_now = minutes.stage.asof(t0) if t0 >= minutes.index[0] else None
    depth = {"deep": 3, "rem": 2, "light": 1, "awake": 0}
    d_now = depth.get(stage_now)
    d_after = min((depth.get(x, 9) for x in after.stage if x in depth), default=None)
    woke = d_after == 0 and d_now != 0
    lightened = d_now is not None and d_after is not None and d_after < d_now and not woke
    hr_jump = (after.hr.max() - before.hr.mean()) if "hr" in minutes else np.nan
    has_mv = "movement_high" in minutes
    def high(t):
        return bool(minutes.movement_high.get(t, False)) if has_mv else False
    moved = bool(after.movement_high.any()) if has_mv else False
    moved_before = high(t0 - pd.Timedelta("1min"))
    moved_at = high(t0)
    hr_up = bool(hr_jump >= 8) if not np.isnan(hr_jump) else False
    return {
        "moved_same_minute": moved_at,
        "stage_at_noise": stage_now,
        "woke_up": woke,
        "sleep_lightened": lightened,
        "hr_jump": round(float(hr_jump), 1) if not np.isnan(hr_jump) else None,
        "moved_after": moved,
        "moved_before": moved_before,
        "reaction": woke or lightened or (hr_up and moved),
    }


def describe_noises(noises: pd.DataFrame, minutes: pd.DataFrame, profiles: dict | None = None) -> pd.DataFrame:
    profiles = profiles or {}
    rows = []
    for n in noises.itertuples(index=False):
        m = minutes[(minutes.index >= n.start.floor("min") - pd.Timedelta("10min")) &
                    (minutes.index <= n.start.floor("min") + pd.Timedelta("5min"))]
        if m.empty or n.start < minutes.index[0] or n.start > minutes.index[-1]:
            continue
        here = minutes.loc[minutes.index.asof(n.start)]
        if not here.recorded or pd.isna(here.stage) or here.stage == "awake":
            continue  # only noises while asleep
        a = arousal_at(m, n.start)
        if a is None:
            continue
        prof = profiles.get(here.night)
        moving = a["moved_before"] or a["moved_same_minute"]
        # Yours if you were moving and it sounds like your pre-sleep rustling. Without a
        # profile, only trust "you moved BEFORE the sound".
        mine = moving and looks_like_you(n, prof) if prof else a["moved_before"]
        if mine:
            verdict = "ruido tuyo (movimiento en la cama)"
        else:
            verdict = ("te despertó" if a["woke_up"] else "aligeró el sueño" if a["sleep_lightened"]
                       else "reacción (pulso + movimiento)" if a["reaction"] else "sin reacción")
        rows.append({"night": here.night, **n._asdict(), **a,
                     "source": "tú" if mine else "externo", "verdict": verdict})
    return pd.DataFrame(rows)


def baseline_reaction_rate(minutes: pd.DataFrame, avoid: list[pd.Timestamp], n: int = 400, seed: int = 0) -> float | None:
    """Same reaction test at random asleep moments away from any noise: the chance level."""
    asleep = minutes[minutes.recorded & minutes.stage.notna() & (minutes.stage != "awake")]
    if asleep.empty:
        return None
    avoid_idx = pd.DatetimeIndex(avoid).floor("min") if avoid else pd.DatetimeIndex([])
    rng = np.random.default_rng(seed)
    hits = total = 0
    for t in rng.choice(asleep.index.values, size=min(n, len(asleep)), replace=False):
        t = pd.Timestamp(t)
        if len(avoid_idx) and (abs(avoid_idx - t) <= pd.Timedelta("5min")).any():
            continue
        night = minutes[minutes.night == asleep.loc[t, "night"]]
        a = arousal_at(night, t)
        if a:
            total += 1
            hits += a["reaction"]
    return round(100 * hits / total, 1) if total else None


# --------------------------------------------------------------------------- #
# Auto-calibration
# --------------------------------------------------------------------------- #
def auto_threshold(loud: pd.DataFrame, k: float = 6, lo: float = 6, hi: float = 20) -> float:
    """dB above background that counts as 'loud' for THIS room and THIS night.

    Uses the night's own background fluctuation (robust std of dB minus the rolling
    background): a noisy room or a fan raises the bar, a silent room lowers it."""
    df = loud.sort_values("time").set_index("time")
    delta = (df.db - df.db.rolling("10min", min_periods=20).quantile(0.2)).dropna()
    if delta.empty:
        return 10.0
    med = delta.median()
    sigma = 1.4826 * (delta - med).abs().median()
    return float(np.clip(med + k * sigma, lo, hi))


def movement_profile(pre_noises: pd.DataFrame) -> dict | None:
    """What YOUR sounds look like (blankets, turning over), learnt from the time between
    starting the recording and falling asleep. Needs at least 5 sounds to be useful."""
    if len(pre_noises) < 5:
        return None
    imp = pre_noises.impulsive_db.dropna()
    return {
        "n": len(pre_noises),
        "duration_p90": float(pre_noises.duration_s.quantile(0.9)),
        "above_bg_p90": float(pre_noises.above_bg_db.quantile(0.9)),
        "impulsive_p90": float(imp.quantile(0.9)) if len(imp) else None,
    }


def looks_like_you(n, profile: dict | None) -> bool:
    if not profile:
        return False
    if n.duration_s > profile["duration_p90"] * 1.2 or n.above_bg_db > profile["above_bg_p90"] + 3:
        return False
    if profile["impulsive_p90"] is not None and n.impulsive_db is not None and not pd.isna(n.impulsive_db):
        return n.impulsive_db <= profile["impulsive_p90"] + 3
    return True


# --------------------------------------------------------------------------- #
# Garmin
# --------------------------------------------------------------------------- #
def local(s: pd.Series) -> pd.Series:
    """'2025-01-16T01:01:00+01:00' -> naive local datetime."""
    return pd.to_datetime(s.astype(str).str[:19])


def load_garmin(folder: Path, tz) -> dict[str, pd.DataFrame]:
    g = {}
    lv = pd.read_csv(folder / "sleep__sleepLevels.csv")
    g["levels"] = pd.DataFrame({"date": lv.date, "start": local(lv.startGMT_local), "end": local(lv.endGMT_local),
                                "stage": lv.activityLevel.map(STAGES)})

    def series(name, tcol, vcol, out, gmt=False):
        p = folder / f"{name}.csv"
        if not p.exists():
            return
        d = pd.read_csv(p)
        if gmt:  # naive GMT string -> local
            t = pd.to_datetime(d[tcol]).dt.tz_localize("UTC").dt.tz_convert(tz).dt.tz_localize(None)
        else:
            t = local(d[tcol])
        g[out] = pd.Series(d[vcol].values, index=t).sort_index()

    series("sleep__wellnessEpochSPO2DataDTOList", "epochTimestamp", "spo2Reading", "spo2", gmt=True)
    series("sleep__sleepHeartRate", "startGMT_local", "value", "hr")
    series("sleep__sleepMovement", "startGMT_local", "activityLevel", "movement")
    series("sleep__wellnessEpochRespirationDataDTOList", "startTimeGMT_local", "respirationValue", "resp")
    series("sleep__sleepStress", "startGMT_local", "value", "stress")
    return g


def latest_export(base: Path) -> Path | None:
    dirs = sorted(base.glob("csv_*"), key=lambda p: p.stat().st_mtime)
    return dirs[-1] if dirs else None


# --------------------------------------------------------------------------- #
# Cross
# --------------------------------------------------------------------------- #
def build_minutes(g, episodes: pd.DataFrame, bursts: pd.DataFrame, rec_spans: list[tuple]) -> pd.DataFrame:
    rows = []
    for date, lv in g["levels"].groupby("date"):
        start, end = lv.start.min().floor("min"), lv.end.max().ceil("min")
        # Only nights covered by a recording (or by the events file).
        if not any(s < end and e > start for s, e in rec_spans):
            continue
        idx = pd.date_range(start, end, freq="1min", inclusive="left")
        m = pd.DataFrame(index=idx)
        m["night"] = date
        m["stage"] = None
        for r in lv.itertuples():
            m.loc[(m.index >= r.start) & (m.index < r.end), "stage"] = r.stage
        for k in ("spo2", "hr", "movement", "resp", "stress"):
            if k in g:
                s = g[k][~g[k].index.duplicated()]
                m[k] = s.reindex(idx, method="nearest", tolerance=pd.Timedelta("2min")).values
        if "movement" in m:
            # "You moved" = above this night's own 90th percentile while asleep (self-calibrating).
            sl = m.movement[m.stage.notna() & (m.stage != "awake")]
            m["movement_high"] = m.movement > (sl.quantile(0.9) if sl.notna().any() else np.inf)
        m["recorded"] = False
        for s, e in rec_spans:
            m.loc[(m.index >= s.floor("min")) & (m.index < e), "recorded"] = True
        m["snoring"] = False
        for e in episodes.itertuples():
            m.loc[(m.index >= e.start.floor("min")) & (m.index < e.end), "snoring"] = True
        if len(bursts):
            m["snore_bursts"] = bursts.start.dt.floor("min").value_counts().reindex(idx, fill_value=0).values
        rows.append(m)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows)
    out.index.name = "time"
    return out


def describe_episodes(episodes: pd.DataFrame, minutes: pd.DataFrame) -> pd.DataFrame:
    out = []
    for e in episodes.itertuples():
        win = minutes[(minutes.index >= e.start.floor("min")) & (minutes.index < e.end)]
        if win.empty:
            continue
        before = minutes[(minutes.index >= e.start - pd.Timedelta("10min")) & (minutes.index < e.start.floor("min"))]
        after = minutes[(minutes.index >= e.end) & (minutes.index < e.end + pd.Timedelta("5min"))]
        out.append({
            "night": win.night.iloc[0],
            "start": e.start.round("s"), "end": e.end.round("s"),
            "duration_min": round((e.end - e.start).total_seconds() / 60, 1),
            "bursts": e.bursts,
            "stage": win.stage.mode().iloc[0] if win.stage.notna().any() else None,
            "spo2_before": round(before.spo2.median(), 1) if "spo2" in before else None,
            "spo2_min": win.spo2.min() if "spo2" in win else None,
            "spo2_drop": round(before.spo2.median() - win.spo2.min(), 1) if "spo2" in win else None,
            "hr_before": round(before.hr.mean(), 1) if "hr" in before else None,
            "hr_max_during_after": pd.concat([win.hr, after.hr]).max() if "hr" in win else None,
            "movement_during": round(win.movement.mean(), 2) if "movement" in win else None,
            "movement_after": round(after.movement.mean(), 2) if "movement" in after else None,
            "resp_during": round(win.resp.mean(), 1) if "resp" in win else None,
            "loudness_above_bg_db": getattr(e, "loudness_above_bg_db", None),
        })
    return pd.DataFrame(out)


def summarize(minutes: pd.DataFrame, eps: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for night, m in minutes.groupby("night"):
        m = m[m.recorded & m.stage.notna()]
        asleep = m[m.stage != "awake"]
        sn, no = asleep[asleep.snoring], asleep[~asleep.snoring]
        r = {
            "night": night,
            "recorded_sleep_min": len(asleep),
            "snoring_min": len(sn),
            "snoring_pct": round(100 * len(sn) / max(len(asleep), 1), 1),
            "episodes": int((eps.night == night).sum()) if len(eps) else 0,
            "first_snore": sn.index.min().strftime("%H:%M") if len(sn) else None,
        }
        for st in ("light", "deep", "rem"):
            in_st = asleep[asleep.stage == st]
            r[f"snoring_pct_in_{st}"] = round(100 * in_st.snoring.mean(), 1) if len(in_st) else None
        for k in ("spo2", "hr", "resp", "movement"):
            if k in m:
                r[f"{k}_snoring"] = round(sn[k].mean(), 1) if len(sn) else None
                r[f"{k}_not_snoring"] = round(no[k].mean(), 1) if len(no) else None
        if "spo2" in m:
            r["spo2_lt90_min_snoring"] = int((sn.spo2 < 90).sum())
            r["spo2_lt90_min_not_snoring"] = int((no.spo2 < 90).sum())
        if len(sn):
            r["snoring_by_hour"] = " ".join(f"{h:02d}h:{n}" for h, n in sn.groupby(sn.index.hour).size().items())
        rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description="Cross snoring with Garmin sleep data.")
    p.add_argument("--snore", nargs="*", type=Path, help="Loudness CSV(s) from snore_record.py (default: snore/*.csv)")
    p.add_argument("--events", type=Path, help="Snore events CSV (start,end or start,duration_s) instead of recordings")
    p.add_argument("--garmin", type=Path, help="Garmin CSV folder (default: newest exports/csv_*)")
    p.add_argument("--out", type=Path, default=Path("snore/analysis"))
    p.add_argument("--threshold", type=float, help="dB above background for a snore burst (default: auto per night)")
    p.add_argument("--min-low-ratio", type=float, default=0.5, help="Min share of energy in 60-500 Hz (default 0.5)")
    p.add_argument("--noise-threshold", type=float, help="dB above background for a noise (default: auto per night)")
    p.add_argument("--tz", help="Timezone of your Garmin data (default: this computer's)")
    a = p.parse_args()

    tz = a.tz or datetime.now().astimezone().tzinfo
    garmin = a.garmin or latest_export(Path("exports"))
    if not garmin or not (garmin / "sleep__sleepLevels.csv").exists():
        sys.exit("No Garmin export found. Run garmin_exporter.py for the nights you recorded first.")

    if a.events:
        episodes = load_events(a.events)
        bursts = pd.DataFrame(columns=["start", "end", "peak_db"])
        noises = pd.DataFrame()
        spans = [(episodes.start.min() - pd.Timedelta("12h"), episodes.end.max() + pd.Timedelta("12h"))]
    else:
        paths = a.snore or sorted(Path("snore").glob("*.csv"))
        if not paths:
            sys.exit("No recordings in snore/. Record a night with snore_record.py or pass --events.")
        loud = load_loudness(paths)
        spans = recording_spans(loud)

    g = load_garmin(garmin, tz)
    calib, profiles = [], {}
    if not a.events:
        # Calibrate and detect night by night, using Garmin to know when you fell asleep.
        all_b, all_e, all_n = [], [], []
        for night, lv in g["levels"].groupby("date"):
            s0, e0 = lv.start.min(), lv.end.max()
            part = loud[(loud.time >= s0 - pd.Timedelta("4h")) & (loud.time <= e0 + pd.Timedelta("1h"))]
            if part.empty:
                continue
            asleep = part[(part.time >= s0) & (part.time <= e0)]
            thr_snore = a.threshold if a.threshold is not None else auto_threshold(asleep if len(asleep) > 600 else part, k=5)
            thr_noise = a.noise_threshold if a.noise_threshold is not None else auto_threshold(asleep if len(asleep) > 600 else part)
            b, ep = detect_snoring(part, thr_snore, a.min_low_ratio)
            nz_all = detect_noises(part, ep, thr_noise)
            pre = nz_all[nz_all.start < s0] if len(nz_all) else nz_all
            profiles[night] = movement_profile(pre)
            rec_start = part.time.min()
            calib.append({
                "night": night, "recording_start": rec_start.strftime("%H:%M"),
                "fell_asleep": s0.strftime("%H:%M"),
                "min_to_fall_asleep": round((s0 - rec_start).total_seconds() / 60) if rec_start < s0 else None,
                "pre_sleep_sounds": len(pre),
                "snore_threshold_db": round(thr_snore, 1), "noise_threshold_db": round(thr_noise, 1),
                "auto": a.threshold is None or a.noise_threshold is None,
                "movement_profile": profiles[night],
            })
            all_b.append(b); all_e.append(ep); all_n.append(nz_all)
        # Recordings that don't fall inside any Garmin night (a daytime test, or a night not exported yet).
        windows = [(lv.start.min() - pd.Timedelta("4h"), lv.end.max() + pd.Timedelta("1h"))
                   for _, lv in g["levels"].groupby("date")]
        last_night = g["levels"].end.max()
        unmatched = []
        for f in paths:
            t = pd.read_csv(f, usecols=["time"], parse_dates=["time"]).time
            if t.empty or not any(((t >= w0) & (t <= w1)).any() for w0, w1 in windows):
                daytime = not t.empty and all(9 <= x.hour < 20 for x in (t.min(), t.max())) \
                    and (t.max() - t.min()) < pd.Timedelta("6h")
                why = ("daytime recording (a test?): only night recordings can be crossed with Garmin sleep"
                       if daytime else
                       "is after the last night in this Garmin export: export Garmin again including that date"
                       if not t.empty and t.min() > last_night else
                       "doesn't overlap any night in this Garmin export")
                unmatched.append(f)
                dur = (t.max() - t.min()).total_seconds() / 60 if len(t) else 0
                print(f"Skipped {Path(f).name} ({dur:.0f} min, from {t.min():%Y-%m-%d %H:%M}): {why}")
        if not calib:
            print(f"\nNothing to analyse: no recording overlaps a night in {garmin.name}.\n"
                  "Record a whole night (start when you go to bed) and export Garmin for that date.")
            sys.exit(2)
        bursts = pd.concat(all_b, ignore_index=True).drop_duplicates("start")
        episodes = pd.concat(all_e, ignore_index=True).drop_duplicates("start")
        noises = pd.concat(all_n, ignore_index=True).drop_duplicates("start")
    minutes = build_minutes(g, episodes, bursts, spans)
    if minutes.empty:
        sys.exit(f"The recordings don't overlap any night in {garmin}. Export that night with garmin_exporter.py.")
    eps = describe_episodes(episodes, minutes)
    nights = summarize(minutes, eps)
    nz = describe_noises(noises, minutes, profiles) if len(noises) else pd.DataFrame()
    base = baseline_reaction_rate(minutes, list(noises.start) + list(episodes.start)) if len(noises) else None
    if len(nz):
        ext = nz[nz.source == "externo"]
        agg = nz.groupby("night").agg(noises_while_asleep=("verdict", "size"),
                                      your_own_sounds=("source", lambda x: int((x == "tú").sum())))
        agg = agg.join(ext.groupby("night").agg(external_woke_you=("woke_up", "sum"),
                                                external_with_reaction=("reaction", "sum")))
        nights = nights.merge(agg, left_on="night", right_index=True, how="left")

    a.out.mkdir(parents=True, exist_ok=True)
    minutes.to_csv(a.out / "minutes.csv")
    eps.to_csv(a.out / "episodes.csv", index=False)
    if calib:
        cal = pd.DataFrame(calib)
        nights = nights.merge(cal.drop(columns=["movement_profile"]), on="night", how="left")
    nights.to_csv(a.out / "nights.csv", index=False)
    if len(nz):
        nz.to_csv(a.out / "noises.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"Garmin data: {garmin}\n")
    for r in nights.to_dict("records"):
        if r.get("snore_threshold_db") is not None:
            c = next(x for x in calib if x["night"] == r["night"])
            prof = c["movement_profile"]
            asleep_txt = (f", fell asleep {c['fell_asleep']} ({c['min_to_fall_asleep']} min later)"
                          if c["min_to_fall_asleep"] is not None else f", fell asleep {c['fell_asleep']} (before recording started)")
            print(f"Night {r['night']} calibration: recording from {c['recording_start']}{asleep_txt}; "
                  f"thresholds snore +{c['snore_threshold_db']} dB, noise +{c['noise_threshold_db']} dB"
                  + (" (auto)" if c["auto"] else ""))
            print(f"  Your sounds before sleeping: {c['pre_sleep_sounds']}"
                  + (f" -> learnt profile (<= {prof['duration_p90']:.1f}s, <= +{prof['above_bg_p90']:.0f} dB)" if prof
                     else " -> too few to learn your movement sounds (need 5); using Garmin movement only"))
        print(f"Night {r['night']}: {r['snoring_min']} min snoring of {r['recorded_sleep_min']} min asleep "
              f"({r['snoring_pct']}%), {r['episodes']} episodes, first at {r['first_snore']}")
        print(f"  % of each stage with snoring: light {r.get('snoring_pct_in_light')}  "
              f"deep {r.get('snoring_pct_in_deep')}  REM {r.get('snoring_pct_in_rem')}")
        if r.get("spo2_snoring") is not None:
            print(f"  SpO2 snoring {r['spo2_snoring']}% vs {r['spo2_not_snoring']}% not snoring; "
                  f"min <90%: {r['spo2_lt90_min_snoring']} snoring / {r['spo2_lt90_min_not_snoring']} not")
        if r.get("hr_snoring") is not None:
            print(f"  HR snoring {r['hr_snoring']} vs {r['hr_not_snoring']} bpm")
        if r.get("snoring_by_hour"):
            print(f"  by hour: {r['snoring_by_hour']}")
    if len(eps):
        big = eps[eps.spo2_drop >= 4]
        print(f"\nEpisodes with SpO2 drop >= 4%: {len(big)} of {len(eps)}")
    if len(nz):
        mine = nz[nz.source == "tú"]
        nz = nz[nz.source == "externo"]
        print(f"\nSounds while asleep: {len(nz) + len(mine)}  ({len(mine)} yours from moving in bed, {len(nz)} external)")
    if len(nz):
        rate = 100 * nz.reaction.mean()
        print(f"External noises: {len(nz)}  ->  {int(nz.woke_up.sum())} woke you, "
              f"{int(nz.reaction.sum())} with some reaction ({rate:.0f}%)")
        if base is not None:
            print(f"  Chance level (same test at random quiet moments): {base}%"
                  + ("  -> noises DO seem to disturb you" if rate >= base + 10 else
                     "  -> no clear effect of noise" if rate <= base + 5 else ""))
        print("  By type:")
        for k, g in nz.groupby("kind"):
            print(f"    {k:45s} {len(g):4d} noises, {100 * g.reaction.mean():3.0f}% with reaction")
        top = nz[nz.reaction].sort_values("above_bg_db", ascending=False).head(10)
        if len(top):
            print("  Loudest noises followed by a reaction:")
            for r in top.itertuples():
                print(f"    {r.start:%Y-%m-%d %H:%M:%S}  {r.kind:30s} +{r.above_bg_db} dB  "
                      f"{r.duration_s}s  stage {r.stage_at_noise}  -> {r.verdict}")
    print(f"\nFiles in {a.out}: nights.csv, episodes.csv, minutes.csv" + (", noises.csv" if len(nz) else ""))


if __name__ == "__main__":
    main()
