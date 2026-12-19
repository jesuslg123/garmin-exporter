"""Overnight sound logger for snoring and noise detection (Mac/PC microphone).

It does NOT keep the full audio: every 0.5 s it writes the loudness (dB) and
how much of the sound energy is low-pitched (60-500 Hz, where snoring lives) to
a CSV. Optionally it saves a few short WAV clips of loud moments so you can
check that what it detected really was snoring.

Usage (leave the laptop near the bed, plugged in, before going to sleep):
    uv run snore_record.py                 # stop with Ctrl+C in the morning
    uv run snore_record.py --clips 300     # also save clips of loud sounds to listen to later
    uv run snore_record.py --list-devices  # pick another mic with --device N

Then cross it with Garmin:  uv run snore_analyze.py
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import wave
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

SR = 16_000           # sample rate (Hz)
FRAME_S = 0.5         # analysis resolution (s)
FRAME = int(SR * FRAME_S)
PRE_S = 5             # audio kept before the sound that starts a clip (s)
POST_S = 5            # a clip ends this long after the last loud sound (s)
WARMUP_S = 10         # background needed before the first clip (s)
CHAIN_GAP_S = 10      # clips closer than this belong to the same burst of activity
CHAIN_S = 120         # after this much continuous activity (snoring), switch to sampling
SAMPLE_EVERY_S = 300  # while sampling: one clip every 5 minutes
QUIET_S = 60          # sampling ends after this long without loud sounds
RESERVE = 0.2         # share of the clip budget kept only for sharp knocks/clicks


class ClipCapture:
    """Decides which moments get an audio clip.

    * A loud sound opens a clip PRE_S before it; it grows while sounds continue and
      ends POST_S after the last one (max clip_max). No gap between clips.
    * Long continuous activity (snoring) switches to sampling: one clip every
      SAMPLE_EVERY_S, so 2 h of snoring doesn't use up the budget.
    * Sharp knocks / clicks / door slams ALWAYS get a clip, also while sampling, and
      RESERVE of the budget is kept for them.
    """

    def __init__(self, clip_dir: Path, max_clips: int, clip_db: float = 9, clip_max: float = 30):
        self.dir, self.max, self.clip_db, self.clip_max = clip_dir, max_clips, clip_db, clip_max
        self.background = collections.deque(maxlen=int(600 / FRAME_S))   # last 10 min of dB
        self.history = collections.deque(maxlen=int(PRE_S / FRAME_S))   # audio before a trigger
        self.pending: list[np.ndarray] | None = None
        self.kind = self.start = self.last_loud = None
        self.last_clip_end = self.chain_start = self.last_sample = self.last_any_loud = None
        self.sampling = False
        self.saved = self.saved_normal = self.saved_impulse = self.skipped = 0
        self._idx = None

    def classify(self, db: float, peak: float) -> tuple[bool, bool]:
        """(loud, impulse) for this frame, relative to the recent background."""
        if len(self.background) < WARMUP_S / FRAME_S:
            return False, False
        bg = float(np.percentile(self.background, 20))
        loud = db > bg + self.clip_db
        impulse = peak > bg + self.clip_db + 18 and (peak - db) >= 12
        return loud, impulse

    def feed(self, frame: np.ndarray, t: datetime, db: float, peak: float):
        loud, impulse = self.classify(db, peak)
        self.background.append(db)
        if loud or impulse:
            self.last_any_loud = t
        if self.sampling and (t - self.last_any_loud).total_seconds() >= QUIET_S:
            self.sampling, self.chain_start = False, None

        if self.pending is not None:
            self.pending.append(frame)
            if (impulse if self.kind == "impulse" else (loud or impulse)):
                self.last_loud = t
            dur = len(self.pending) * FRAME_S
            if (t - self.last_loud).total_seconds() >= POST_S or dur >= self.clip_max:
                self._write(t)
            return

        want = None
        if impulse and self.saved < self.max:
            want = "impulse"
        elif loud or impulse:
            if self.last_clip_end is None or (t - self.last_clip_end).total_seconds() > CHAIN_GAP_S:
                self.chain_start = t
            elif self.chain_start and (t - self.chain_start).total_seconds() >= CHAIN_S:
                self.sampling = True
            if self.saved_normal >= self.max * (1 - RESERVE) or self.saved >= self.max:
                self.skipped += 1
            elif not self.sampling:
                want = "sound"
            elif self.last_sample is None or (t - self.last_sample).total_seconds() >= SAMPLE_EVERY_S:
                want = "sample"
        if want:
            self.pending, self.kind, self.last_loud = [*self.history, frame], want, t
            self.start = t - timedelta(seconds=(len(self.history) + 1) * FRAME_S)
            if want == "sample":
                self.last_sample = t
        else:
            self.history.append(frame)

    def _write(self, t: datetime):
        self.dir.mkdir(parents=True, exist_ok=True)
        fname = f"{self.start:%Y%m%d_%H%M%S}.wav"
        write_wav(self.dir / fname, np.concatenate(self.pending))
        if self._idx is None:
            new = not (self.dir / "clips.csv").exists()
            self._idx = (self.dir / "clips.csv").open("a", newline="")
            if new:
                self._idx.write("file,start,end,reason\n")
        self._idx.write(f"{fname},{self.start.isoformat(timespec='milliseconds')},"
                        f"{t.isoformat(timespec='milliseconds')},{self.kind}\n")
        self._idx.flush()
        self.saved += 1
        if self.kind == "impulse":
            self.saved_impulse += 1
        else:
            self.saved_normal += 1
        self.last_clip_end, self.pending = t, None
        self.history.clear()

    def close(self, t: datetime):
        if self.pending is not None:
            self._write(t)
        if self._idx:
            self._idx.close()


def frame_features(x: np.ndarray) -> tuple[float, float, float]:
    """Return (loudness dBFS, fraction of energy in 60-500 Hz, peak dBFS) of one audio frame.

    peak - loudness is large for sudden knocks/door slams and small for steady sounds."""
    x = x.astype(np.float64)
    rms = np.sqrt(np.mean(x**2)) + 1e-12
    db = 20 * np.log10(rms)
    peak = 20 * np.log10(np.max(np.abs(x)) + 1e-12)
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / SR)
    band = spec[(freqs >= 60) & (freqs <= 500)].sum()
    total = spec[(freqs >= 60) & (freqs <= 4000)].sum() + 1e-20
    return round(db, 2), round(band / total, 3), round(peak, 2)


def write_wav(path: Path, audio: np.ndarray):
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def keep_awake() -> subprocess.Popen | None:
    """Stop macOS from sleeping while we record (caffeinate is built into macOS).

    -i: no idle sleep, -s: no system sleep on AC power, -w: ends by itself if we die."""
    exe = shutil.which("caffeinate")
    if not exe:
        print("caffeinate not found (not macOS?): make sure the computer doesn't sleep.", file=sys.stderr)
        return None
    return subprocess.Popen([exe, "-i", "-s", "-w", str(os.getpid())])


def on_battery() -> bool | None:
    try:
        out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=5).stdout
        return "Battery Power" in out
    except Exception:
        return None


def main():
    p = argparse.ArgumentParser(description="Log night-time loudness for snoring and noise detection.")
    p.add_argument("--out", type=Path, default=Path("snore"), help="Output folder (default: snore)")
    p.add_argument("--clips", type=int, default=0, help="Save up to N WAV clips of loud sounds (0 = no audio)")
    p.add_argument("--clip-db", type=float, default=9, help="Clip trigger: dB above background (default 9)")
    p.add_argument("--clip-max", type=float, default=30, help="Max length of one clip in seconds (default 30)")
    p.add_argument("--device", type=int, help="Input device index (see --list-devices)")
    p.add_argument("--hours", type=float, help="Stop automatically after N hours")
    p.add_argument("--no-caffeinate", action="store_true", help="Don't prevent the Mac from sleeping")
    p.add_argument("--list-devices", action="store_true")
    a = p.parse_args()

    import sounddevice as sd

    if a.list_devices:
        print(sd.query_devices())
        return

    # The UI stops us with SIGTERM: treat it like Ctrl+C so files are closed cleanly.
    def _stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _stop)

    start = datetime.now()
    a.out.mkdir(parents=True, exist_ok=True)
    name = f"{start:%Y-%m-%d_%H%M}"
    csv_path = a.out / f"{name}.csv"
    clip_dir = a.out / f"clips_{name}"
    status_path = a.out / "recording_status.json"
    stop_at = start + timedelta(hours=a.hours) if a.hours else None

    caf = None if a.no_caffeinate else keep_awake()
    batt = on_battery()
    if caf:
        print("caffeinate ON: the Mac won't sleep while recording (keep the lid open).", file=sys.stderr)
    if batt:
        print("WARNING: running on battery. Plug the Mac in or it may sleep / run out.", file=sys.stderr)

    q: queue.Queue[np.ndarray] = queue.Queue()

    def callback(indata, frames, t, status):
        if status:
            print(status, file=sys.stderr)
        q.put(indata[:, 0].copy())

    cap = ClipCapture(clip_dir, a.clips, a.clip_db, a.clip_max) if a.clips else None
    buf = np.zeros(0, dtype=np.float32)
    gaps: list[dict] = []
    last_t, last_status, db = None, datetime.min, None

    def write_status(state: str, db=None):
        try:
            status_path.write_text(json.dumps({
                "state": state, "pid": os.getpid(), "csv": str(csv_path), "clip_dir": str(clip_dir),
                "started": start.isoformat(timespec="seconds"), "updated": datetime.now().isoformat(timespec="seconds"),
                "last_db": db, "clips": cap.saved if cap else 0,
                "clips_impulse": cap.saved_impulse if cap else 0,
                "sampling": cap.sampling if cap else False, "gaps": gaps, "caffeinate": bool(caf), "on_battery": batt,
            }, indent=1))
        except OSError:
            pass

    print(f"Recording loudness to {csv_path}  (Ctrl+C to stop)", file=sys.stderr)
    write_status("recording")
    try:
        with csv_path.open("w", newline="") as f, sd.InputStream(
            samplerate=SR, channels=1, dtype="float32", device=a.device, callback=callback
        ):
            w = csv.writer(f)
            w.writerow(["time", "db", "low_ratio", "peak_db"])
            try:
                while not stop_at or datetime.now() < stop_at:
                    try:
                        buf = np.concatenate([buf, q.get(timeout=2)])
                    except queue.Empty:
                        continue
                    while len(buf) >= FRAME:
                        frame, buf = buf[:FRAME], buf[FRAME:]
                        db, low, peak = frame_features(frame)
                        t = datetime.now()
                        if last_t and (t - last_t).total_seconds() > 5:
                            gap = {"from": last_t.isoformat(timespec="seconds"), "to": t.isoformat(timespec="seconds"),
                                   "seconds": round((t - last_t).total_seconds())}
                            gaps.append(gap)
                            print(f"WARNING: recording gap of {gap['seconds']} s (did the Mac sleep?)", file=sys.stderr)
                        last_t = t
                        w.writerow([t.isoformat(timespec="milliseconds"), db, low, peak])

                        if cap:
                            cap.feed(frame, t, db, peak)
                    f.flush()
                    if (datetime.now() - last_status).total_seconds() > 5:
                        write_status("recording", db)
                        last_status = datetime.now()
            except KeyboardInterrupt:
                pass
            finally:
                if cap:
                    cap.close(datetime.now())
    finally:
        if caf:
            caf.terminate()
            print("caffeinate OFF.", file=sys.stderr)
        write_status("stopped")
    hours = (datetime.now() - start).total_seconds() / 3600
    print(f"\nSaved {hours:.1f} h of loudness to {csv_path}" + (f", {cap.saved} clips ({cap.saved_impulse} knocks/clicks) in {clip_dir}" if cap and cap.saved else "")
          + (f". {len(gaps)} gap(s) in the recording." if gaps else ""), file=sys.stderr)


if __name__ == "__main__":
    main()
