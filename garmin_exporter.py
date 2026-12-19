"""Export every sensor/metric Garmin Connect stores for a date range.

For each day in the range it downloads the raw JSON of every metric
(sleep, heart rate, stress, body battery, SpO2, respiration, HRV, steps...)
and then flattens all of it into CSV files ready for pandas / R / Excel.

Usage:
    uv run garmin_exporter.py --start 2025-01-01 --end 2025-01-15
    uv run garmin_exporter.py --start 2025-01-01 --end 2025-01-15 --metrics sleep,hrv
    uv run garmin_exporter.py --start 2025-01-01 --end 2025-01-15 --from-raw   # rebuild CSVs offline
"""

from __future__ import annotations

import argparse
import csv
import getpass
import json
import os
import sys
import time
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

TOKENSTORE = os.path.expanduser(os.getenv("GARMINTOKENS", "~/.garminconnect"))

# name -> function(client, "YYYY-MM-DD") returning the raw JSON for that day.
METRICS: dict[str, Callable[[Any, str], Any]] = {
    "sleep": lambda c, d: c.get_sleep_data(d),
    "heart_rate": lambda c, d: c.get_heart_rates(d),
    "stress": lambda c, d: c.get_stress_data(d),
    "body_battery": lambda c, d: c.get_body_battery(d, d),
    "body_battery_events": lambda c, d: c.get_body_battery_events(d),
    "respiration": lambda c, d: c.get_respiration_data(d),
    "spo2": lambda c, d: c.get_spo2_data(d),
    "hrv": lambda c, d: c.get_hrv_data(d),
    "steps": lambda c, d: c.get_steps_data(d),
    "daily_summary": lambda c, d: c.get_user_summary(d),
    "resting_hr": lambda c, d: c.get_rhr_day(d),
    "intensity_minutes": lambda c, d: c.get_intensity_minutes_data(d),
    "floors": lambda c, d: c.get_floors(d),
    "training_readiness": lambda c, d: c.get_training_readiness(d),
    "activities": lambda c, d: c.get_activities_by_date(d, d),
}


# --------------------------------------------------------------------------- #
# Login
# --------------------------------------------------------------------------- #
def login():
    from garminconnect import Garmin, GarminConnectAuthenticationError

    # 1) Saved tokens (no password needed after the first login).
    if Path(TOKENSTORE).exists():
        try:
            client = Garmin()
            client.login(TOKENSTORE)
            return client
        except Exception as e:  # stale tokens -> fall back to credentials
            print(f"Saved session not valid ({e}); logging in again.", file=sys.stderr)

    # 2) Credentials from env vars or interactive prompt.
    email = os.getenv("GARMIN_EMAIL") or input("Garmin email: ").strip()
    password = os.getenv("GARMIN_PASSWORD") or getpass.getpass("Garmin password: ")
    client = Garmin(email, password, prompt_mfa=lambda: input("MFA code: ").strip())
    try:
        client.login(TOKENSTORE)
    except GarminConnectAuthenticationError as e:
        sys.exit(f"Login failed: {e}")
    print(f"Logged in. Session saved to {TOKENSTORE}", file=sys.stderr)
    return client


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #
def daterange(start: date, end: date):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def fetch(client, metric: str, day: str, retries: int = 4):
    from garminconnect import GarminConnectNotFoundError, GarminConnectTooManyRequestsError

    for attempt in range(retries):
        try:
            return METRICS[metric](client, day)
        except GarminConnectNotFoundError:
            return None
        except GarminConnectTooManyRequestsError:
            wait = 30 * (attempt + 1)
            print(f"  rate limited, waiting {wait}s...", file=sys.stderr)
            time.sleep(wait)
        except Exception as e:
            if attempt == retries - 1:
                print(f"  ! {metric} {day}: {e}", file=sys.stderr)
                return None
            time.sleep(2 * (attempt + 1))
    return None


def download(client, metrics, start, end, raw_dir: Path, refresh: bool, delay: float):
    today = date.today()
    for d in daterange(start, end):
        day = d.isoformat()
        print(f"{day}", file=sys.stderr)
        for m in metrics:
            path = raw_dir / m / f"{day}.json"
            # Today's data is still changing, so always re-download it.
            if path.exists() and not refresh and d < today:
                continue
            data = fetch(client, m, day)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, ensure_ascii=False, indent=1))
            time.sleep(delay)


# --------------------------------------------------------------------------- #
# Flatten raw JSON into tables
# --------------------------------------------------------------------------- #
EPOCH_MS_MIN, EPOCH_MS_MAX = 946_684_800_000, 4_102_444_800_000  # 2000..2100


def is_epoch_ms(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and EPOCH_MS_MIN <= v <= EPOCH_MS_MAX


def descriptor(x) -> tuple[int, str] | None:
    """(index, name) of a Garmin column descriptor, e.g. {"key": "timestamp", "index": 0}
    or {"bodyBatteryValueDescriptorIndex": 0, "bodyBatteryValueDescriptorKey": "timestamp"}."""
    if not isinstance(x, dict):
        return None
    idx = next((v for k, v in x.items() if k.lower().endswith("index") and isinstance(v, int)), None)
    key = next((v for k, v in x.items() if k.lower().endswith("key") and isinstance(v, str)), None)
    return (idx, key) if idx is not None and key is not None else None


def is_descriptor_list(v) -> bool:
    return isinstance(v, list) and bool(v) and all(descriptor(x) for x in v)


def common_prefix(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a.lower(), b.lower()):
        if x != y:
            break
        n += 1
    return n


def columns_for(key: str, siblings: dict, width: int) -> list[str]:
    """Column names for a list-of-lists, using Garmin's *Descriptors* if present."""
    best, best_len = None, 0
    for k, v in siblings.items():
        if k != key and is_descriptor_list(v):
            n = common_prefix(key, k)
            if n > best_len:
                best, best_len = v, n
    cols = [f"v{i}" for i in range(width)]
    if best is not None and best_len >= 4:
        for idx, name in map(descriptor, best):
            if 0 <= idx < width:
                cols[idx] = name
    return cols


class Collector:
    """Walks a day's JSON and collects scalar fields + every embedded series."""

    def __init__(self, metric: str, day: str):
        self.metric, self.day = metric, day
        self.summary: dict[str, Any] = {}
        self.tables: dict[str, list[dict]] = defaultdict(list)

    def walk(self, obj: Any, path: str = "", parent: dict | None = None):
        if isinstance(obj, dict):
            for k, v in obj.items():
                self._field(f"{path}.{k}" if path else k, k, v, obj)
        elif isinstance(obj, list):
            self._list(path or "items", path.rsplit(".", 1)[-1] or "items", obj, parent or {})
        elif path:
            self.summary[path] = obj

    def _field(self, path: str, key: str, v: Any, siblings: dict):
        if isinstance(v, dict):
            self.walk(v, path)
        elif isinstance(v, list):
            self._list(path, key, v, siblings)
        else:
            self.summary[path] = v

    def _list(self, path: str, key: str, v: list, siblings: dict):
        if not v or is_descriptor_list(v):
            return
        if all(isinstance(x, list) for x in v):
            width = max(len(x) for x in v)
            cols = columns_for(key, siblings, width)
            for row in v:
                self.tables[path].append({"date": self.day, **dict(zip(cols, row))})
        elif all(isinstance(x, dict) for x in v):
            for i, item in enumerate(v):
                row = {"date": self.day}
                self._flatten_row(item, "", row, path, i)
                self.tables[path].append(row)
        else:  # list of scalars
            self.summary[path] = json.dumps(v)

    def _flatten_row(self, d: dict, prefix: str, row: dict, table: str, idx: int):
        for k, v in d.items():
            col = f"{prefix}{k}"
            if isinstance(v, dict):
                self._flatten_row(v, f"{col}.", row, table, idx)
            elif isinstance(v, list) and v and all(isinstance(x, (list, dict)) for x in v):
                # Nested series (e.g. body battery values inside a list item):
                # extract into its own table linked by parent_index.
                child = Collector(self.metric, self.day)
                child._list(col, k, v, d)
                for name, rows in child.tables.items():
                    for r in rows:
                        self.tables[f"{table}.{name}"].append({"parent_index": idx, **r})
            elif isinstance(v, list):
                row[col] = json.dumps(v)
            else:
                row[col] = v


def parse_gmt_string(v) -> datetime | None:
    """Garmin '*GMT' strings like '2025-01-13T23:00:00.0' are UTC without offset."""
    if not isinstance(v, str) or len(v) < 16:
        return None
    try:
        return datetime.fromisoformat(v.replace(" ", "T")).replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def add_time_columns(rows: list[dict], tz):
    """Add readable UTC/local columns for epoch-ms values and local columns for *GMT strings."""
    for r in rows:
        for c in list(r.keys()):
            v = r[c]
            if is_epoch_ms(v):
                dt = datetime.fromtimestamp(v / 1000, tz=timezone.utc)
                r[f"{c}_utc"] = dt.isoformat(timespec="seconds")
                r[f"{c}_local"] = dt.astimezone(tz).isoformat(timespec="seconds")
            elif c.lower().endswith("gmt") and (dt := parse_gmt_string(v)):
                r[f"{c}_local"] = dt.astimezone(tz).isoformat(timespec="seconds")


def write_csv(path: Path, rows: list[dict]):
    cols: dict[str, None] = {}
    for r in rows:
        for k in r:
            cols.setdefault(k, None)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cols))
        w.writeheader()
        w.writerows(rows)


def safe_name(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in s)


def build_csvs(metrics, start, end, raw_dir: Path, csv_dir: Path, tz):
    written = []
    for m in metrics:
        summaries: list[dict] = []
        tables: dict[str, list[dict]] = defaultdict(list)
        for d in daterange(start, end):
            p = raw_dir / m / f"{d.isoformat()}.json"
            if not p.exists():
                continue
            data = json.loads(p.read_text())
            if data in (None, {}, []):
                continue
            col = Collector(m, d.isoformat())
            if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict):
                data = data[0]
            col.walk(data)
            if col.summary:
                summaries.append({"date": d.isoformat(), **col.summary})
            for name, rows in col.tables.items():
                tables[name].extend(rows)

        if summaries:
            add_time_columns(summaries, tz)
            out = csv_dir / f"{m}__summary.csv"
            write_csv(out, summaries)
            written.append((out, len(summaries)))
        for name, rows in tables.items():
            add_time_columns(rows, tz)
            out = csv_dir / f"{m}__{safe_name(name)}.csv"
            write_csv(out, rows)
            written.append((out, len(rows)))
    return written


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Export Garmin Connect sensor data by date range.")
    p.add_argument("--start", required=True, type=date.fromisoformat, help="YYYY-MM-DD")
    p.add_argument("--end", type=date.fromisoformat, default=date.today(), help="YYYY-MM-DD (default: today)")
    p.add_argument("--out", type=Path, default=Path("exports"), help="Output folder (default: exports)")
    p.add_argument("--metrics", default="all", help=f"Comma list or 'all'. Available: {','.join(METRICS)}")
    p.add_argument("--from-raw", action="store_true", help="Don't download; rebuild CSVs from raw JSON already on disk")
    p.add_argument("--refresh", action="store_true", help="Re-download days already on disk")
    p.add_argument("--delay", type=float, default=0.4, help="Seconds between API calls (default 0.4)")
    p.add_argument("--tz", help="Timezone for *_local columns (default: your Garmin profile timezone)")
    a = p.parse_args(argv)
    if a.end < a.start:
        p.error("--end is before --start")
    a.metrics = list(METRICS) if a.metrics == "all" else [m.strip() for m in a.metrics.split(",")]
    unknown = set(a.metrics) - set(METRICS)
    if unknown:
        p.error(f"unknown metrics: {', '.join(sorted(unknown))}")
    return a


def main(argv=None):
    a = parse_args(argv)
    raw_dir, csv_dir = a.out / "raw", a.out / f"csv_{a.start}_{a.end}"
    tz_name = a.tz

    if not a.from_raw:
        client = login()
        if not tz_name:
            try:
                tz_name = client.get_user_timezone()
            except Exception:
                tz_name = None
        download(client, a.metrics, a.start, a.end, raw_dir, a.refresh, a.delay)

    try:
        tz = ZoneInfo(tz_name) if tz_name else datetime.now().astimezone().tzinfo
    except Exception:
        tz = datetime.now().astimezone().tzinfo
    written = build_csvs(a.metrics, a.start, a.end, raw_dir, csv_dir, tz)

    print(f"\nRaw JSON: {raw_dir}\nCSV files ({len(written)}) in {csv_dir}:")
    for path, n in written:
        print(f"  {path.name:55s} {n:>7} rows")


if __name__ == "__main__":
    main()
