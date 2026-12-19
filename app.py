"""Sleep lab UI: record the night, export Garmin, analyse, explore and verify with the clips.

    uv run streamlit run app.py
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import os
import signal
import subprocess
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent
SNORE = Path(os.getenv("SNORE_DIR", ROOT / "snore")).resolve()
EXPORTS = Path(os.getenv("EXPORTS_DIR", ROOT / "exports")).resolve()
ANALYSIS = SNORE / "analysis"
STATUS = SNORE / "recording_status.json"
LOGS = SNORE / "logs"
LAST_REC_LOG = LOGS / "last_recording_log.txt"
LABELS = SNORE / "labels.csv"
TOKENS = Path(os.path.expanduser(os.getenv("GARMINTOKENS", "~/.garminconnect")))
PREFS = SNORE / "ui_prefs.json"

REASON_ES = {"impulse": "golpe/chasquido", "sound": "sonido", "sample": "muestra (actividad continua)"}
STAGE_Y = {"awake": 3, "rem": 2, "light": 1, "deep": 0}
STAGE_ES = {"awake": "despierto", "rem": "REM", "light": "ligero", "deep": "profundo"}
REAL_TYPES = ["ronquido", "golpe / portazo", "vecinos / voces", "yo moviéndome en la cama", "tráfico / calle",
              "música / TV", "silencio / nada", "otro"]

st.set_page_config(page_title="Laboratorio de sueño", page_icon="🌙", layout="wide")
LOGS.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Colours: one palette per (normal | colour-blind) x (light | dark)
# --------------------------------------------------------------------------- #
# The colour-blind palettes are built on Okabe-Ito, which stays distinguishable with
# protanopia, deuteranopia and tritanopia; pairs that matter (reaction / no reaction,
# pulse / SpO2) never rely on red vs green, and the noise markers also change shape.
PALETTES = {
    ("normal", "light"): dict(
        accent="#ff4b4b", stages=["#1f3b73", "#6a9bd8", "#b07fd8", "#e0a040"], stage_line="#4a7fc8",
        loud="#8a8a8a", snore="#b07fd8", you="#9e9e9e", react="#d62728", noreact="#ff9f1c",
        spo2="#2ca02c", hr="#d62728", movement="#ff7f0e"),
    ("normal", "dark"): dict(
        accent="#ff6b6b", stages=["#4a6fc0", "#86b2ea", "#c49be6", "#f0b860"], stage_line="#86b2ea",
        loud="#9a9a9a", snore="#c49be6", you="#8a8a8a", react="#ff5a5a", noreact="#ffb347",
        spo2="#4cc66a", hr="#ff6b6b", movement="#ff9a40"),
    ("cb", "light"): dict(
        accent="#0072b2", stages=["#0072b2", "#56b4e9", "#cc79a7", "#e69f00"], stage_line="#0072b2",
        loud="#8a8a8a", snore="#cc79a7", you="#a0a0a0", react="#d55e00", noreact="#0072b2",
        spo2="#009e73", hr="#d55e00", movement="#e69f00"),
    ("cb", "dark"): dict(
        accent="#56b4e9", stages=["#2f8fd0", "#8fd0f5", "#e09bc4", "#f0b429"], stage_line="#56b4e9",
        loud="#9a9a9a", snore="#e09bc4", you="#8a8a8a", react="#ef7a2a", noreact="#56b4e9",
        spo2="#2fc49a", hr="#ef7a2a", movement="#f0e442"),
}


def load_prefs() -> dict:
    try:
        return json.loads(PREFS.read_text())
    except (OSError, ValueError):
        return {}


def save_prefs(**kw):
    PREFS.write_text(json.dumps({**load_prefs(), **kw}))


if "colorblind" not in st.session_state:
    st.session_state.colorblind = bool(load_prefs().get("colorblind", False))


def is_dark() -> bool:
    return getattr(st.context.theme, "type", None) == "dark"


def pal() -> dict:
    return PALETTES[("cb" if st.session_state.colorblind else "normal", "dark" if is_dark() else "light")]


def toggle_colorblind():
    st.session_state.colorblind = not st.session_state.colorblind
    save_prefs(colorblind=st.session_state.colorblind)


@st.cache_resource
def get_logger() -> logging.Logger:
    """app.log: every action, every command output and every error (rotates at 2 MB, keeps 5)."""
    lg = logging.getLogger("sleeplab")
    lg.setLevel(logging.INFO)
    if not lg.handlers:
        h = logging.handlers.RotatingFileHandler(LOGS / "app.log", maxBytes=2_000_000, backupCount=5, encoding="utf-8")
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%Y-%m-%d %H:%M:%S"))
        lg.addHandler(h)
    return lg


log = get_logger()


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def read_status() -> dict | None:
    try:
        return json.loads(STATUS.read_text())
    except Exception:
        return None


def is_recording() -> tuple[bool, dict | None]:
    s = read_status()
    return bool(s and s.get("state") == "recording" and pid_alive(s.get("pid"))), s


def recordings() -> list[Path]:
    return sorted(p for p in SNORE.glob("*.csv") if p.name[:2] == "20")


def run_stream(cmd: list[str], env: dict | None = None) -> tuple[int, str]:
    """Run a command showing its output live."""
    box = st.empty()
    out = []
    log.info("RUN %s", " ".join(cmd))
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            env={**os.environ, **(env or {})}, stdin=subprocess.DEVNULL)
    for line in proc.stdout:
        out.append(line)
        box.code("".join(out[-40:]))
    proc.wait()
    text = "".join(out)
    level = logging.INFO if proc.returncode == 0 else logging.ERROR
    log.log(level, "EXIT %s (code %s)\n%s", Path(cmd[1]).name if len(cmd) > 1 else cmd[0], proc.returncode,
            "\n".join("    " + line for line in text.rstrip().splitlines()[-200:]))
    return proc.returncode, text


@st.cache_data(show_spinner=False)
def load_csv(path: str, mtime: float, **kw) -> pd.DataFrame:
    return pd.read_csv(path, **kw)


def csv_or_none(path: Path, **kw) -> pd.DataFrame | None:
    return load_csv(str(path), path.stat().st_mtime, **kw) if path.exists() else None


@st.cache_data(show_spinner=False)
def loudness_for(start: str, end: str, files: tuple[tuple[str, float], ...]) -> pd.DataFrame:
    """Recorded loudness between start and end, max per 5 s (enough to see every event)."""
    parts = []
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    for f, _ in files:
        d = pd.read_csv(f, parse_dates=["time"])
        d = d[(d.time >= s) & (d.time <= e)]
        if len(d):
            parts.append(d)
    if not parts:
        return pd.DataFrame(columns=["time", "db"])
    d = pd.concat(parts).set_index("time").sort_index()
    return d.db.resample("5s").max().dropna().reset_index()


def clip_index() -> pd.DataFrame:
    rows = []
    for d in SNORE.glob("clips_*"):
        idx = d / "clips.csv"
        if idx.exists():
            c = pd.read_csv(idx, parse_dates=["start", "end"])
            c["path"] = c.file.map(lambda f: str(d / f))
            rows.append(c)
        else:  # older recordings: file name = clip end time HHMMSS
            base = datetime.strptime(d.name[6:], "%Y-%m-%d_%H%M")
            for w in d.glob("*.wav"):
                t = datetime.combine(base.date(), datetime.strptime(w.stem[-6:], "%H%M%S").time())
                if t < base:
                    t += timedelta(days=1)
                rows.append(pd.DataFrame([{"file": w.name, "start": t - timedelta(seconds=10), "end": t, "path": str(w)}]))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["file", "start", "end", "path"])


def clip_for(t: pd.Timestamp, clips: pd.DataFrame):
    m = clips[(clips.start <= t + pd.Timedelta("1s")) & (clips.end >= t)]
    return m.iloc[0] if len(m) else None


def load_labels() -> pd.DataFrame:
    if LABELS.exists():
        return pd.read_csv(LABELS)
    return pd.DataFrame(columns=["event_id", "night", "event", "predicted", "correct", "real_type", "note", "reviewed_at"])


def save_label(row: dict):
    lab = load_labels()
    lab = lab[lab.event_id != row["event_id"]]
    lab = pd.concat([lab, pd.DataFrame([row])], ignore_index=True)
    lab.to_csv(LABELS, index=False)


def night_events(night: str) -> pd.DataFrame:
    """Snore episodes + noises of a night in one table."""
    ev = []
    eps = csv_or_none(ANALYSIS / "episodes.csv", parse_dates=["start", "end"])
    if eps is not None and len(eps):
        for r in eps[eps.night == night].itertuples():
            ev.append({"event_id": f"snore:{r.start}", "start": r.start, "end": r.end, "event": "ronquido",
                       "predicted": "ronquido", "detail": f"{r.duration_min} min, {r.bursts:.0f} ronquidos, fase {STAGE_ES.get(r.stage, r.stage)}, "
                       f"SpO2 −{r.spo2_drop}%", "stage": r.stage})
    nz = csv_or_none(ANALYSIS / "noises.csv", parse_dates=["start", "end"])
    if nz is not None and len(nz):
        for r in nz[nz.night == night].itertuples():
            pred = "yo moviéndome en la cama" if r.source == "tú" else r.kind
            ev.append({"event_id": f"noise:{r.start}", "start": r.start, "end": r.end, "event": "ruido",
                       "predicted": pred, "detail": f"+{r.above_bg_db} dB, {r.duration_s}s, fase {STAGE_ES.get(r.stage_at_noise, r.stage_at_noise)} → {r.verdict}",
                       "stage": r.stage_at_noise, "verdict": r.verdict, "source": r.source})
    return pd.DataFrame(ev).sort_values("start") if ev else pd.DataFrame()


# --------------------------------------------------------------------------- #
# Recordings management
# --------------------------------------------------------------------------- #
META = SNORE / "recordings_meta.json"


def load_meta() -> dict:
    try:
        return json.loads(META.read_text())
    except Exception:
        return {}


def save_meta(meta: dict):
    META.write_text(json.dumps(meta, indent=1, ensure_ascii=False))


def files_of(rec: Path) -> list[Path]:
    """Everything that belongs to a recording: its loudness CSV and its clips folder."""
    out = [rec]
    clips = SNORE / f"clips_{rec.stem}"
    if clips.exists():
        out.append(clips)
    return out


def size_of(p: Path) -> int:
    return p.stat().st_size if p.is_file() else sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def human(n: float) -> str:
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {u}"
        n /= 1024
    return f"{n:.1f} TB"


@st.dialog("Mover grabaciones a la papelera")
def confirm_delete(recs: list[Path]):
    items = [(r, files_of(r)) for r in recs]
    total = sum(size_of(f) for _, fs in items for f in fs)
    st.write(f"Se moverán **a la Papelera de macOS** ({human(total)}):")
    for r, fs in items:
        clips = next((f for f in fs if f.is_dir()), None)
        n_clips = len(list(clips.glob("*.wav"))) if clips else 0
        st.markdown(f"- **{r.name}** ({human(size_of(r))})" + (f" + carpeta de **{n_clips} clips** ({human(size_of(clips))})" if clips else ""))
    st.caption("Podrás recuperarlas desde la Papelera (clic derecho → Devolver) hasta que la vacíes. "
               "Los registros y tus revisiones de clips no se borran. Los resultados del análisis "
               "se actualizan al volver a analizar.")
    sure = st.checkbox("Sí, quiero mover estos archivos a la papelera")
    c1, c2 = st.columns(2)
    if c1.button("Cancelar", width="stretch"):
        st.rerun()
    if c2.button("🗑️ Mover a la papelera", type="primary", disabled=not sure, width="stretch"):
        from send2trash import send2trash
        meta, failed = load_meta(), []
        for r, fs in items:
            for f in fs:
                try:
                    send2trash(str(f))
                    log.info("TRASH %s", f)
                except Exception as e:
                    failed.append(f"{f.name}: {e}")
                    log.error("TRASH failed %s: %s", f, e)
            meta.pop(r.stem, None)
        save_meta(meta)
        if failed:
            st.session_state["flash"] = ("error", "No se pudieron mover: " + "; ".join(failed))
        else:
            st.session_state["flash"] = ("success", f"{len(items)} grabación(es) movida(s) a la papelera. "
                                         "Vuelve a **Analizar** para actualizar los resultados.")
        st.cache_data.clear()
        st.session_state["rec_table_v"] = st.session_state.get("rec_table_v", 0) + 1  # reset the selection
        st.rerun()


def manage_recordings():
    recs = recordings()
    st.subheader("Grabaciones")
    flash = st.session_state.pop("flash", None)
    if flash:
        getattr(st, flash[0])(flash[1])
    if not recs:
        st.caption("Aún no hay grabaciones.")
        return
    rec_now, s = is_recording()
    active = Path(s["csv"]).resolve() if rec_now and s else None
    meta = load_meta()
    rows = []
    for p in reversed(recs):
        row = {"archivo": p.name, "nota": meta.get(p.stem, {}).get("note", ""), "inicio": None, "fin": None, "horas": None, "huecos": None,
               "clips": len(list((SNORE / f"clips_{p.stem}").glob("*.wav"))),
               "tamaño": human(sum(size_of(f) for f in files_of(p))),
               "estado": "🔴 grabando" if active and p.resolve() == active else ""}
        try:
            t = pd.to_datetime(pd.read_csv(p, usecols=["time"]).time)
            row.update({"inicio": t.min().strftime("%Y-%m-%d %H:%M"), "fin": t.max().strftime("%H:%M"),
                        "horas": round((t.max() - t.min()).total_seconds() / 3600, 1),
                        "huecos": int((t.diff() > pd.Timedelta("10s")).sum())})
        except Exception:
            row["estado"] = row["estado"] or "⚠️ dañado"
        rows.append(row)
    table = pd.DataFrame(rows)
    sel = st.dataframe(table, hide_index=True, width="stretch", on_select="rerun",
                       selection_mode="multi-row", key=f"rec_table_{st.session_state.get('rec_table_v', 0)}")
    chosen = [SNORE / table.iloc[i].archivo for i in sel.selection.rows if i < len(table)]
    if not chosen:
        st.caption("Selecciona una o varias filas (casilla de la izquierda) para añadir una nota o borrarlas.")
        return
    blocked = [c for c in chosen if active and c.resolve() == active]
    if blocked:
        st.warning("No se puede borrar la grabación que está en curso. Párala primero.")
    if len(chosen) == 1:
        stem = chosen[0].stem
        key = f"note_{stem}"
        if key not in st.session_state:
            st.session_state[key] = meta.get(stem, {}).get("note", "")

        def save_note():
            m = load_meta()
            m.setdefault(stem, {})["note"] = st.session_state[key].strip()
            save_meta(m)
            log.info("NOTE %s: %s", chosen[0].name, m[stem]["note"])
            st.toast(f"Nota guardada para {chosen[0].name}", icon="✅")

        st.markdown(f"**Nota para {chosen[0].name}**")
        c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
        c1.text_input("Nota", key=key, on_change=save_note, label_visibility="collapsed",
                      placeholder="p. ej. «prueba», «cena tarde», «alcohol», «vecinos de fiesta» · Intro para guardar")
        c2.button("Guardar", on_click=save_note, width="stretch", key=f"save_{stem}")

    if st.button(f"🗑️ Mover a la papelera ({len(chosen)} seleccionada{'s' if len(chosen) > 1 else ''})",
                 disabled=bool(blocked), key="del_btn"):
        confirm_delete(chosen)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
NAV = [  # (key in the URL, title, Material icon)
    ("grabar", "Grabar noche", ":material/mic:"),
    ("garmin", "Datos Garmin", ":material/watch:"),
    ("analizar", "Analizar", ":material/analytics:"),
    ("explorar", "Explorar noche", ":material/bedtime:"),
    ("verificar", "Verificar con clips", ":material/headphones:"),
    ("registros", "Registros", ":material/receipt_long:"),
]
NAV_TITLE = {k: t for k, t, _ in NAV}

if "nav" not in st.session_state:
    st.session_state.nav = st.query_params.get("p", "grabar") if st.query_params.get("p") in NAV_TITLE else "grabar"


def nav_to(key: str):
    st.session_state.nav = key
    st.query_params["p"] = key


# Collapsing happens entirely in the browser (body class "nav-mini" + localStorage), so it is
# instant and never re-runs the page. The menu keeps the same structure in both modes: only
# the width animates, labels fade and get clipped, and icons stay at the same x position.
st.markdown("""
<style>
:root { --nav-w: 270px; }
body.nav-mini { --nav-w: 84px; }
[data-testid="stSidebarCollapseButton"], [data-testid="stSidebarCollapsedControl"],
[data-testid="stSidebarResizeHandle"], section[data-testid="stSidebar"] [data-testid="stSidebarHeader"]
{ display: none !important; }
section[data-testid="stSidebar"] {
  width: var(--nav-w) !important; min-width: var(--nav-w) !important; max-width: var(--nav-w) !important;
  transform: none !important; visibility: visible !important; overflow-x: hidden;
  transition: width .28s ease, min-width .28s ease, max-width .28s ease !important; }
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] { overflow-x: hidden; padding: 0 !important; }
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding: 0.9rem 12px 1rem 12px !important; }
section[data-testid="stSidebar"] .stButton button {
  justify-content: flex-start; border-radius: 10px; padding: 0.45rem 0 0.45rem 18px; border: none;
  min-height: 2.6rem; overflow: hidden; white-space: nowrap; }
section[data-testid="stSidebar"] .stButton button > div { justify-content: flex-start; width: 100%; gap: 0.7rem; flex-wrap: nowrap; }
/* Keep icon + label anchored left: when the label doesn't fit, Streamlit's centring would shift the icon. */
section[data-testid="stSidebar"] .stButton button > div > span { justify-content: flex-start; flex-shrink: 0; }
section[data-testid="stSidebar"] .stButton button [data-testid="stMarkdownContainer"],
.nav-row .lbl, .nav-foot { transition: opacity .2s ease; }
section[data-testid="stSidebar"] .stButton button p { font-size: 0.95rem; white-space: nowrap; }
body.nav-mini section[data-testid="stSidebar"] .stButton button [data-testid="stMarkdownContainer"],
body.nav-mini .nav-row .lbl, body.nav-mini .nav-foot { opacity: 0; }
body.nav-mini .nav-foot { pointer-events: none; }
section[data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"] { color: inherit; }
section[data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"]:hover { background: rgba(128,128,128,0.14); }
section[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
  background: color-mix(in srgb, var(--accent) 14%, transparent); color: var(--accent); box-shadow: inset 3px 0 0 var(--accent); }
section[data-testid="stSidebar"] [data-testid="stBaseButton-primary"]:hover {
  background: color-mix(in srgb, var(--accent) 22%, transparent); color: var(--accent); }
section[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] p { font-weight: 600; }
.nav-toggle { display: flex; align-items: center; justify-content: flex-start; width: 60px; height: 2.4rem;
  padding-left: 18px; border: none; background: transparent; color: inherit; border-radius: 10px; cursor: pointer; opacity: .8; }
.nav-toggle:hover { background: rgba(128,128,128,0.14); opacity: 1; }
.nav-ico { font-family: "Material Symbols Rounded"; font-size: 20px; line-height: 1; font-weight: 400;
  -webkit-font-feature-settings: "liga"; font-feature-settings: "liga"; transition: transform .28s ease; display: inline-block; }
body.nav-mini .nav-toggle .nav-ico { transform: scaleX(-1); }
.nav-row { white-space: nowrap; overflow: hidden; padding-left: 18px; }
.nav-brand { font-weight: 700; font-size: 1.05rem; margin: 0.2rem 0 0.1rem 0; }
.nav-rec { font-size: 0.85rem; padding-top: 0.15rem; padding-bottom: 0.15rem; border-radius: 8px; }
.nav-rec.on { background: color-mix(in srgb, var(--rec) 15%, transparent); color: var(--rec); font-weight: 600; }
.nav-rec.off { opacity: 0.7; }
.nav-foot { white-space: nowrap; overflow: hidden; font-size: 0.8rem; color: rgba(128,128,128,0.95);
  margin-top: 0.4rem; padding-top: 0.4rem; }
.nav-sep { border-top: 1px solid rgba(128,128,128,0.25); margin: 0.8rem 6px 0.4rem 6px; }
.nav-toggle.wide { width: 100%; gap: 0.7rem; white-space: nowrap; overflow: hidden; font-size: 0.95rem; }
.nav-toggle.wide .lbl { transition: opacity .2s ease; }
body.nav-mini .nav-toggle.wide .lbl { opacity: 0; }
body.nav-mini .nav-toggle.wide .nav-ico { transform: none; }
.nav-foot code { font-size: 0.72rem; white-space: normal; word-break: break-all; }
</style>
""", unsafe_allow_html=True)
_P = pal()
st.markdown(f"<style>:root {{ --accent: {_P['accent']}; --rec: {_P['react']}; }}</style>", unsafe_allow_html=True)

NAV_TOGGLE = """
<button class="nav-toggle" id="nav-toggle" type="button" aria-label="Contraer menú" title="Contraer menú">
  <span class="nav-ico" aria-hidden="true">left_panel_close</span>
</button>
<script>
(function () {
  const KEY = "sleeplab-nav-mini";
  const btn = document.getElementById("nav-toggle");
  function apply(mini) {
    document.body.classList.toggle("nav-mini", mini);
    const t = mini ? "Expandir menú" : "Contraer menú";
    if (btn) { btn.title = t; btn.setAttribute("aria-label", t); btn.setAttribute("aria-expanded", String(!mini)); }
  }
  let mini = false;
  try { mini = localStorage.getItem(KEY) === "1"; } catch (e) {}
  apply(mini);
  if (btn && !btn.dataset.bound) {
    btn.dataset.bound = "1";
    btn.addEventListener("click", function () {
      mini = !document.body.classList.contains("nav-mini");
      try { localStorage.setItem(KEY, mini ? "1" : "0"); } catch (e) {}
      apply(mini);
    });
  }
})();
</script>
"""


# Light / dark / system: Streamlit keeps the chosen theme in localStorage (the same key its own
# Settings menu writes), so we set it there and reload. It survives restarts and follows the OS
# when set to "Sistema".
THEME_TOGGLE = """
<button class="nav-toggle wide" id="theme-toggle" type="button">
  <span class="nav-ico" aria-hidden="true">brightness_auto</span><span class="lbl">Tema: sistema</span>
</button>
<script>
(function () {
  const KEY = "stActiveTheme-" + window.location.pathname + "-v2";
  const ORDER = ["System", "Light", "Dark"];
  const UI = { System: ["brightness_auto", "Tema: sistema"], Light: ["light_mode", "Tema: claro"],
               Dark: ["dark_mode", "Tema: oscuro"] };
  const btn = document.getElementById("theme-toggle");
  if (!btn) return;
  let cur = "System";
  try { const v = JSON.parse(localStorage.getItem(KEY)); if (ORDER.includes(v)) cur = v; } catch (e) {}
  const [ico, lbl] = UI[cur];
  btn.querySelector(".nav-ico").textContent = ico;
  btn.querySelector(".lbl").textContent = lbl;
  const next = ORDER[(ORDER.indexOf(cur) + 1) % 3];
  btn.title = lbl + " · clic: " + UI[next][1].replace("Tema: ", "");
  btn.setAttribute("aria-label", btn.title);
  if (!btn.dataset.bound) {
    btn.dataset.bound = "1";
    btn.addEventListener("click", function () {
      try { localStorage.setItem(KEY, JSON.stringify(next)); } catch (e) {}
      window.location.reload();
    });
  }
})();
</script>
"""


@st.fragment(run_every="5s")
def sidebar_status():
    rec, s = is_recording()
    if rec:
        dur = str(datetime.now() - datetime.fromisoformat(s["started"])).split(".")[0]
        st.markdown(f'<div class="nav-row nav-rec on" title="Grabando · {dur}">🔴<span class="lbl"> Grabando · {dur}</span></div>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<div class="nav-row nav-rec off" title="Sin grabar">⚪<span class="lbl"> Sin grabar</span></div>',
                    unsafe_allow_html=True)


with st.sidebar:
    st.html(NAV_TOGGLE, unsafe_allow_javascript=True)
    st.markdown('<div class="nav-row nav-brand">🌙<span class="lbl"> Laboratorio de sueño</span></div>',
                unsafe_allow_html=True)
    sidebar_status()
    for key, title, icon in NAV:
        st.button(title, icon=icon, key=f"nav_{key}", on_click=nav_to, args=(key,),
                  type="primary" if st.session_state.nav == key else "tertiary",
                  help=title, width="stretch")
    st.markdown('<div class="nav-sep"></div>', unsafe_allow_html=True)
    st.html(THEME_TOGGLE, unsafe_allow_javascript=True)
    cb = st.session_state.colorblind
    st.button("Daltonismo: sí" if cb else "Daltonismo: no", icon=":material/visibility:" if cb else ":material/visibility_off:",
              key="cb_toggle", on_click=toggle_colorblind, type="tertiary", width="stretch",
              help="Colores aptos para daltonismo (paleta Okabe-Ito) en gráficos y menú")
    st.markdown(f'<div class="nav-foot">Grabaciones: {len(recordings())}<br>Carpeta:<br><code>{SNORE}</code></div>',
                unsafe_allow_html=True)

page = NAV_TITLE[st.session_state.nav]


# --------------------------------------------------------------------------- #
# Record
# --------------------------------------------------------------------------- #
def page_record():
    st.header("Grabar noche")
    rec, s = is_recording()

    if not rec:
        st.markdown("Empieza a grabar **al meterte en la cama**: los sonidos de antes de dormirte se usan para aprender "
                    "cómo suenan tus movimientos. Deja el Mac **enchufado y con la tapa abierta**; "
                    "`caffeinate` se activa solo para que no se suspenda y se desactiva al parar.")
        c1, c2, c3 = st.columns(3)
        clips = c1.number_input("Máximo de clips de audio", 0, 1000, 300, 50,
                                help="Cada sonido fuerte guarda un clip (5 s antes → 5 s después del último sonido). "
                                     "Para escucharlos y confirmar el análisis. 0 = no guardar audio.")
        gap = c2.number_input("Duración máxima de un clip (s)", 10, 120, 30, 5,
                              help="Si los sonidos siguen (p. ej. ronquidos seguidos), el clip se corta aquí y empieza otro.")
        hours = c3.number_input("Parar sola tras (horas, 0 = no)", 0.0, 14.0, 10.0, 0.5)
        try:
            import sounddevice as sd
            devs = [(i, d["name"]) for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0]
            default_in = sd.default.device[0]
        except Exception as e:
            devs, default_in = [], None
            st.warning(f"No se pudo listar micrófonos: {e}")
        dev = st.selectbox("Micrófono", devs, format_func=lambda x: x[1],
                           index=next((k for k, (i, _) in enumerate(devs) if i == default_in), 0)) if devs else None
        if st.button("🎙️ Empezar a grabar", type="primary"):
            cmd = [sys.executable, str(ROOT / "snore_record.py"), "--out", str(SNORE), "--clips", str(clips),
                   "--clip-max", str(gap)]
            if hours:
                cmd += ["--hours", str(hours)]
            if dev:
                cmd += ["--device", str(dev[0])]
            rec_log = LOGS / f"record_{datetime.now():%Y-%m-%d_%H%M%S}.log"
            fh = rec_log.open("a")
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=fh, stderr=fh, stdin=subprocess.DEVNULL, start_new_session=True)
            LAST_REC_LOG.write_text(str(rec_log))
            log.info("RECORD start pid=%s log=%s cmd=%s", proc.pid, rec_log.name, " ".join(cmd))
            import time
            time.sleep(2.5)
            st.rerun()
        last = Path(LAST_REC_LOG.read_text()) if LAST_REC_LOG.exists() else None
        if last and last.exists() and last.stat().st_size:
            txt = last.read_text()
            if "Traceback" in txt or "Error" in txt:
                st.error("La última grabación terminó con un error. Revisa **Registros**.")
            with st.expander("Registro de la última grabación"):
                st.code(txt[-3000:])

    else:
        @st.fragment(run_every="3s")
        def live():
            rec, s = is_recording()
            if not rec:
                st.rerun()
            started = datetime.fromisoformat(s["started"])
            c = st.columns(5)
            c[0].metric("Grabando desde", started.strftime("%H:%M"))
            c[1].metric("Duración", str(datetime.now() - started).split(".")[0])
            c[2].metric("Nivel actual", f"{s['last_db']:.0f} dB" if s.get("last_db") is not None else "—")
            c[3].metric("Clips", s.get("clips", 0), f"{s.get('clips_impulse', 0)} golpes", delta_color="off")
            c[4].metric("Huecos", len(s.get("gaps", [])))
            st.write(("✅ caffeinate activo: el Mac no se suspenderá" if s.get("caffeinate") else "⚠️ caffeinate NO activo")
                     + ("  ·  ⚠️ **Funcionando con batería: enchufa el Mac**" if s.get("on_battery") else "  ·  🔌 Enchufado"))
            if s.get("sampling"):
                st.info("Actividad continua (¿ronquidos?): guardando una muestra cada 5 min. Los golpes secos siguen teniendo clip siempre.")
            if s.get("gaps"):
                st.warning("Huecos en la grabación: " + ", ".join(f"{g['from'][11:16]}→{g['to'][11:16]} ({g['seconds']} s)" for g in s["gaps"]))
            f = Path(s["csv"])
            if f.exists():
                try:
                    d = pd.read_csv(f).tail(1200)  # last 10 min
                    d["time"] = pd.to_datetime(d.time)
                    st.line_chart(d.set_index("time").db, height=200)
                except Exception:
                    pass
        live()
        if st.button("⏹️ Parar grabación", type="primary"):
            log.info("RECORD stop pid=%s", s["pid"])
            os.kill(s["pid"], signal.SIGTERM)
            import time
            for _ in range(20):
                time.sleep(0.5)
                if not pid_alive(s["pid"]):
                    break
            st.success("Grabación parada y caffeinate desactivado.")
            st.rerun()

    manage_recordings()


    recs = recordings()
    if recs:
        st.subheader("Revisar una grabación")
        st.caption("Sin necesidad de Garmin: útil para pruebas o para escuchar qué pasó a una hora concreta.")
        f = st.selectbox("Grabación", list(reversed(recs)), format_func=lambda x: x.name, key="review_rec")
        try:
            d = load_csv(str(f), f.stat().st_mtime, parse_dates=["time"])
        except Exception as e:
            log.warning("Unreadable recording %s: %s", f.name, e)
            st.warning(f"No se puede leer {f.name} (¿archivo dañado?): {e}")
            d = pd.DataFrame()
        if len(d):
            step = "1s" if len(d) < 20_000 else "5s"
            dd = d.set_index("time").db.resample(step).max().dropna()
            st.line_chart(dd, height=220, y_label="dB", x_label="")
            c = st.columns(3)
            c[0].metric("Duración", f"{(d.time.max() - d.time.min()).total_seconds() / 60:.0f} min")
            c[1].metric("Nivel mediano", f"{d.db.median():.0f} dB")
            c[2].metric("Máximo", f"{d.db.max():.0f} dB")
        cl = clip_index()
        cl = cl[cl.path.str.contains(f"clips_{f.stem}", regex=False)] if len(cl) else cl
        if len(cl):
            st.write(f"**{len(cl)} clips**")
            for c in cl.sort_values("start").itertuples():
                a, b = st.columns([1, 4])
                reason = REASON_ES.get(getattr(c, "reason", None), "")
                a.write(f"{c.start:%H:%M:%S}" + (f"  \n<small>{reason}</small>" if reason else ""), unsafe_allow_html=True)
                b.audio(Path(c.path).read_bytes(), format="audio/wav")
        else:
            st.caption("Sin clips (el grabador necesita 1 minuto para aprender el ruido de fondo antes de guardar clips).")


# --------------------------------------------------------------------------- #
# Garmin
# --------------------------------------------------------------------------- #
def page_garmin():
    st.header("Datos Garmin")
    if not TOKENS.exists():
        st.warning("No hay sesión de Garmin guardada. Inicia sesión una vez desde la terminal:")
        st.code("uv run garmin_exporter.py --start " + date.today().isoformat(), language="bash")
    c1, c2 = st.columns(2)
    start = c1.date_input("Desde", date.today() - timedelta(days=14))
    end = c2.date_input("Hasta", date.today())
    if st.button("⬇️ Exportar de Garmin", type="primary", disabled=not TOKENS.exists()):
        code, _ = run_stream([sys.executable, str(ROOT / "garmin_exporter.py"), "--start", str(start), "--end", str(end),
                              "--out", str(EXPORTS)])
        if code == 0:
            st.success("Exportado.")
        else:
            st.error("Falló la exportación. El detalle está en **Registros**.")
    exports = sorted(EXPORTS.glob("csv_*"), key=lambda p: p.stat().st_mtime, reverse=True)
    if exports:
        st.subheader("Exportaciones")
        st.dataframe(pd.DataFrame([{"carpeta": p.name, "archivos": len(list(p.glob('*.csv'))),
                                    "fecha": datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")} for p in exports]),
                     hide_index=True, width="stretch")
        sm = exports[0] / "sleep__summary.csv"
        if sm.exists():
            s = pd.read_csv(sm)
            p = "dailySleepDTO."
            t = pd.DataFrame({"noche": s.date, "horas": (s[p + "sleepTimeSeconds"] / 3600).round(2),
                              "profundo": s[p + "deepSleepSeconds"] / 60, "ligero": s[p + "lightSleepSeconds"] / 60,
                              "REM": s[p + "remSleepSeconds"] / 60, "despierto": s[p + "awakeSleepSeconds"] / 60}).dropna()
            st.subheader("Fases por noche (min)")
            st.bar_chart(t.set_index("noche")[["profundo", "ligero", "REM", "despierto"]],
                         color=pal()["stages"])


# --------------------------------------------------------------------------- #
# Analyse
# --------------------------------------------------------------------------- #
def page_analyze():
    st.header("Analizar")
    exports = sorted(EXPORTS.glob("csv_*"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not recordings():
        st.info("Aún no hay grabaciones. Graba una noche primero.")
    elif not exports:
        st.info("No hay datos de Garmin. Exporta en **Datos Garmin**.")
    else:
        g = st.selectbox("Datos Garmin", exports, format_func=lambda p: p.name)
        auto = st.toggle("Umbrales automáticos (recomendado)", True)
        c1, c2 = st.columns(2)
        thr = c1.slider("Umbral ronquido (dB sobre el fondo)", 4.0, 25.0, 10.0, 0.5, disabled=auto)
        nthr = c2.slider("Umbral ruido (dB sobre el fondo)", 4.0, 25.0, 10.0, 0.5, disabled=auto)
        if st.button("▶️ Analizar todas las grabaciones", type="primary"):
            cmd = [sys.executable, str(ROOT / "snore_analyze.py"), "--garmin", str(g), "--out", str(ANALYSIS),
                   "--snore", *map(str, recordings())]
            if not auto:
                cmd += ["--threshold", str(thr), "--noise-threshold", str(nthr)]
            code, _ = run_stream(cmd)
            st.cache_data.clear()
            if code == 0:
                st.success("Análisis listo. Míralo en **Explorar noche**.")
            elif code == 2:
                st.warning("No hay ninguna noche que analizar: ninguna grabación coincide con una noche de Garmin "
                           "(el motivo de cada grabación está arriba). Graba una noche entera y exporta Garmin de esa fecha. "
                           "Para revisar una grabación de prueba, usa **Grabar noche → Revisar una grabación**.")
            else:
                st.error("El análisis falló. El detalle está en **Registros**.")

    nights = csv_or_none(ANALYSIS / "nights.csv")
    if nights is not None and len(nights):
        st.subheader("Resumen por noche")
        cols = {"night": "noche", "fell_asleep": "dormido", "min_to_fall_asleep": "min en dormirte",
                "recorded_sleep_min": "min dormido", "snoring_min": "min roncando", "snoring_pct": "% roncando",
                "noises_while_asleep": "sonidos", "your_own_sounds": "tuyos", "external_with_reaction": "externos con reacción",
                "external_woke_you": "te despertaron", "noise_threshold_db": "umbral ruido dB"}
        st.dataframe(nights[[c for c in cols if c in nights]].rename(columns=cols), hide_index=True, width="stretch")


# --------------------------------------------------------------------------- #
# Explore
# --------------------------------------------------------------------------- #
def page_explore():
    st.header("Explorar noche")
    minutes = csv_or_none(ANALYSIS / "minutes.csv", parse_dates=["time"])
    if minutes is None or minutes.empty:
        st.info("Analiza primero en **Analizar**.")
        st.stop()
    nights = sorted(minutes.night.unique(), reverse=True)
    night = st.selectbox("Noche", nights)
    m = minutes[minutes.night == night]
    ev = night_events(night)
    nsum = csv_or_none(ANALYSIS / "nights.csv")
    r = nsum[nsum.night == night].iloc[0] if nsum is not None and (nsum.night == night).any() else None
    if r is not None:
        c = st.columns(5)
        c[0].metric("Dormido", f"{r.recorded_sleep_min / 60:.1f} h")
        c[1].metric(f"Roncando ({r.snoring_pct}%)", f"{r.snoring_min:.0f} min")
        c[2].metric("Sonidos externos", int(r.get("noises_while_asleep", 0) or 0) - int(r.get("your_own_sounds", 0) or 0))
        c[3].metric("Con reacción", int(r.get("external_with_reaction", 0) or 0))
        c[4].metric("En dormirte", f"{r.min_to_fall_asleep:.0f} min" if pd.notna(r.get("min_to_fall_asleep")) else "—")

    files = tuple((str(p), p.stat().st_mtime) for p in recordings())
    loud = loudness_for(str(m.time.min() - pd.Timedelta("1h")), str(m.time.max() + pd.Timedelta("30min")), files)

    fig = make_subplots(rows=5, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.18, 0.32, 0.17, 0.17, 0.16],
                        subplot_titles=("Fases de sueño", "Sonido (dB)", "SpO2 (%)", "Pulso (lpm)", "Movimiento"))
    P = pal()
    st_y = m.stage.map(STAGE_Y)
    fig.add_trace(go.Scatter(x=m.time, y=st_y, mode="lines", line=dict(shape="hv", color=P["stage_line"], width=2),
                             text=m.stage.map(STAGE_ES), hovertemplate="%{x|%H:%M} %{text}<extra></extra>", name="fase"), 1, 1)
    fig.update_yaxes(tickvals=[0, 1, 2, 3], ticktext=["profundo", "ligero", "REM", "despierto"], row=1, col=1)
    if len(loud):
        fig.add_trace(go.Scatter(x=loud.time, y=loud.db, mode="lines", line=dict(color=P["loud"], width=1),
                                 name="dB", hovertemplate="%{x|%H:%M:%S} %{y:.0f} dB<extra></extra>"), 2, 1)
    if len(ev):
        for e in ev[ev.event == "ronquido"].itertuples():
            fig.add_vrect(x0=e.start, x1=e.end, fillcolor=P["snore"], opacity=0.25, line_width=0, row="all", col=1)
        nz = ev[ev.event == "ruido"]
        if len(nz):
            def kind(r):
                if r.source == "tú":
                    return "you"
                return "react" if r.verdict not in ("sin reacción",) else "noreact"
            kinds = [kind(r) for r in nz.itertuples()]
            # In colour-blind mode the shape carries the meaning too, not just the colour.
            shapes = ({"react": "triangle-down", "noreact": "circle", "you": "x-thin-open"} if st.session_state.colorblind
                      else {"react": "triangle-down", "noreact": "triangle-down", "you": "triangle-down"})
            y = [loud.db.max() + 2 if len(loud) else 0] * len(nz)
            fig.add_trace(go.Scatter(x=nz.start, y=y, mode="markers",
                                     marker=dict(size=11, color=[P[k] for k in kinds], symbol=[shapes[k] for k in kinds],
                                                 line=dict(width=2, color=[P[k] for k in kinds])), text=nz.predicted + " · " + nz.detail,
                                     hovertemplate="%{x|%H:%M:%S}<br>%{text}<extra></extra>", name="ruidos"), 2, 1)
    for row, col, colr in ((3, "spo2", P["spo2"]), (4, "hr", P["hr"]), (5, "movement", P["movement"])):
        if col in m:
            fig.add_trace(go.Scatter(x=m.time, y=m[col], mode="lines", line=dict(color=colr, width=1.3), name=col,
                                     hovertemplate="%{x|%H:%M} %{y:.1f}<extra></extra>"), row, 1)
    fig.update_layout(height=820, showlegend=False, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified")
    st.plotly_chart(fig, width="stretch")
    if st.session_state.colorblind:
        st.caption("Franjas rosas = ronquido · ▼ naranja = ruido externo con reacción · ● azul = externo sin reacción · ✕ gris = ruido tuyo")
    else:
        st.caption("Franjas moradas = ronquido · ▼ rojo = ruido externo con reacción · ▼ naranja = externo sin reacción · ▼ gris = ruido tuyo")

    if len(ev):
        st.subheader("Eventos")
        show = ev.assign(hora=ev.start.dt.strftime("%H:%M:%S"))[["hora", "event", "predicted", "detail"]]
        st.dataframe(show.rename(columns={"event": "tipo", "predicted": "clasificación", "detail": "detalle"}),
                     hide_index=True, width="stretch")


# --------------------------------------------------------------------------- #
# Verify
# --------------------------------------------------------------------------- #
def page_verify():
    st.header("Verificar con clips")
    st.markdown("Escucha cada evento y marca si la clasificación es correcta. Así sabrás cuánto fiarte del análisis "
                "(y con tus correcciones se puede ajustar).")
    minutes = csv_or_none(ANALYSIS / "minutes.csv", parse_dates=["time"])
    if minutes is None or minutes.empty:
        st.info("Analiza primero en **Analizar**.")
        st.stop()
    night = st.selectbox("Noche", sorted(minutes.night.unique(), reverse=True))
    ev = night_events(night)
    clips = clip_index()
    labels = load_labels()

    if len(labels):
        lab = labels[labels.correct.isin(["sí", "no"])]
        if len(lab):
            st.subheader("Fiabilidad según tus revisiones")
            acc = lab.groupby("predicted").agg(revisados=("correct", "size"),
                                               aciertos=("correct", lambda x: int((x == "sí").sum())))
            acc["% acierto"] = (100 * acc.aciertos / acc.revisados).round(0)
            acc.index.name = "clasificación"
            c1, c2 = st.columns([1, 2])
            c1.metric(f"Acierto global ({len(lab)} revisados)", f"{100 * (lab.correct == 'sí').mean():.0f}%")
            c2.dataframe(acc, width="stretch")
            wrong = lab[lab.correct == "no"]
            if len(wrong):
                with st.expander(f"Errores ({len(wrong)}): qué era en realidad"):
                    st.dataframe(pd.crosstab(wrong.predicted, wrong.real_type), width="stretch")

    if ev.empty:
        st.info("No hay eventos detectados esta noche.")
        st.stop()

    found = [clip_for(t, clips) for t in ev.start]
    ev["clip_path"] = [c.path if c is not None else None for c in found]
    ev["clip_start"] = [c.start if c is not None else pd.NaT for c in found]
    ev["has_clip"] = ev.clip_path.notna()
    reviewed = set(labels.event_id)
    c1, c2, c3 = st.columns(3)
    only_clip = c1.toggle("Solo eventos con clip", True)
    only_pending = c2.toggle("Solo sin revisar", False)
    kinds = c3.multiselect("Tipos", sorted(ev.predicted.unique()))
    v = ev
    if only_clip:
        v = v[v.has_clip]
    if only_pending:
        v = v[~v.event_id.isin(reviewed)]
    if kinds:
        v = v[v.predicted.isin(kinds)]
    st.caption(f"{len(v)} eventos · {int(ev.has_clip.sum())} de {len(ev)} tienen clip · {len(reviewed & set(ev.event_id))} revisados")

    PAGE = 15
    pages = max(1, (len(v) + PAGE - 1) // PAGE)
    pg = st.number_input("Página", 1, pages, 1) if pages > 1 else 1
    for e in v.iloc[(pg - 1) * PAGE: pg * PAGE].itertuples():
        prev = labels[labels.event_id == e.event_id]
        mark = ("✅" if prev.correct.iloc[0] == "sí" else "❌" if prev.correct.iloc[0] == "no" else "❔") if len(prev) else "•"
        with st.container(border=True):
            a, b = st.columns([2, 3])
            a.markdown(f"**{mark} {e.start:%H:%M:%S}** · {e.predicted}  \n<small>{e.detail}</small>", unsafe_allow_html=True)
            if e.has_clip:
                off = max(0, int((e.start - e.clip_start).total_seconds()) - 1)
                a.audio(Path(e.clip_path).read_bytes(), format="audio/wav", start_time=off)
            else:
                a.caption("Sin clip para este momento")
            with b.form(f"f_{e.event_id}", border=False):
                cc = st.columns([1, 2])
                prev_ok = prev.correct.iloc[0] if len(prev) else None
                ok = cc[0].radio("¿Correcto?", ["sí", "no", "no sé"], horizontal=False,
                                 index=["sí", "no", "no sé"].index(prev_ok) if prev_ok in ("sí", "no", "no sé") else None,
                                 key=f"ok_{e.event_id}")
                prev_type = prev.real_type.iloc[0] if len(prev) and isinstance(prev.real_type.iloc[0], str) else None
                real = cc[1].selectbox("Si no, ¿qué era?", REAL_TYPES,
                                       index=REAL_TYPES.index(prev_type) if prev_type in REAL_TYPES else None,
                                       key=f"rt_{e.event_id}", placeholder="elige…")
                note = cc[1].text_input("Nota", value=prev.note.iloc[0] if len(prev) and isinstance(prev.note.iloc[0], str) else "",
                                        key=f"nt_{e.event_id}")
                if st.form_submit_button("Guardar"):
                    if ok is None:
                        st.warning("Elige sí / no / no sé")
                    else:
                        save_label({"event_id": e.event_id, "night": night, "event": e.event, "predicted": e.predicted,
                                    "correct": ok, "real_type": real if ok == "no" else e.predicted if ok == "sí" else real,
                                    "note": note, "reviewed_at": datetime.now().isoformat(timespec="seconds")})
                        st.rerun()

    orphan = clips[[not ((ev.start >= c.start - pd.Timedelta("1s")) & (ev.start <= c.end)).any() for c in clips.itertuples()]] if len(clips) else clips
    m_night = minutes[minutes.night == night]
    orphan = orphan[(orphan.start >= m_night.time.min() - pd.Timedelta("2h")) & (orphan.start <= m_night.time.max() + pd.Timedelta("1h"))] if len(orphan) else orphan
    if len(orphan):
        with st.expander(f"Clips sin evento detectado ({len(orphan)}): ¿se le escapó algo al análisis?"):
            for c in orphan.itertuples():
                st.write(f"{c.start:%H:%M:%S}")
                st.audio(Path(c.path).read_bytes(), format="audio/wav")


# --------------------------------------------------------------------------- #
# Logs
# --------------------------------------------------------------------------- #
def page_logs():
    st.header("Registros")
    st.caption(f"Carpeta: `{LOGS}`")
    files = sorted(LOGS.glob("*.log*"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        st.info("Aún no hay registros.")
        return
    app_log = LOGS / "app.log"
    if app_log.exists():
        errs = [l for l in app_log.read_text(errors="replace").splitlines() if " ERROR " in l]
        if errs:
            st.error(f"{len(errs)} errores en app.log. Últimos:")
            st.code("\n".join(errs[-10:]))
        else:
            st.success("Sin errores en app.log.")
    f = st.selectbox("Archivo", files, format_func=lambda p: f"{p.name}  ({datetime.fromtimestamp(p.stat().st_mtime):%Y-%m-%d %H:%M})")
    txt = f.read_text(errors="replace")
    only_err = st.toggle("Solo errores y avisos")
    lines = txt.splitlines()
    if only_err:
        lines = [l for l in lines if any(k in l for k in ("ERROR", "WARNING", "Traceback", "Error", "error"))]
    st.code("\n".join(lines[-500:]) or "(vacío)")
    st.download_button("Descargar", txt, file_name=f.name)


PAGES = {"Grabar noche": page_record, "Datos Garmin": page_garmin, "Analizar": page_analyze,
         "Explorar noche": page_explore, "Verificar con clips": page_verify, "Registros": page_logs}
try:
    PAGES[page]()
except Exception as e:  # st.stop()/st.rerun() are BaseException, so they pass through
    log.exception("Error in page '%s'", page)
    st.error(f"Ha ocurrido un error. Queda guardado en **Registros** (`{LOGS / 'app.log'}`).")
    st.exception(e)
