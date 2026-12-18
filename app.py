"""Acoustic-Drift: Risk-Aware Predictive Maintenance & Production Scheduler (Factory OS UI)."""
import hashlib
import html
import io
import wave

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import qrcode
import streamlit as st

from audio_analyzer import analyze_audio, synthetic_wav
from scheduler_engine import run_schedule
from state_manager import get_shared_state

st.set_page_config(page_title="Acoustic-Drift · Factory OS", page_icon="🎛️", layout="wide")
state = get_shared_state()

# ------------------------------------------------------------------ Theme / CSS
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@500;600&display=swap');
:root{--bg:#0a1018;--panel:#101a28;--panel2:#0d1522;--line:rgba(148,163,184,.16);--text:#e4ebf5;--muted:#8a9bb3;
--ok:#10b981;--warn:#f59e0b;--crit:#ef4444;--cyan:#38bdf8;--mono:'IBM Plex Mono',ui-monospace,Menlo,Consolas,monospace}
html,body,.stApp,[data-testid="stAppViewContainer"]{font-family:'IBM Plex Sans',system-ui,-apple-system,Segoe UI,sans-serif}
.stApp{background:radial-gradient(1200px 500px at 15% -10%,rgba(56,189,248,.07),transparent 60%),var(--bg)}
.block-container{padding-top:2.2rem;padding-bottom:3rem;max-width:1400px}
#MainMenu,footer,[data-testid="stDecoration"]{visibility:hidden}
header[data-testid="stHeader"]{background:transparent}
[data-testid="stStatusWidget"]{visibility:hidden}
[data-stale="true"]{opacity:1 !important;transition:none !important}
[data-testid="stElementContainer"]:has(style),.element-container:has(style){display:none}
[data-testid="stSidebar"]{background:var(--panel2);border-right:1px solid var(--line)}
.stButton>button{width:100%;min-height:3rem;font-weight:600;border-radius:12px;border:1px solid var(--line);background:var(--panel)}
.stButton>button:hover{border-color:var(--cyan);color:var(--text)}

.sev-NORMAL{--acc:var(--ok);--acc-bg:rgba(16,185,129,.12);--acc-glow:rgba(16,185,129,.28)}
.sev-WARNING{--acc:var(--warn);--acc-bg:rgba(245,158,11,.13);--acc-glow:rgba(245,158,11,.35)}
.sev-CRITICAL{--acc:var(--crit);--acc-bg:rgba(239,68,68,.14);--acc-glow:rgba(239,68,68,.45)}
.sev-IDLE{--acc:#64748b;--acc-bg:rgba(100,116,139,.12);--acc-glow:rgba(100,116,139,.2)}
@keyframes pulse{50%{opacity:.6}}
@keyframes glow{0%,100%{box-shadow:0 0 0 1px var(--acc),0 0 10px var(--acc-glow)}50%{box-shadow:0 0 0 1px var(--acc),0 0 34px var(--acc-glow)}}
@keyframes rise{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}
@media (prefers-reduced-motion:reduce){*{animation:none !important}}

.pill{display:inline-flex;align-items:center;gap:.4rem;padding:.22rem .7rem;border-radius:999px;font-size:.72rem;font-weight:700;
letter-spacing:.05em;color:var(--acc);background:var(--acc-bg);border:1px solid var(--acc);white-space:nowrap}
.pill .dot{width:.5rem;height:.5rem;border-radius:50%;background:var(--acc)}
.pill.sev-CRITICAL .dot{animation:pulse .9s infinite}

.hub-head{display:flex;justify-content:space-between;align-items:flex-end;gap:1rem;margin-bottom:1.1rem;flex-wrap:wrap}
.hub-title{font-size:1.9rem;font-weight:700;letter-spacing:-.01em;line-height:1.1;color:var(--text)}
.hub-sub{color:var(--muted);font-size:.95rem;margin-top:.3rem}
.live{display:inline-flex;align-items:center;gap:.45rem;font-family:var(--mono);font-size:.78rem;color:var(--ok);
border:1px solid rgba(16,185,129,.4);padding:.25rem .7rem;border-radius:6px;background:rgba(16,185,129,.08)}
.live i{width:.5rem;height:.5rem;border-radius:50%;background:var(--ok);animation:pulse 1.6s infinite}

.pipe{display:grid;grid-template-columns:1fr auto 1fr auto 1fr auto 1fr;gap:.5rem;align-items:stretch;margin-bottom:1rem}
.step{display:flex;gap:.75rem;align-items:center;padding:.8rem 1rem;border-radius:14px;background:var(--panel);
border:1px solid var(--line);border-left:3px solid var(--acc);min-width:0}
.step.sev-CRITICAL{animation:glow 1.1s infinite;background:linear-gradient(90deg,var(--acc-bg),var(--panel) 70%)}
.step.sev-WARNING,.step.sev-NORMAL{background:linear-gradient(90deg,var(--acc-bg),var(--panel) 70%)}
.step.sev-IDLE{opacity:.7}
.step-n{flex:0 0 1.9rem;height:1.9rem;border-radius:8px;display:grid;place-items:center;font-family:var(--mono);font-weight:600;
color:var(--acc);background:var(--acc-bg);border:1px solid var(--acc)}
.step-t{font-weight:600;font-size:.95rem;color:var(--text)}
.step-s{font-size:.78rem;color:var(--muted);margin-top:.1rem;overflow:hidden;text-overflow:ellipsis}
.arrow{color:var(--muted);align-self:center;font-size:1.4rem}

.banner{padding:.9rem 1.2rem;border-radius:14px;font-weight:600;margin:0 0 1rem 0;font-size:1.02rem;color:var(--acc);
background:var(--acc-bg);border:1px solid var(--acc)}
.banner.sev-WARNING{animation:pulse 1.6s infinite}
.banner.sev-CRITICAL{animation:glow 1s infinite}

.kpis{display:grid;grid-template-columns:repeat(5,1fr);gap:.8rem;margin-bottom:1.3rem}
.kpi{background:var(--panel);border:1px solid var(--line);border-top:3px solid var(--acc);border-radius:14px;padding:.9rem 1.05rem}
.kpi-l{font-size:.78rem;color:var(--muted);font-weight:500}
.kpi-v{font-family:var(--mono);font-size:1.75rem;font-weight:600;margin:.25rem 0 .15rem;color:var(--text);white-space:nowrap}
.kpi-s{font-size:.78rem;color:var(--muted)}
.kpi-s.good{color:var(--ok)}.kpi-s.bad{color:var(--warn)}
.kpi.hero{background:linear-gradient(160deg,rgba(16,185,129,.16),var(--panel) 65%);border-color:rgba(16,185,129,.45)}
.kpi.hero .kpi-v{color:#6ee7b7}

.sec{font-size:.95rem;font-weight:600;color:var(--text);margin:.4rem 0 .6rem 0}
.sec span{color:var(--muted);font-weight:400;margin-left:.5rem;font-size:.82rem}
.mcards{display:grid;grid-template-columns:repeat(3,1fr);gap:.9rem;margin-bottom:1.4rem}
.mcard{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:1.05rem 1.15rem;transition:border-color .3s}
.mcard.sev-WARNING{border-color:var(--acc);box-shadow:0 0 0 1px var(--acc),0 0 26px var(--acc-glow)}
.mcard.sev-CRITICAL{border-color:var(--acc);animation:glow 1.1s infinite;background:linear-gradient(180deg,var(--acc-bg),var(--panel) 55%)}
.mcard.absorb{border-color:rgba(56,189,248,.65);box-shadow:0 0 0 1px rgba(56,189,248,.5),0 0 24px rgba(56,189,248,.2)}
.mc-top{display:flex;justify-content:space-between;align-items:flex-start;gap:.5rem}
.mc-name{font-size:1.25rem;font-weight:700;color:var(--text)}
.mc-role{font-size:.82rem;color:var(--muted)}
.mc-hl{display:flex;justify-content:space-between;font-size:.8rem;color:var(--muted);margin:.9rem 0 .35rem}
.mc-hl b{font-family:var(--mono);color:var(--text)}
.bar{height:8px;border-radius:99px;background:rgba(148,163,184,.15);overflow:hidden}
.bar i{display:block;height:100%;border-radius:99px;background:var(--acc)}
.mc-stats{display:grid;grid-template-columns:repeat(3,1fr);gap:.5rem;margin:.9rem 0 .7rem}
.mc-stats div{background:var(--panel2);border:1px solid var(--line);border-radius:10px;padding:.5rem .6rem}
.mc-stats b{display:block;font-family:var(--mono);font-size:1.15rem;color:var(--text)}
.mc-stats span{font-size:.72rem;color:var(--muted)}
.mc-note{font-size:.84rem;font-weight:500;color:var(--muted)}
.mc-note.warn{color:var(--warn)}.mc-note.crit{color:#fca5a5}.mc-note.absorb{color:var(--cyan)}

.diag{padding:.75rem 1.05rem;border-radius:12px;margin:.2rem 0 .8rem 0;font-weight:500;color:var(--acc);background:var(--acc-bg);border:1px solid var(--acc)}
.cap{color:var(--muted);font-size:.8rem;margin:.2rem 0 .7rem}
.tbl{width:100%;border-collapse:collapse;font-size:.88rem}
.tbl th{color:var(--muted);font-weight:500;text-align:left;padding:.5rem .6rem;border-bottom:1px solid var(--line)}
.tbl td{padding:.5rem .6rem;border-bottom:1px solid rgba(148,163,184,.08);color:var(--text)}
.tbl tr.moved td{background:rgba(245,158,11,.07)}
.chip{padding:.12rem .55rem;border-radius:6px;font-size:.74rem;font-weight:600;color:var(--acc);background:var(--acc-bg);border:1px solid var(--acc)}
.tl{max-height:430px;overflow-y:auto;border-left:2px solid var(--line);margin-left:.4rem;padding-left:1rem}
.ev{display:flex;gap:.8rem;align-items:baseline;padding:.45rem 0;border-bottom:1px solid rgba(148,163,184,.07);position:relative}
.ev:before{content:"";position:absolute;left:-1.34rem;top:.95rem;width:.55rem;height:.55rem;border-radius:50%;background:var(--acc)}
.ev-t{font-family:var(--mono);font-size:.76rem;color:var(--muted);flex:0 0 4.6rem}
.ev-b{flex:0 0 5.6rem;text-align:center;font-size:.68rem;font-weight:700;letter-spacing:.05em;padding:.12rem 0;border-radius:6px;
color:var(--acc);background:var(--acc-bg);border:1px solid var(--acc)}
.ev-m{font-size:.86rem;color:var(--text)}
.t-SYSTEM{--acc:#94a3b8;--acc-bg:rgba(148,163,184,.12)}.t-SENSOR{--acc:#38bdf8;--acc-bg:rgba(56,189,248,.12)}
.t-SOLVER{--acc:#a78bfa;--acc-bg:rgba(167,139,250,.13)}.t-ANOMALY{--acc:#ef4444;--acc-bg:rgba(239,68,68,.14)}
.t-RECOVERY{--acc:#10b981;--acc-bg:rgba(16,185,129,.12)}.t-CONFIG{--acc:#f59e0b;--acc-bg:rgba(245,158,11,.12)}

.sb-brand{font-weight:700;font-size:1.15rem;margin-bottom:.6rem;color:var(--text)}
.sb-brand span{color:var(--cyan);font-weight:500;margin-left:.4rem;font-size:.85rem}
.sb-h{font-weight:600;font-size:.92rem;margin-bottom:.2rem}
[data-testid="stTabs"] button[role="tab"]{font-weight:600}

@media (max-width:1000px){
.pipe{grid-template-columns:1fr}.arrow{display:none}
.kpis{grid-template-columns:repeat(2,1fr)}.mcards{grid-template-columns:1fr}}
</style>
"""

SENSOR_CSS = """
<style>
[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],[data-testid="collapsedControl"],
[data-testid="stExpandSidebarButton"]{display:none}
.block-container{max-width:480px;padding-top:1.2rem;padding-left:1rem;padding-right:1rem}
.edge{background:var(--panel);border:1px solid var(--line);border-radius:20px;padding:1.2rem 1.2rem 1.1rem;
border-top:4px solid var(--acc)}
.edge.sev-CRITICAL{animation:glow 1s infinite}
.edge.sev-WARNING{box-shadow:0 0 0 1px var(--acc),0 0 24px var(--acc-glow)}
.edge-row{display:flex;justify-content:space-between;align-items:center}
.edge-tag{font-size:.78rem;color:var(--muted);font-weight:600}
.edge-name{font-family:var(--mono);font-size:2rem;font-weight:600;margin:.35rem 0 .1rem;color:var(--text)}
.edge-sub{font-size:.85rem;color:var(--muted);margin-bottom:.9rem}
.step-lbl{font-weight:600;margin:1.3rem 0 .4rem;color:var(--text)}
.step-lbl span{color:var(--muted);font-weight:400;font-size:.85rem;margin-left:.4rem}
[data-testid="stAudioInput"]{border-radius:16px}
.res{background:var(--panel);border:1px solid var(--line);border-left:4px solid var(--acc);border-radius:16px;
padding:1rem 1.1rem;margin-top:1rem;animation:rise .35s ease-out}
.res-v{font-weight:600;color:var(--acc);margin-bottom:.8rem}
.res-g{display:grid;grid-template-columns:1fr 1fr;gap:.6rem}
.res-g div{background:var(--panel2);border:1px solid var(--line);border-radius:12px;padding:.6rem .75rem}
.res-g b{display:block;font-family:var(--mono);font-size:1.45rem;color:var(--text)}
.res-g span{font-size:.75rem;color:var(--muted)}
.sync{display:inline-flex;align-items:center;gap:.45rem;margin-top:.85rem;padding:.35rem .85rem;border-radius:999px;font-size:.82rem;
font-weight:600;color:var(--ok);background:rgba(16,185,129,.12);border:1px solid var(--ok)}
.empty{margin-top:1rem;padding:.9rem 1rem;border:1px dashed var(--line);border-radius:14px;color:var(--muted);font-size:.9rem}
.st-key-btn_normal button{border-left:5px solid var(--ok)}
.st-key-btn_warn button{border-left:5px solid var(--warn)}
.st-key-btn_crit button{border-left:5px solid var(--crit);background:rgba(239,68,68,.12)}
.st-key-btn_reset button{min-height:2.4rem;font-weight:500;color:var(--muted)}
.back{text-align:center;margin-top:1.2rem;font-size:.85rem}.back a{color:var(--muted)}
</style>
"""

SEV = {
    "NORMAL": {"label": "HEALTHY", "color": "#10b981"},
    "WARNING": {"label": "WEAR WARNING", "color": "#f59e0b"},
    "CRITICAL": {"label": "LOCKED - MAINTENANCE", "color": "#ef4444"},
}
SOURCES = {"microphone": "Phone mic", "demo-normal": "Demo: normal hum", "demo-warning": "Demo: bearing wear",
           "demo-drift": "Demo: critical drift", "simulated": "Simulated fault"}
ROLES = {"CNC-Alpha": "High-Speed Primary", "CNC-Beta": "Secondary", "CNC-Gamma": "Backup"}
GRID = "rgba(148,163,184,.14)"
FONT = dict(family="IBM Plex Sans, system-ui, sans-serif", color="#c7d2e3", size=12)


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def pill(sev: str) -> str:
    return f'<span class="pill sev-{sev}"><i class="dot"></i>{SEV[sev]["label"]}</span>'


def banner(text: str, sev: str):
    icon = {"NORMAL": "🟢", "WARNING": "🟠", "CRITICAL": "🔴"}[sev]
    st.markdown(f'<div class="banner sev-{sev}">{icon} {html.escape(text)}</div>', unsafe_allow_html=True)


def warning_wav(duration: float = 3.0, rate: int = 16000) -> io.BytesIO:
    """Demo clip: quiet 400 Hz tone plus rising 1.8-3.3 kHz content, i.e. early bearing wear (HF breach only)."""
    rng = np.random.default_rng()
    t = np.arange(int(duration * rate)) / rate
    x = 0.012 * np.sin(2 * np.pi * 400 * t)
    for f in (1800, 2200, 2800, 3300):
        x = x + 0.008 * np.sin(2 * np.pi * f * t)
    x = x + 0.001 * rng.standard_normal(len(t))
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(pcm.tobytes())
    buf.seek(0)
    return buf


def process_wav(wav, source: str, simulated_fault: bool = False):
    try:
        res = analyze_audio(wav, state.get_thresholds())
    except Exception as exc:  # short/corrupt audio
        st.error(f"Could not analyze audio: {exc}")
        return
    if simulated_fault:
        state.trigger_simulated_anomaly(res)
    else:
        state.update_telemetry(res, source=source)


# ------------------------------------------------------------------ Phone sensor
def sensor_ui():
    inject_css()
    st.markdown(SENSOR_CSS, unsafe_allow_html=True)
    snap = state.snapshot()
    m = snap["metrics"]
    sev = m["drift_severity"]

    st.markdown(
        f'<div class="edge sev-{sev}"><div class="edge-row"><span class="edge-tag">EDGE NODE</span>{pill(sev)}</div>'
        f'<div class="edge-name">CNC-ALPHA</div>'
        f'<div class="edge-sub">High-speed primary · connected to Factory Control Hub</div>'
        f'<div class="mc-hl"><span>Machine health</span><b>{m["health_score"]:.0f}%</b></div>'
        f'<div class="bar"><i style="width:{m["health_score"]:.0f}%"></i></div></div>', unsafe_allow_html=True)

    st.markdown('<div class="step-lbl">Record the machine<span>3–5 seconds, hold near the spindle</span></div>',
                unsafe_allow_html=True)
    audio = st.audio_input("Tap to record machine sound", sample_rate=16000, key="sensor_audio",
                           label_visibility="collapsed")
    cur_sig = None
    if audio is not None:
        data = audio.getvalue()
        cur_sig = hashlib.md5(data).hexdigest()
        if st.session_state.get("last_sig") != cur_sig:
            st.session_state["last_sig"] = cur_sig
            process_wav(io.BytesIO(data), "microphone")
            st.rerun()

    st.markdown('<div class="step-lbl">Or run a demo scenario<span>for live demos</span></div>', unsafe_allow_html=True)
    if st.button("🟢  Normal Hum", key="btn_normal"):
        process_wav(synthetic_wav("normal"), "demo-normal"); st.rerun()
    if st.button("🟠  Bearing Wear Warning", key="btn_warn"):
        process_wav(warning_wav(), "demo-warning"); st.rerun()
    if st.button("🔴  Critical Acoustic Drift", key="btn_crit"):
        process_wav(synthetic_wav("drift"), "demo-drift", simulated_fault=True); st.rerun()

    snap = state.snapshot()
    m = snap["metrics"]
    sev = m["drift_severity"]
    if snap["last_update"] is not None:
        verdict = {"NORMAL": "Machine sounds healthy.",
                   "WARNING": "Early acoustic drift detected. Hub is re-optimizing the schedule.",
                   "CRITICAL": "Critical drift. Hub is rerouting production now."}[sev]
        st.markdown(
            f'<div class="res sev-{sev}"><div class="res-v">{verdict}</div><div class="res-g">'
            f'<div><b>{m["rms_db"]:.1f} dB</b><span>Sound level</span></div>'
            f'<div><b>{m["peak_freq_hz"]:,.0f} Hz</b><span>Dominant frequency</span></div>'
            f'<div><b>{m["hf_energy_ratio"]:.0f}%</b><span>High-frequency wear</span></div>'
            f'<div><b>{m["health_score"]:.0f}/100</b><span>Health score</span></div></div>'
            f'<div class="sync">✓ Synced to Factory Control Hub · {snap["last_update"].strftime("%H:%M:%S")}</div></div>',
            unsafe_allow_html=True)
    else:
        st.markdown('<div class="empty">No reading yet. Record a sound or tap a demo scenario above.</div>',
                    unsafe_allow_html=True)

    if st.button("Reset machine to healthy", key="btn_reset"):
        state.reset_system()
        if cur_sig:  # keep the old recording from being re-analysed after a reset
            st.session_state["last_sig"] = cur_sig
        st.rerun()
    st.markdown('<div class="back"><a href="?mode=dashboard" target="_self">Open Control Hub dashboard</a></div>',
                unsafe_allow_html=True)


# ------------------------------------------------------------------ Dashboard helpers
def sidebar_controls():
    th = state.get_thresholds()
    sb = st.sidebar
    sb.markdown('<div class="sb-brand">🎛️ Acoustic-Drift<span>Factory OS</span></div>', unsafe_allow_html=True)
    choice = sb.radio("Mode", ["dashboard", "sensor"],
                      format_func={"dashboard": "🖥️ Control Hub", "sensor": "📱 Phone Sensor"}.get, key="mode_radio")
    if choice == "sensor":
        st.query_params["mode"] = "sensor"
        st.rerun()

    qr_card = sb.container(border=True)
    with sb.expander("⚙️ Demo & Threshold Settings"):
        default_url = "http://localhost:8501"
        try:
            host = st.context.headers.get("Host", "localhost:8501")
            default_url = ("http://" if host.startswith(("localhost", "127.")) else "https://") + host
        except Exception:
            pass
        base = st.text_input("Base URL (use your HTTPS deployed URL)", value=default_url).rstrip("/")
        st.caption("Anomaly thresholds")
        db = st.slider("Loudness threshold (dB)", 50, 110, int(th["db_threshold"]), key="s_db")
        hf = st.slider("High-freq energy threshold (%)", 5, 90, int(th["hf_ratio_threshold"]), key="s_hf")
        pk = st.slider("Peak frequency threshold (Hz)", 200, 6000, int(th["peak_freq_threshold"]), step=100, key="s_pk")
        state.set_thresholds(db_threshold=db, hf_ratio_threshold=hf, peak_freq_threshold=pk)

    url = f"{base}/?mode=sensor"
    buf = io.BytesIO()
    qrcode.make(url).save(buf)
    with qr_card:
        st.markdown('<div class="sb-h">📲 Connect Phone Sensor</div>', unsafe_allow_html=True)
        st.image(buf.getvalue(), width=190)
        st.caption("Scan with your phone camera")
        st.code(url, language=None)

    if sb.button("♻️ Reset Factory State", key="sb_reset"):
        state.reset_system(); st.session_state.pop("last_sig", None)


def pipeline_html(snap, sev, k, has_data) -> str:
    m = snap["metrics"]
    src = SOURCES.get(snap["last_source"], snap["last_source"] or "")
    ts = snap["last_update"].strftime("%H:%M:%S") if has_data else ""
    s1 = ("NORMAL", f"{src} · {ts}") if has_data else ("IDLE", "Waiting for sensor")
    s2 = (sev, f"Peak {m['peak_freq_hz']:,.0f} Hz · HF {m['hf_energy_ratio']:.0f}% → {sev.title()}") if has_data \
        else ("IDLE", "Waiting for audio")
    if sev != "NORMAL":
        s3 = (sev, f"{k['rerouted_jobs_count']} jobs moved · solved in {k['solve_time_ms']:.0f} ms")
        s4 = ("NORMAL", f"0 min unplanned downtime · ₹{k['estimated_failure_cost_saved']:,} saved")
    else:
        s3 = ("IDLE", "Standby · schedule already optimal")
        s4 = ("IDLE", "Monitoring · 0 min unplanned downtime")
    titles = ["Edge Mic Capture", "FFT Wear Analysis", "OR-Tools Auto-Reroute", "Downtime Prevented"]
    parts = []
    for i, ((cls, sub), title) in enumerate(zip([s1, s2, s3, s4], titles), 1):
        parts.append(f'<div class="step sev-{cls}"><div class="step-n">{i}</div><div><div class="step-t">{title}</div>'
                     f'<div class="step-s">{html.escape(sub)}</div></div></div>')
        if i < 4:
            parts.append('<div class="arrow">›</div>')
    return '<div class="pipe">' + "".join(parts) + "</div>"


def kpi_html(m, sev, k, has_data, thresholds) -> str:
    d = k["makespan"] - k["baseline_makespan"]
    dcls, dtxt = ("bad", f"+{d} min vs baseline") if d > 0 else ("good", f"{d} min vs baseline") if d < 0 \
        else ("", "same as baseline")

    def card(label, value, sub, sev_cls, extra="", sub_cls=""):
        return (f'<div class="kpi sev-{sev_cls} {extra}"><div class="kpi-l">{label}</div><div class="kpi-v">{value}</div>'
                f'<div class="kpi-s {sub_cls}">{sub}</div></div>')

    cost = k["estimated_failure_cost_saved"]
    return '<div class="kpis">' + "".join([
        card("Machine health", f"{m['health_score']:.0f}/100", f"CNC-Alpha · {SEV[sev]['label'].lower()}", sev),
        card("Acoustic level", f"{m['rms_db']:.1f} dB" if has_data else "—",
             f"alarm above {thresholds['db_threshold']:.0f} dB", "NORMAL" if (not has_data or sev == "NORMAL") else sev),
        card("Optimal makespan", f"{k['makespan']} min", dtxt, "IDLE", sub_cls=dcls),
        card("Jobs rerouted", f"{k['rerouted_jobs_count']}", "of 8 jobs in the shift", "IDLE"),
        card("Avoided breakdown cost", f"₹{cost:,}", "unplanned downtime avoided" if cost else "no fault, no loss",
             "NORMAL", extra="hero" if cost else ""),
    ]) + "</div>"


def machine_cards_html(df, base_df, sev, health, makespan) -> str:
    jobs = df[df["Status"] != "Maintenance"]
    base_jobs = base_df[base_df["Status"] != "Maintenance"]
    out = []
    for name, role in ROLES.items():
        mine = jobs[jobs["Machine"] == name]
        n, busy = len(mine), int(mine["Duration"].sum())
        n_base = int((base_jobs["Machine"] == name).sum())
        util = min(100, round(busy / makespan * 100)) if makespan else 0
        is_alpha = name == "CNC-Alpha"
        card_sev = sev if is_alpha else "NORMAL"
        h = health if is_alpha else 100.0
        extra, note, ncls = "", "Running at planned load", ""
        if is_alpha and sev == "CRITICAL":
            note, ncls = "⛔ Offline · 120 min preventive maintenance", "crit"
        elif is_alpha and sev == "WARNING":
            moved = max(0, n_base - n)
            note, ncls = f"⚠ {moved} job{'s' if moved != 1 else ''} shifted away to protect the machine", "warn"
        elif not is_alpha and sev != "NORMAL" and n > n_base:
            extra, ncls = "absorb", "absorb"
            note = f"▲ Absorbed +{n - n_base} rerouted job{'s' if n - n_base != 1 else ''}"
        elif not is_alpha and sev != "NORMAL" and n != n_base:
            note = "Load rebalanced by the solver"
        out.append(
            f'<div class="mcard sev-{card_sev} {extra}"><div class="mc-top"><div><div class="mc-name">{name}</div>'
            f'<div class="mc-role">{role}</div></div>{pill(card_sev)}</div>'
            f'<div class="mc-hl"><span>Health</span><b>{h:.0f}%</b></div><div class="bar sev-{card_sev}"><i style="width:{h:.0f}%"></i></div>'
            f'<div class="mc-stats"><div><b>{n}</b><span>assigned jobs</span></div><div><b>{util}%</b><span>utilization</span></div>'
            f'<div><b>{busy}</b><span>busy minutes</span></div></div><div class="mc-note {ncls}">{note}</div></div>')
    return '<div class="mcards">' + "".join(out) + "</div>"


def style_fig(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=FONT,
                      height=height, margin=dict(l=10, r=10, t=36, b=10),
                      legend=dict(orientation="h", y=1.12, x=0, bgcolor="rgba(0,0,0,0)"))
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def gantt_figure(df: pd.DataFrame) -> go.Figure:
    colors = {"Scheduled": "#2f6fd6", "Rerouted": "#f59e0b", "Maintenance": "#ef4444"}
    legend_names = {"Scheduled": "Scheduled job", "Rerouted": "↪ Rerouted job", "Maintenance": "Maintenance lock"}
    fig, seen = go.Figure(), set()
    for _, r in df.iterrows():
        st_ = r["Status"]
        maint = st_ == "Maintenance"
        label = "⛔ MAINTENANCE" if maint else (f"↪ {r['Job']}" if st_ == "Rerouted" else r["Job"])
        marker = dict(color=colors[st_], line=dict(color="#0a1018", width=2))
        if maint:
            marker["pattern"] = dict(shape="/", fgcolor="#fecaca", bgcolor="#991b1b", size=9)
        fig.add_trace(go.Bar(
            y=[r["Machine"]], x=[r["Duration"]], base=[r["Start"]], orientation="h", name=legend_names[st_],
            legendgroup=st_, showlegend=st_ not in seen, text=[label], textposition="inside", insidetextanchor="middle",
            textfont=dict(color="#ffffff", size=12), marker=marker,
            hovertemplate=f"<b>{r['Job']}</b><br>{r['Machine']}<br>{r['Start']}–{r['End']} min<br>"
                          f"Priority {r['Priority']} · {st_}<extra></extra>"))
        seen.add(st_)
    style_fig(fig, 340)
    fig.update_layout(barmode="overlay", xaxis_title="Minutes from shift start",
                      yaxis=dict(categoryorder="array", categoryarray=["CNC-Gamma", "CNC-Beta", "CNC-Alpha"],
                                 gridcolor="rgba(0,0,0,0)"), bargap=0.28)
    return fig


def diagnosis(m, th, has_data):
    if not has_data:
        return "Waiting for a sensor reading…", "IDLE"
    peak, hf = m["peak_freq_hz"], m["hf_energy_ratio"]
    if peak >= 1500:
        return f"High-frequency metal friction detected at {peak:,.0f} Hz — bearing wear likely", m["drift_severity"]
    if hf >= th["hf_ratio_threshold"]:
        return f"Rising high-frequency energy ({hf:.0f}% above 1.5 kHz) — early bearing wear likely", m["drift_severity"]
    if m["rms_db"] > th["db_threshold"]:
        return f"Unusually loud vibration at {peak:,.0f} Hz — abnormal load, inspect the machine", m["drift_severity"]
    return f"Low-frequency {peak:,.0f} Hz motor hum — normal operation", "NORMAL"


def comparison_table(df, base_df) -> str:
    jobs = df[df["Status"] != "Maintenance"].set_index("Job")
    base = base_df.set_index("Job")
    rows = []
    for job, r in jobs.iterrows():
        moved = r["Status"] == "Rerouted"
        chip = f'<span class="chip sev-{"WARNING" if moved else "NORMAL"}">{"Rerouted" if moved else "Scheduled"}</span>'
        rows.append(f'<tr class="{"moved" if moved else ""}"><td>{job}</td><td>P{r["Priority"]}</td>'
                    f'<td>{base.loc[job, "Machine"]}</td><td>{base.loc[job, "End"]} min</td>'
                    f'<td>{r["Machine"]}</td><td>{r["End"]} min</td><td>{chip}</td></tr>')
    head = "".join(f"<th>{c}</th>" for c in ["Job", "Priority", "Baseline machine", "Baseline end", "Now on", "New end", "Status"])
    return f'<table class="tbl"><tr>{head}</tr>{"".join(rows)}</table>'


def audit_html(log) -> str:
    items = []
    for e in reversed(log[-60:]):
        kind = e["type"] if e["type"] in {"SYSTEM", "SENSOR", "SOLVER", "ANOMALY", "RECOVERY", "CONFIG"} else "SYSTEM"
        items.append(f'<div class="ev t-{kind}"><span class="ev-t">{html.escape(e["time"])}</span>'
                     f'<span class="ev-b">{kind}</span><span class="ev-m">{html.escape(e["message"]).replace("-&gt;", "→")}</span></div>')
    return '<div class="tl">' + "".join(items) + "</div>"


@st.fragment(run_every="2s")
def live_hub():
    snap = state.snapshot()
    m, th = snap["metrics"], snap["thresholds"]
    sev = m["drift_severity"]
    has_data = snap["last_update"] is not None
    df, k = run_schedule(sev)
    base_df, _ = run_schedule("NORMAL")
    state.note_schedule(sev, k["solve_time_ms"], k["solver_status"], k["makespan"], k["rerouted_jobs_count"])

    st.markdown(pipeline_html(snap, sev, k, has_data), unsafe_allow_html=True)
    if sev == "NORMAL":
        banner("All systems healthy. CNC-Alpha is running at full capacity.", sev)
    elif sev == "WARNING":
        banner(f"Early wear detected on CNC-Alpha. OR-Tools moved {k['rerouted_jobs_count']} jobs away before anything broke.", sev)
    else:
        banner(f"CNC-Alpha locked for maintenance. OR-Tools rerouted {k['rerouted_jobs_count']} jobs to Beta and Gamma. Zero unplanned downtime.", sev)
    st.markdown(kpi_html(m, sev, k, has_data, th), unsafe_allow_html=True)

    st.markdown('<div class="sec">Shop floor<span>live machine status</span></div>', unsafe_allow_html=True)
    st.markdown(machine_cards_html(df, base_df, sev, m["health_score"], k["makespan"]), unsafe_allow_html=True)

    t1, t2, t3 = st.tabs(["📅 Live Production Schedule", "📈 Acoustic Telemetry & FFT", "📜 Live Audit Log"])
    with t1:
        st.plotly_chart(gantt_figure(df), key="gantt_chart")
        st.markdown(f'<div class="cap">OR-Tools CP-SAT · {k["solver_status"]} · {k["solve_time_ms"]} ms · '
                    f'red hatched block = maintenance lock · amber ↪ = job moved from its baseline machine</div>',
                    unsafe_allow_html=True)
        with st.expander("View Detailed Before vs. After Schedule Table"):
            st.markdown(comparison_table(df, base_df), unsafe_allow_html=True)
    with t2:
        text, dsev = diagnosis(m, th, has_data)
        st.markdown(f'<div class="diag sev-{dsev}">🩺 {html.escape(text)}</div>', unsafe_allow_html=True)
        acc = SEV[sev]["color"]
        if snap["waveform"] is None:
            st.info("Waiting for sensor data. Open the phone sensor or use the demo buttons.")
        else:
            a, b = st.columns(2)
            w = snap["waveform"]
            f1 = go.Figure(go.Scatter(x=w[:, 0], y=w[:, 1], line=dict(color=acc, width=1)))
            style_fig(f1, 320).update_layout(title="Waveform", xaxis_title="Time (s)", yaxis_title="Amplitude")
            a.plotly_chart(f1, key="wave_chart")
            fr, mg = snap["fft_freqs"], snap["fft_mags"]
            xmax = max(float(fr.max()), 1600.0)
            f2 = go.Figure(go.Scatter(x=fr, y=mg, fill="tozeroy", line=dict(color="#38bdf8", width=1.2),
                                      fillcolor="rgba(56,189,248,.18)"))
            f2.add_vrect(x0=1500, x1=xmax, fillcolor="#ef4444", opacity=0.16, line_width=0,
                         annotation_text="⚠ Bearing-wear danger zone (>1.5 kHz)", annotation_position="top left",
                         annotation_font=dict(color="#fca5a5", size=12))
            f2.add_vline(x=1500, line_dash="dash", line_color="#ef4444", line_width=1)
            style_fig(f2, 320).update_layout(title="Frequency spectrum (FFT)", xaxis_title="Frequency (Hz)",
                                             yaxis_title="Magnitude", xaxis_range=[0, xmax])
            b.plotly_chart(f2, key="fft_chart")
        h = snap["history"]
        if h:
            hd = pd.DataFrame(h)
            f3 = go.Figure()
            for col, name, color in (("rms_db", "Level (dB)", "#38bdf8"), ("hf_energy_ratio", "HF energy (%)", "#f59e0b"),
                                     ("health_score", "Health score", "#10b981")):
                f3.add_trace(go.Scatter(x=hd["time"], y=hd[col], name=name, mode="lines+markers", line=dict(color=color, width=2)))
            f3.add_hline(y=th["db_threshold"], line_dash="dash", line_color="#ef4444", annotation_text="dB threshold",
                         annotation_font=dict(color="#fca5a5"))
            style_fig(f3, 320).update_layout(title="Rolling telemetry (last 50 readings)")
            st.plotly_chart(f3, key="trend_chart")
    with t3:
        st.markdown(audit_html(snap["audit_log"]), unsafe_allow_html=True)


def dashboard_ui():
    inject_css()
    sidebar_controls()
    st.markdown(
        '<div class="hub-head"><div><div class="hub-title">Acoustic-Drift · Factory Control Hub</div>'
        '<div class="hub-sub">Hear the fault early, reroute the work automatically, keep the line running.</div></div>'
        '<div class="live"><i></i>LIVE · refreshes every 2 s</div></div>', unsafe_allow_html=True)
    live_hub()


# ------------------------------------------------------------------ Routing
if st.query_params.get("mode", "dashboard") == "sensor":
    sensor_ui()
else:
    dashboard_ui()
