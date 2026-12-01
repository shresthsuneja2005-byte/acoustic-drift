"""Acoustic-Drift: Risk-Aware Predictive Maintenance & Production Scheduler."""
import hashlib
import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import qrcode
import streamlit as st

from audio_analyzer import analyze_audio, synthetic_wav
from scheduler_engine import run_schedule
from state_manager import get_shared_state

st.set_page_config(page_title="Acoustic-Drift", page_icon="🎛️", layout="wide")
state = get_shared_state()

st.markdown("""
<style>
.banner{padding:1rem 1.2rem;border-radius:12px;font-weight:600;margin:.5rem 0 1rem 0;font-size:1.05rem}
.ok{background:#12351f;border:1px solid #2ea043;color:#7ee787}
.warn{background:#3d2e08;border:1px solid #d29922;color:#ffd166;animation:pulse 1.6s infinite}
.crit{background:#430f14;border:1px solid #f85149;color:#ff7b72;animation:pulse 0.9s infinite}
@keyframes pulse{50%{opacity:.55}}
.stButton>button{min-height:3rem;font-weight:600}
</style>""", unsafe_allow_html=True)

SEV_STYLE = {"NORMAL": ("ok", "🟢"), "WARNING": ("warn", "🟠"), "CRITICAL": ("crit", "🔴")}
PRIO_COLORS = {5: "#f85149", 4: "#ff9f1c", 3: "#58a6ff", 2: "#3fb950", 1: "#8b949e", 0: "#6e7681"}


def banner(text: str, sev: str):
    cls, icon = SEV_STYLE[sev]
    st.markdown(f'<div class="banner {cls}">{icon} {text}</div>', unsafe_allow_html=True)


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
    snap = state.snapshot()
    m = snap["metrics"]
    st.title("📱 Edge Acoustic Sensor")
    st.caption("Connected to Control Hub · Monitoring **CNC-Alpha** (Primary High-Speed)")
    banner(f"CNC-Alpha status: {m['drift_severity']} · health {m['health_score']:.0f}/100", m["drift_severity"])

    audio = st.audio_input("🎙️ Tap to Record Machine Sound (3–5 sec)", sample_rate=16000, key="sensor_audio")
    if audio is not None:
        data = audio.getvalue()
        sig = hashlib.md5(data).hexdigest()
        if st.session_state.get("last_sig") != sig:
            st.session_state["last_sig"] = sig
            process_wav(io.BytesIO(data), "microphone")
            st.rerun()

    snap = state.snapshot()
    m = snap["metrics"]
    if snap["last_update"] is not None:
        c1, c2, c3 = st.columns(3)
        c1.metric("Level", f"{m['rms_db']:.1f} dB")
        c2.metric("Peak Freq", f"{m['peak_freq_hz']:.0f} Hz")
        c3.metric("HF Wear", f"{m['hf_energy_ratio']:.1f} %")
        msg = {"NORMAL": "Machine sounds healthy.", "WARNING": "Early acoustic drift detected.",
               "CRITICAL": "CRITICAL drift! Hub is rerouting production."}[m["drift_severity"]]
        banner(msg, m["drift_severity"])
    else:
        st.info("No reading yet. Record a sound or use the demo controls below.")

    st.divider()
    st.subheader("Demo Controls")
    if st.button("🔊 Send Normal Hum Sample", use_container_width=True):
        process_wav(synthetic_wav("normal"), "demo-normal"); st.rerun()
    if st.button("🚨 Inject Acoustic Drift Fault", use_container_width=True, type="primary"):
        process_wav(synthetic_wav("drift"), "demo-drift", simulated_fault=True); st.rerun()
    if st.button("🔄 Reset Machine to Healthy", use_container_width=True):
        state.reset_system(); st.session_state.pop("last_sig", None); st.rerun()


# ------------------------------------------------------------------ Dashboard
def sidebar_controls():
    th = state.get_thresholds()
    st.sidebar.subheader("📲 Phone Sensor QR")
    default_url = "http://localhost:8501"
    try:
        host = st.context.headers.get("Host", "localhost:8501")
        default_url = ("http://" if host.startswith(("localhost", "127.")) else "https://") + host
    except Exception:
        pass
    base = st.sidebar.text_input("Base URL (use your HTTPS deployed URL)", value=default_url).rstrip("/")
    url = f"{base}/?mode=sensor"
    buf = io.BytesIO()
    qrcode.make(url).save(buf)
    st.sidebar.image(buf.getvalue(), caption="Scan with phone", use_container_width=True)
    st.sidebar.code(url, language=None)

    st.sidebar.subheader("⚙️ Anomaly Thresholds")
    db = st.sidebar.slider("Loudness threshold (dB)", 50, 110, int(th["db_threshold"]), key="s_db")
    hf = st.sidebar.slider("High-freq energy threshold (%)", 5, 90, int(th["hf_ratio_threshold"]), key="s_hf")
    pk = st.sidebar.slider("Peak frequency threshold (Hz)", 200, 6000, int(th["peak_freq_threshold"]), step=100, key="s_pk")
    state.set_thresholds(db_threshold=db, hf_ratio_threshold=hf, peak_freq_threshold=pk)
    if st.sidebar.button("♻️ Reset Factory State", use_container_width=True):
        state.reset_system(); st.session_state.pop("last_sig", None)


def gantt_figure(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    seen = set()
    for _, r in df.iterrows():
        maint = r["Status"] == "Maintenance"
        key = "Maintenance" if maint else f"Priority {r['Priority']}"
        fig.add_trace(go.Bar(
            y=[r["Machine"]], x=[r["Duration"]], base=[r["Start"]], orientation="h",
            name=key, legendgroup=key, showlegend=key not in seen, text=[r["Job"]], textposition="inside",
            marker=dict(color=PRIO_COLORS[r["Priority"]], pattern_shape="/" if maint else "",
                        line=dict(color="#ff7b72" if r["Status"] == "Rerouted" else "#0d1117", width=2.5)),
            hovertemplate=f"<b>{r['Job']}</b><br>{r['Machine']}<br>{r['Start']}–{r['End']} min<br>"
                          f"Status: {r['Status']}<extra></extra>"))
        seen.add(key)
    fig.update_layout(template="plotly_dark", barmode="overlay", height=380, xaxis_title="Minutes from shift start",
                      yaxis=dict(categoryorder="array", categoryarray=["CNC-Gamma", "CNC-Beta", "CNC-Alpha"]),
                      margin=dict(l=10, r=10, t=30, b=10), title="Production Schedule (red outline = rerouted)")
    return fig


@st.fragment(run_every="2s")
def live_hub():
    snap = state.snapshot()
    m, sev = snap["metrics"], snap["metrics"]["drift_severity"]
    df, k = run_schedule(sev)
    base_df, _ = run_schedule("NORMAL")
    state.note_schedule(sev, k["solve_time_ms"], k["solver_status"], k["makespan"], k["rerouted_jobs_count"])

    c = st.columns(5)
    c[0].metric("Machine Health", f"{m['health_score']:.0f}/100")
    c[1].metric("Acoustic Level", f"{m['rms_db']:.1f} dB")
    c[2].metric("Optimal Makespan", f"{k['makespan']} min", f"{k['makespan'] - k['baseline_makespan']:+d} vs baseline", delta_color="inverse")
    c[3].metric("Jobs Rerouted", k["rerouted_jobs_count"])
    c[4].metric("Avoided Breakdown Cost", f"₹{k['estimated_failure_cost_saved']:,}")

    if sev == "NORMAL":
        banner("All systems healthy. CNC-Alpha running at full capacity.", sev)
    elif sev == "WARNING":
        banner(f"WARNING: acoustic drift on CNC-Alpha. OR-Tools shifted priority jobs away ({k['rerouted_jobs_count']} rerouted).", sev)
    else:
        banner(f"CRITICAL: CNC-Alpha locked offline for maintenance. OR-Tools rerouted all production to Beta/Gamma ({k['rerouted_jobs_count']} jobs).", sev)

    t1, t2, t3 = st.tabs(["📅 Live Production Schedule", "📈 Acoustic Telemetry & FFT", "📜 Live Audit Log"])
    with t1:
        st.plotly_chart(gantt_figure(df), use_container_width=True, key="gantt_chart")
        st.caption(f"Solver: {k['solver_status']} · {k['solve_time_ms']} ms (cached per state)")
        jobs = df[df["Status"] != "Maintenance"].set_index("Job")
        base = base_df.set_index("Job")
        cmp_df = pd.DataFrame({"Priority": jobs["Priority"], "Baseline Machine": base["Machine"],
                               "Baseline End (min)": base["End"], "Current Machine": jobs["Machine"],
                               "Current End (min)": jobs["End"], "Status": jobs["Status"]}).reset_index()
        st.dataframe(cmp_df, use_container_width=True, hide_index=True)
    with t2:
        if snap["waveform"] is None:
            st.info("Waiting for sensor data. Open the phone sensor or use the demo controls.")
        else:
            a, b = st.columns(2)
            w = snap["waveform"]
            f1 = go.Figure(go.Scatter(x=w[:, 0], y=w[:, 1], line=dict(color="#58a6ff", width=1)))
            f1.update_layout(template="plotly_dark", title="Waveform", xaxis_title="Time (s)", yaxis_title="Amplitude",
                             height=330, margin=dict(l=10, r=10, t=40, b=10))
            a.plotly_chart(f1, use_container_width=True, key="wave_chart")
            fr, mg = snap["fft_freqs"], snap["fft_mags"]
            f2 = go.Figure(go.Scatter(x=fr, y=mg, fill="tozeroy", line=dict(color="#ff9f1c", width=1)))
            f2.add_vrect(x0=1500, x1=max(float(fr.max()), 1600), fillcolor="#f85149", opacity=0.15,
                         line_width=0, annotation_text="HF wear band >1.5 kHz", annotation_position="top left")
            f2.update_layout(template="plotly_dark", title="Frequency Spectrum (FFT)", xaxis_title="Frequency (Hz)",
                             yaxis_title="Magnitude", height=330, margin=dict(l=10, r=10, t=40, b=10))
            b.plotly_chart(f2, use_container_width=True, key="fft_chart")
        h = snap["history"]
        if h:
            hd = pd.DataFrame(h)
            f3 = go.Figure()
            f3.add_trace(go.Scatter(x=hd["time"], y=hd["rms_db"], name="Level (dB)", mode="lines+markers"))
            f3.add_trace(go.Scatter(x=hd["time"], y=hd["hf_energy_ratio"], name="HF energy (%)", mode="lines+markers"))
            f3.add_trace(go.Scatter(x=hd["time"], y=hd["health_score"], name="Health score", mode="lines+markers"))
            f3.add_hline(y=snap["thresholds"]["db_threshold"], line_dash="dash", line_color="#f85149",
                         annotation_text="dB threshold")
            f3.update_layout(template="plotly_dark", title="Rolling Telemetry (last 50 readings)", height=330,
                             margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(f3, use_container_width=True, key="trend_chart")
    with t3:
        log = snap["audit_log"][::-1]
        st.dataframe(pd.DataFrame(log, columns=["time", "type", "message"]), use_container_width=True,
                     hide_index=True, height=420)


def dashboard_ui():
    st.title("🖥️ Acoustic-Drift · Factory Control Hub")
    st.caption("Risk-aware predictive maintenance & CP-SAT production scheduling")
    sidebar_controls()
    live_hub()


# ------------------------------------------------------------------ Routing
LABELS = {"dashboard": "🖥️ Control Hub Dashboard", "sensor": "📱 Phone Sensor Mode"}
qp_mode = st.query_params.get("mode", "dashboard")
qp_mode = qp_mode if qp_mode in LABELS else "dashboard"
choice = st.sidebar.radio("Mode", list(LABELS), format_func=LABELS.get, index=list(LABELS).index(qp_mode), key="mode_radio")
if st.query_params.get("mode") != choice:
    st.query_params["mode"] = choice

if choice == "sensor":
    sensor_ui()
else:
    dashboard_ui()
