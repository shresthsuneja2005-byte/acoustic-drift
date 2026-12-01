 🎛️ Acoustic-Drift: Risk-Aware Predictive Maintenance & Production Scheduler

One Streamlit server, two devices, zero manual networking. A **phone** records machine audio and runs real DSP; a **laptop** shows live telemetry and an OR-Tools CP-SAT schedule that reroutes jobs the moment acoustic drift is detected.

## Architecture

```mermaid
flowchart LR
  P[📱 Phone ?mode=sensor<br/>st.audio_input 16 kHz] -->|WAV| A[audio_analyzer.py<br/>RMS dB · FFT · HF ratio]
  A -->|update_telemetry| S[(SharedFactoryState<br/>@st.cache_resource + Lock)]
  S -->|fragment every 2 s| D[🖥️ Laptop ?mode=dashboard]
  D --> O[scheduler_engine.py<br/>OR-Tools CP-SAT]
  O --> G[Plotly Gantt + KPIs]
```

| File | Purpose |
|---|---|
| `app.py` | UI, routing (`st.query_params`), QR code, live fragment |
| `state_manager.py` | Thread-safe singleton shared across sessions |
| `audio_analyzer.py` | WAV decoding, dB mapping, Hann FFT, health scoring, synthetic audio |
| `scheduler_engine.py` | 3 CNC machines, 8 jobs, NORMAL / WARNING / CRITICAL scheduling |

## Local setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501` on the laptop. Use the sidebar QR code on the phone.

> **Testing without a deployment:** the phone must reach your laptop (same Wi-Fi, `streamlit run app.py --server.address 0.0.0.0`), but browsers only allow microphone access on **HTTPS** (or `localhost`). Use the demo buttons on the phone page, or deploy as below.

## Why HTTPS is required
Mobile browsers block `getUserMedia` (microphone) on insecure origins. `http://192.168.x.x` will not work for recording; Streamlit Community Cloud serves HTTPS automatically.

## Deploy on Streamlit Community Cloud
1. Push this folder to a GitHub repository (include `requirements.txt` and `.streamlit/config.toml`).
2. On [share.streamlit.io](https://share.streamlit.io) choose **New app**, select the repo and set the main file to `app.py`.
3. Deploy, paste the HTTPS URL into the sidebar "Base URL" box, and scan the QR code with your phone.

## How it behaves
- **NORMAL:** all machines available; priority jobs packed on Alpha/Beta.
- **WARNING:** Alpha carries a risk penalty, so the solver shifts priority work away.
- **CRITICAL:** Alpha is locked offline (120 min preventive-maintenance block); all jobs go to Beta/Gamma.

Note: the shared state lives in one server process, so it resets on app restart. Avoided-cost figures are illustrative estimates.
