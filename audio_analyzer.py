"""Real DSP for machine audio: RMS/dB, Hann-windowed FFT, high-frequency wear ratio."""
import io
import wave

import numpy as np
from scipy.io import wavfile

HF_CUTOFF_HZ = 1500.0
EPS = 1e-12
MIN_SAMPLES = 256


def _to_float(data: np.ndarray) -> np.ndarray:
    if data.dtype == np.uint8:
        x = (data.astype(np.float64) - 128.0) / 128.0
    elif data.dtype == np.int16:
        x = data / 32768.0
    elif data.dtype == np.int32:
        x = data / 2147483648.0
    else:
        x = data.astype(np.float64)
    return np.clip(x, -1.0, 1.0)


def load_wav(wav_file):
    """Return (mono float signal in [-1, 1], sample_rate) from a WAV file-like object."""
    wav_file.seek(0)
    rate, data = wavfile.read(io.BytesIO(wav_file.read()))
    x = _to_float(np.asarray(data))
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, int(rate)


def analyze_audio(wav_file, thresholds: dict) -> dict:
    x, rate = load_wav(wav_file)
    if len(x) < MIN_SAMPLES:
        raise ValueError("Recording too short - please record at least 1 second.")
    x = x - np.mean(x)

    rms = float(np.sqrt(np.mean(x ** 2)))
    dbfs = 20.0 * np.log10(rms + EPS)
    # Map dBFS to an intuitive industrial scale: -50 dBFS ~ 55 dB (room), -15 dBFS ~ 90 dB (clap/grinding)
    rms_db = float(np.clip(dbfs + 105.0, 30.0, 110.0))

    spectrum = np.fft.rfft(x * np.hanning(len(x)))
    freqs = np.fft.rfftfreq(len(x), d=1.0 / rate)
    mags = np.abs(spectrum) / len(x)

    band = freqs >= 20.0
    peak_freq = float(freqs[band][np.argmax(mags[band])]) if band.any() else 0.0
    power = mags ** 2
    total = float(np.sum(power[band])) + EPS
    hf_ratio = float(np.clip(np.sum(power[freqs >= HF_CUTOFF_HZ]) / total * 100.0, 0.0, 100.0))

    health, severity = score_health(rms_db, hf_ratio, peak_freq, thresholds)

    wave_idx = np.linspace(0, len(x) - 1, min(800, len(x))).astype(int)
    keep = freqs <= 8000.0
    f_d, m_d = freqs[keep], mags[keep]
    step = max(1, len(f_d) // 500)
    return {
        "rms_db": rms_db, "peak_freq_hz": peak_freq, "hf_energy_ratio": hf_ratio,
        "health_score": health, "anomaly_detected": severity != "NORMAL", "drift_severity": severity,
        "sample_rate": rate, "duration_s": len(x) / rate,
        "waveform": np.column_stack([wave_idx / rate, x[wave_idx]]),
        "fft_freqs": f_d[::step], "fft_mags": m_d[::step],
    }


def score_health(rms_db, hf_ratio, peak_freq, t):
    penalty, breaches = 0.0, 0
    if rms_db > t["db_threshold"]:
        penalty += min(40.0, (rms_db - t["db_threshold"]) * 2.0); breaches += 1
    if hf_ratio > t["hf_ratio_threshold"]:
        penalty += min(40.0, (hf_ratio - t["hf_ratio_threshold"]) * 1.5); breaches += 1
    if peak_freq > t["peak_freq_threshold"]:
        penalty += 20.0; breaches += 1
    health = float(np.clip(100.0 - penalty, 0.0, 100.0))
    severity = "CRITICAL" if (breaches >= 2 or health < 40) else "WARNING" if breaches == 1 else "NORMAL"
    return health, severity


def generate_synthetic_audio(mode: str = "normal", duration: float = 3.0, rate: int = 16000) -> np.ndarray:
    """Float waveform in [-1, 1]. normal = 60 Hz hum; drift = hum + 2800 Hz screech + impulses."""
    rng = np.random.default_rng()
    t = np.arange(int(duration * rate)) / rate
    if mode == "drift":
        x = (0.05 * np.sin(2 * np.pi * 60 * t) + 0.14 * np.sin(2 * np.pi * 2800 * t)
             + 0.04 * np.sin(2 * np.pi * 4100 * t) + 0.01 * rng.standard_normal(len(t)))
        impulses = rng.random(len(t)) < 0.002
        x = x + impulses * rng.uniform(-0.5, 0.5, len(t))
    else:
        x = 0.004 * np.sin(2 * np.pi * 60 * t) + 0.001 * rng.standard_normal(len(t))
    return np.clip(x, -1.0, 1.0)


def synthetic_wav(mode: str = "normal", duration: float = 3.0, rate: int = 16000) -> io.BytesIO:
    pcm = (generate_synthetic_audio(mode, duration, rate) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(pcm.tobytes())
    buf.seek(0)
    return buf
