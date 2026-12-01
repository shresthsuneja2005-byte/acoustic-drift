"""Thread-safe state shared by the phone session and the laptop session."""
import copy
import threading
from datetime import datetime

import streamlit as st

DEFAULT_THRESHOLDS = {"db_threshold": 75.0, "hf_ratio_threshold": 30.0, "peak_freq_threshold": 1500.0}
MAX_HISTORY = 50
MAX_LOG = 300


def _now() -> str:
    return datetime.now().strftime("%H:%M:%S")


class SharedFactoryState:
    def __init__(self):
        self.lock = threading.Lock()
        self.thresholds = dict(DEFAULT_THRESHOLDS)
        self._reset_locked()

    # ---- internal (call with lock held) ----
    def _log(self, kind: str, message: str):
        self.audit_log.append({"time": _now(), "type": kind, "message": message})
        del self.audit_log[:-MAX_LOG]

    def _reset_locked(self):
        self.metrics = {"machine_id": "CNC-Alpha", "health_score": 100.0, "rms_db": 0.0,
                        "peak_freq_hz": 0.0, "hf_energy_ratio": 0.0,
                        "anomaly_detected": False, "drift_severity": "NORMAL"}
        self.history = []
        self.audit_log = []
        self.waveform = None
        self.fft_freqs = None
        self.fft_mags = None
        self.last_update = None
        self.last_source = None
        self.last_scheduled_severity = None
        self._log("SYSTEM", "Factory state reset. CNC-Alpha healthy.")

    # ---- public API ----
    def update_telemetry(self, analysis: dict, machine_id: str = "CNC-Alpha", source: str = "microphone"):
        with self.lock:
            prev = self.metrics["drift_severity"]
            self.metrics = {
                "machine_id": machine_id,
                "health_score": float(analysis["health_score"]),
                "rms_db": float(analysis["rms_db"]),
                "peak_freq_hz": float(analysis["peak_freq_hz"]),
                "hf_energy_ratio": float(analysis["hf_energy_ratio"]),
                "anomaly_detected": bool(analysis["anomaly_detected"]),
                "drift_severity": analysis["drift_severity"],
            }
            self.history.append({"time": _now(), "rms_db": self.metrics["rms_db"],
                                 "hf_energy_ratio": self.metrics["hf_energy_ratio"],
                                 "health_score": self.metrics["health_score"],
                                 "peak_freq_hz": self.metrics["peak_freq_hz"]})
            del self.history[:-MAX_HISTORY]
            self.waveform = analysis.get("waveform")
            self.fft_freqs = analysis.get("fft_freqs")
            self.fft_mags = analysis.get("fft_mags")
            self.last_update = datetime.now()
            self.last_source = source
            m = self.metrics
            self._log("SENSOR", f"[{source}] {machine_id}: {m['rms_db']:.1f} dB, peak {m['peak_freq_hz']:.0f} Hz, "
                                f"HF {m['hf_energy_ratio']:.1f}%, health {m['health_score']:.0f} -> {m['drift_severity']}")
            if m["drift_severity"] != prev:
                kind = "ANOMALY" if m["drift_severity"] != "NORMAL" else "RECOVERY"
                self._log(kind, f"{machine_id} status changed {prev} -> {m['drift_severity']}")

    def trigger_simulated_anomaly(self, analysis: dict, machine_id: str = "CNC-Alpha"):
        with self.lock:
            self._log("ANOMALY", f"Simulated acoustic drift fault injected on {machine_id}")
        self.update_telemetry(analysis, machine_id=machine_id, source="simulated")

    def set_thresholds(self, **kwargs):
        with self.lock:
            for k, v in kwargs.items():
                if k in self.thresholds and self.thresholds[k] != float(v):
                    self.thresholds[k] = float(v)
                    self._log("CONFIG", f"Threshold {k} set to {float(v):g}")

    def get_thresholds(self) -> dict:
        with self.lock:
            return dict(self.thresholds)

    def note_schedule(self, severity: str, solve_ms: float, status: str, makespan: int, rerouted: int):
        """Log an OR-Tools run once per severity change."""
        with self.lock:
            if self.last_scheduled_severity != severity:
                self.last_scheduled_severity = severity
                self._log("SOLVER", f"CP-SAT [{severity}] status={status}, makespan={makespan} min, "
                                    f"rerouted={rerouted}, solve={solve_ms:.0f} ms")

    def reset_system(self):
        with self.lock:
            self._reset_locked()

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "metrics": dict(self.metrics),
                "thresholds": dict(self.thresholds),
                "history": copy.deepcopy(self.history),
                "audit_log": copy.deepcopy(self.audit_log),
                "waveform": None if self.waveform is None else self.waveform.copy(),
                "fft_freqs": None if self.fft_freqs is None else self.fft_freqs.copy(),
                "fft_mags": None if self.fft_mags is None else self.fft_mags.copy(),
                "last_update": self.last_update,
                "last_source": self.last_source,
            }


@st.cache_resource
def get_shared_state() -> SharedFactoryState:
    return SharedFactoryState()
