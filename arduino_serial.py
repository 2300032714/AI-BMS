# arduino_serial.py
"""
Reads live data from ESP32 over USB Serial.

Expected CSV format from ESP32 (every 1 second):
"voltage,gas_ppm,pir,relay1,relay2"
Example: "3.780,120,0,0,0"
"""

import time
import threading
from datetime import datetime

try:
    import serial
    import serial.tools.list_ports
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False

# ── Shared state ──────────────────────────────────────────────────────────────
_latest = {
    "voltage": None, "current": 0.68, "temperature": None,
    "gas_ppm": 0, "pir": False, "relay1": False, "relay2": False,
    "timestamp": None, "connected": False, "error": None,
    "raw_line": ""
}
_lock       = threading.Lock()
_thread     = None
_stop_event = threading.Event()


def list_ports():
    if not SERIAL_AVAILABLE:
        return []
    return [p.device for p in serial.tools.list_ports.comports()]


def get_latest():
    with _lock:
        return dict(_latest)


def is_connected():
    return _latest.get("connected", False)


def _read_loop(port, baud):
    global _latest
    try:
        ser = serial.Serial(port, baud, timeout=2)
        time.sleep(2)   # wait for ESP32 reset
        with _lock:
            _latest["connected"] = True
            _latest["error"]     = None

        # Buffer to collect labeled lines between --- separators
        reading_buf = {}

        while not _stop_event.is_set():
            try:
                raw = ser.readline().decode("utf-8", errors="ignore").strip()
                if not raw:
                    continue

                # Skip comment/status lines from ESP32
                if raw.startswith("#"):
                    continue

                # --- separator means one full reading is complete
                if raw == "---":
                    # Only update if we have at least voltage and gas
                    if "voltage" in reading_buf and "gas" in reading_buf:
                        v   = reading_buf.get("voltage", 3.78)
                        t   = reading_buf.get("temperature", 25.0)
                        gas = reading_buf.get("gas", 0)
                        pir = reading_buf.get("pir", False)
                        r1  = reading_buf.get("relay1", False)
                        r2  = reading_buf.get("relay2", False)

                        if 1.0 <= v <= 6.0 and 0 <= gas <= 1000:
                            with _lock:
                                _latest.update({
                                    "voltage":     round(v, 3),
                                    "current":     0.68,
                                    "temperature": round(t, 1),
                                    "gas_ppm":     gas,
                                    "pir":         pir,
                                    "relay1":      r1,
                                    "relay2":      r2,
                                    "timestamp":   datetime.now().isoformat(timespec="seconds"),
                                    "connected":   True,
                                    "error":       None,
                                    "raw_line":    str(reading_buf),
                                })
                    reading_buf = {}
                    continue

                # Parse labeled lines like "Voltage: 3.780"
                if ":" in raw:
                    label, _, value = raw.partition(":")
                    label = label.strip().lower()
                    value = value.strip()

                    if label == "voltage":
                        reading_buf["voltage"] = float(value)
                    elif label == "temperature":
                        reading_buf["temperature"] = float(value)
                    elif label == "gas ppm":
                        reading_buf["gas"] = int(value)
                    elif label == "pir":
                        reading_buf["pir"] = value.upper() == "DETECTED"
                    elif label == "relay1":
                        reading_buf["relay1"] = value.upper() == "ON"
                    elif label == "relay2":
                        reading_buf["relay2"] = value.upper() == "ON"

            except ValueError:
                pass
            except Exception as e:
                with _lock:
                    _latest["error"] = str(e)

        ser.close()

    except Exception as e:
        with _lock:
            _latest["connected"] = False
            _latest["error"]     = f"Cannot open {port}: {e}"


def start_serial(port, baud=9600):
    global _thread
    _stop_event.clear()
    _thread = threading.Thread(target=_read_loop, args=(port, baud), daemon=True)
    _thread.start()


def stop_serial():
    _stop_event.set()
    with _lock:
        _latest["connected"] = False


# ── Synthetic stream (demo without hardware) ──────────────────────────────────
import numpy as np

class SyntheticStream:
    """Simulates all 5 sensors for demo mode."""
    def __init__(self):
        self.soc   = 100.0
        self._tick = 0

    def next_reading(self):
        self.soc   = max(2.0, self.soc - np.random.uniform(0.2, 0.8))
        self._tick += 1

        v   = 2.8 + (self.soc / 100) * 1.4 + np.random.normal(0, 0.015)
        i   = max(0.1, np.random.normal(1.2, 0.3))
        t   = 25 + i * 2.5 + np.random.normal(0, 0.8)
        gas = int(np.random.normal(80, 20))
        pir = np.random.random() < 0.1     # 10% chance human nearby
        r1  = False
        r2  = gas > 300 and pir

        return {
            "voltage":     round(float(np.clip(v, 2.5, 4.3)), 3),
            "current":     round(float(i), 3),
            "temperature": round(float(np.clip(t, 15, 55)), 1),
            "gas_ppm":     max(0, min(1000, gas)),
            "pir":         pir,
            "relay1":      r1,
            "relay2":      r2,
            "timestamp":   datetime.now().isoformat(timespec="seconds"),
            "connected":   True,
            "error":       None,
        }