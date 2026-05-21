# thermal.py
"""
AI Thermal Management System (TMS)
────────────────────────────────────
Monitors battery temperature in real time and:
1. Predicts thermal runaway risk
2. Recommends cooling actions
3. Estimates time to critical temperature
4. Classifies thermal zones
5. Tracks heat generation vs dissipation

Real EV thermal management context:
- Normal operation: 15°C – 45°C
- Warning zone:     45°C – 55°C
- Critical zone:    55°C – 70°C
- Thermal runaway:  > 70°C (uncontrollable)
"""

import numpy as np
from datetime import datetime


# ── Thermal zones ──────────────────────────────────────────────────────────────
THERMAL_ZONES = {
    "OPTIMAL":          (15, 35,  "#16a34a", "Optimal operating temperature"),
    "WARM":             (35, 45,  "#65a30d", "Slightly warm — monitor closely"),
    "WARNING":          (45, 55,  "#d97706", "Warning — reduce load or charge rate"),
    "CRITICAL":         (55, 70,  "#dc2626", "Critical — initiate cooling immediately"),
    "THERMAL_RUNAWAY":  (70, 200, "#7f1d1d", "THERMAL RUNAWAY RISK — Emergency stop!"),
    "COLD":             (-20, 0,  "#0284c7", "Too cold — preheat before use"),
    "COOL":             (0, 15,   "#0ea5e9", "Cool — warm up before high load"),
}


def classify_thermal_zone(temperature_c: float) -> dict:
    """Return thermal zone info for given temperature."""
    for zone, (tmin, tmax, color, desc) in THERMAL_ZONES.items():
        if tmin <= temperature_c < tmax:
            return {"zone": zone, "color": color, "description": desc,
                    "tmin": tmin, "tmax": tmax}
    return {"zone": "UNKNOWN", "color": "#64748b",
            "description": "Out of range", "tmin": 0, "tmax": 200}


# ── Heat generation model ──────────────────────────────────────────────────────
def heat_generation_watts(current_a: float, internal_resistance_ohm: float = 0.05,
                           soh: float = 1.0) -> float:
    """
    Joule heating: P = I² × R
    Internal resistance increases with degradation.
    """
    r_effective = internal_resistance_ohm * (1 + (1 - soh) * 0.5)
    return float(current_a ** 2 * r_effective)


# ── Thermal runaway risk scoring ───────────────────────────────────────────────
def thermal_runaway_risk(
    temperature_c: float,
    temp_rate_c_per_min: float = 0.0,
    current_a: float = 0.0,
    soc_percent: float = 80.0,
    soh_percent: float = 100.0,
    gas_ppm: int = 0,
) -> dict:
    """
    Calculate thermal runaway risk score (0–100).

    Factors:
    - Current temperature level
    - Rate of temperature rise (dT/dt)
    - Current load
    - SoC (high SoC = more energy = higher risk)
    - Gas detection (early runaway indicator)
    - Battery degradation
    """
    score = 0.0

    # 1. Temperature score (0–40 points)
    if temperature_c < 35:    t_score = 0
    elif temperature_c < 45:  t_score = 10
    elif temperature_c < 55:  t_score = 25
    elif temperature_c < 65:  t_score = 35
    else:                     t_score = 40
    score += t_score

    # 2. Rate of rise score (0–30 points) — most important indicator!
    # > 1°C/min is concerning, > 5°C/min is dangerous
    if temp_rate_c_per_min < 0.5:    r_score = 0
    elif temp_rate_c_per_min < 1.0:  r_score = 8
    elif temp_rate_c_per_min < 2.0:  r_score = 15
    elif temp_rate_c_per_min < 5.0:  r_score = 25
    else:                             r_score = 30
    score += r_score

    # 3. Current load score (0–10 points)
    c_rate = abs(current_a) / 3.0
    score += min(10, c_rate * 4)

    # 4. SoC risk (0–10 points) — higher SoC = more stored energy = higher risk
    score += (soc_percent / 100) * 10

    # 5. Gas detection (0–10 points) — gas = early runaway chemical reaction
    if gas_ppm > 600:   score += 10
    elif gas_ppm > 300: score += 5
    elif gas_ppm > 100: score += 2

    # 6. Degradation bonus risk
    if soh_percent < 80: score += 5

    score = min(100, score)

    # Risk level classification
    if score < 15:    level, color = "SAFE",     "#16a34a"
    elif score < 35:  level, color = "LOW",      "#65a30d"
    elif score < 55:  level, color = "MODERATE", "#d97706"
    elif score < 75:  level, color = "HIGH",     "#dc2626"
    else:             level, color = "CRITICAL", "#7f1d1d"

    return {
        "score":       round(score, 1),
        "level":       level,
        "color":       color,
        "t_score":     round(t_score, 1),
        "r_score":     round(r_score, 1),
        "contributing_factors": _get_factors(temperature_c, temp_rate_c_per_min,
                                              current_a, gas_ppm, soh_percent),
    }


def _get_factors(t, rate, current, gas, soh):
    factors = []
    if t > 45:        factors.append(f"High temperature ({t:.1f}°C)")
    if rate > 1.0:    factors.append(f"Rapid temp rise ({rate:.1f}°C/min)")
    if current > 5:   factors.append(f"High current ({current:.1f}A)")
    if gas > 300:     factors.append(f"Gas detected ({gas} ppm)")
    if soh < 85:      factors.append(f"Degraded battery (SoH {soh:.0f}%)")
    return factors if factors else ["No significant risk factors"]


# ── Time to critical temperature ───────────────────────────────────────────────
def time_to_critical(temperature_c: float, temp_rate_c_per_min: float,
                     critical_temp: float = 60.0) -> dict:
    """
    Estimate how many minutes until battery reaches critical temperature.
    """
    if temp_rate_c_per_min <= 0:
        return {"minutes": None, "label": "Stable / Cooling", "urgent": False}

    delta = critical_temp - temperature_c
    if delta <= 0:
        return {"minutes": 0, "label": "ALREADY CRITICAL!", "urgent": True}

    minutes = delta / temp_rate_c_per_min

    if minutes < 2:    label = f"⚠️ {minutes:.1f} min — EVACUATE!"
    elif minutes < 5:  label = f"🔴 {minutes:.1f} min — Emergency cooling!"
    elif minutes < 15: label = f"🟠 {minutes:.0f} min — Reduce load now"
    elif minutes < 30: label = f"🟡 {minutes:.0f} min — Monitor closely"
    else:              label = f"🟢 {minutes:.0f} min — Safe margin"

    return {
        "minutes": round(minutes, 1),
        "label":   label,
        "urgent":  minutes < 5,
    }


# ── Cooling recommendations ────────────────────────────────────────────────────
def cooling_recommendation(temperature_c: float, temp_rate_c_per_min: float,
                            risk_score: float, vehicle_type: str = "EV") -> list:
    """Return list of recommended cooling actions."""
    actions = []

    if temperature_c > 70:
        actions.append("🚨 STOP VEHICLE IMMEDIATELY — thermal runaway risk")
        actions.append("🚒 Call emergency services if smoke/fire detected")
        actions.append("⚡ Disconnect high voltage battery if safe to do so")
        return actions

    if temperature_c > 55:
        actions.append("🛑 Pull over safely and stop driving")
        actions.append("❄️ Activate maximum cooling / HVAC")
        actions.append("⚡ Reduce charge/discharge current to minimum")

    elif temperature_c > 45:
        actions.append("⚠️ Reduce driving speed to lower load")
        actions.append("❄️ Activate battery cooling system")
        actions.append("🔋 Avoid fast charging until cooled")
        if vehicle_type == "EV":
            actions.append("🏁 Enable regenerative braking reduction mode")

    elif temperature_c > 35:
        actions.append("🌡️ Monitor temperature — slightly elevated")
        actions.append("💨 Ensure battery ventilation is unobstructed")

    if temp_rate_c_per_min > 2:
        actions.append(f"📈 Temperature rising fast ({temp_rate_c_per_min:.1f}°C/min) — act now")

    if temperature_c < 0:
        actions.append("🔥 Battery too cold — preheat before driving")
        actions.append("⚡ Avoid fast charging below 0°C — risk of lithium plating")

    if not actions:
        actions.append("✅ Temperature normal — no action required")

    return actions


# ── Thermal history tracker ────────────────────────────────────────────────────
class ThermalTracker:
    """Tracks temperature over time and calculates rate of change."""

    def __init__(self, window: int = 10):
        self.window = window
        self.readings = []   # list of (timestamp, temp)

    def add(self, temperature_c: float):
        self.readings.append((datetime.now().timestamp(), temperature_c))
        if len(self.readings) > self.window * 2:
            self.readings = self.readings[-self.window:]

    def rate_per_minute(self) -> float:
        """Calculate dT/dt in °C per minute."""
        if len(self.readings) < 2:
            return 0.0
        t0, temp0 = self.readings[0]
        t1, temp1 = self.readings[-1]
        dt_min = (t1 - t0) / 60.0
        if dt_min < 0.001:
            return 0.0
        return round((temp1 - temp0) / dt_min, 2)

    def get_history(self) -> list:
        return [(r[1]) for r in self.readings]

    def peak_temp(self) -> float:
        if not self.readings:
            return 0.0
        return max(r[1] for r in self.readings)

    def min_temp(self) -> float:
        if not self.readings:
            return 0.0
        return min(r[1] for r in self.readings)