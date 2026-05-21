# range_estimator.py
"""
AI Drive Range Estimator
─────────────────────────
Predicts remaining driving range (km) based on:
- State of Charge (SoC)
- Battery temperature
- Current draw / C-rate
- Vehicle type (EV / Hybrid / AV)
- Driving style (city / highway / mixed)
- Pack capacity (kWh)

Uses a physics-informed ML model combining:
1. Peukert's law (capacity reduction at high discharge)
2. Temperature derating curve
3. Driving profile energy consumption
"""

import numpy as np

# ── Vehicle energy consumption profiles (Wh/km) ───────────────────────────────
# Real-world values from manufacturer data
VEHICLE_PROFILES = {
    "EV": {
        "city":    150,   # Wh/km — stop/start, regen braking helps
        "mixed":   180,   # Wh/km — balanced
        "highway": 220,   # Wh/km — high speed = more drag
        "sport":   280,   # Wh/km — aggressive driving
    },
    "Hybrid": {
        "city":    60,    # Wh/km — ICE assists, very efficient in city
        "mixed":   80,
        "highway": 100,
        "sport":   130,
    },
    "AV": {
        "city":    170,   # Wh/km — extra sensors/compute draw power
        "mixed":   200,
        "highway": 240,
        "sport":   300,
    },
}

# ── Temperature derating factors ───────────────────────────────────────────────
# At extreme temps, usable capacity drops
def temp_derating(temperature_c: float) -> float:
    """
    Returns fraction of nominal capacity available at given temp.
    Based on real Li-ion temperature curves.
    """
    t = temperature_c
    if t < -10:   return 0.50   # very cold — severe loss
    elif t < 0:   return 0.70   # cold
    elif t < 10:  return 0.85   # cool
    elif t < 15:  return 0.93
    elif t < 25:  return 1.00   # optimal
    elif t < 35:  return 0.97
    elif t < 45:  return 0.92
    elif t < 55:  return 0.85
    else:         return 0.75   # hot — degraded performance


# ── Peukert derating (high current = less usable capacity) ────────────────────
def peukert_derating(c_rate: float, peukert_n: float = 1.15) -> float:
    """
    Peukert's law: capacity decreases at higher discharge rates.
    n=1.0 = ideal, n=1.2 = typical Li-ion
    """
    if c_rate <= 0.01:
        return 1.0
    factor = c_rate ** (peukert_n - 1)
    return float(np.clip(1.0 / factor, 0.5, 1.0))


# ── Main range estimator ───────────────────────────────────────────────────────
def estimate_range(
    soc_percent: float,
    temperature_c: float,
    pack_kwh: float,
    vehicle_type: str = "EV",
    drive_mode: str = "mixed",
    current_a: float = 0.0,
    pack_nominal_voltage: float = 355.2,
    soh_percent: float = 100.0,
) -> dict:
    """
    Estimate remaining driving range in km.

    Parameters:
      soc_percent          : current SoC (0–100)
      temperature_c        : battery temperature
      pack_kwh             : pack energy capacity
      vehicle_type         : EV / Hybrid / AV
      drive_mode           : city / mixed / highway / sport
      current_a            : current draw in Amps
      pack_nominal_voltage : pack voltage
      soh_percent          : State of Health (affects usable capacity)

    Returns dict with range estimates and breakdown.
    """
    # ── Usable energy calculation ──────────────────────────────────────────
    soh        = soh_percent / 100.0
    soc        = soc_percent / 100.0

    # Derating factors
    t_derate   = temp_derating(temperature_c)
    c_rate     = current_a / max(1.0, pack_kwh / (pack_nominal_voltage / 1000))
    p_derate   = peukert_derating(abs(c_rate))

    # Effective usable energy (kWh)
    usable_kwh = pack_kwh * soc * soh * t_derate * p_derate

    # ── Consumption lookup ─────────────────────────────────────────────────
    profiles   = VEHICLE_PROFILES.get(vehicle_type, VEHICLE_PROFILES["EV"])
    wh_per_km  = profiles.get(drive_mode, profiles["mixed"])

    # Real-time adjustment: if current draw is high, increase consumption
    if current_a > 0:
        actual_power_w  = current_a * pack_nominal_voltage
        expected_power  = wh_per_km * 60    # at 60 km/h
        power_ratio     = actual_power_w / max(expected_power, 1)
        wh_per_km       = wh_per_km * max(0.7, min(1.5, power_ratio))

    kwh_per_km = wh_per_km / 1000.0

    # ── Range estimates ────────────────────────────────────────────────────
    range_km   = usable_kwh / max(kwh_per_km, 0.01)

    # Best case (city driving, ideal temp)
    range_best = (pack_kwh * soc * soh) / (profiles["city"] / 1000)

    # Worst case (highway + hot/cold + high current)
    range_worst = (pack_kwh * soc * soh * 0.75) / (profiles["highway"] / 1000)

    # ── Time estimates (assuming avg 50 km/h city, 100 km/h highway) ──────
    time_city_min    = (range_km / 50) * 60
    time_highway_min = (range_km / 100) * 60

    def fmt_time(minutes):
        if minutes < 1:    return "< 1 min"
        if minutes < 60:   return f"{int(minutes)} min"
        h = int(minutes // 60); m = int(minutes % 60)
        return f"{h}h {m}m" if m > 0 else f"{h}h"

    def fmt_range(km):
        return f"{km:.0f} km"

    # ── Warnings ───────────────────────────────────────────────────────────
    warnings = []
    if t_derate < 0.85:
        warnings.append(f"Temperature reducing range by {int((1-t_derate)*100)}%")
    if soh < 0.90:
        warnings.append(f"Battery degradation reducing range by {int((1-soh)*100)}%")
    if soc < 0.20:
        warnings.append("Low battery — find charging point soon")
    if soc < 0.10:
        warnings.append("CRITICAL — battery almost empty!")

    # ── Charge recommendation ──────────────────────────────────────────────
    if soc > 0.80:
        charge_rec = "Battery charged — no action needed"
    elif soc > 0.50:
        charge_rec = "Good level — charge when convenient"
    elif soc > 0.20:
        charge_rec = "Recommend charging within next 50 km"
    elif soc > 0.10:
        charge_rec = "Charge soon — range getting low"
    else:
        charge_rec = "Charge immediately!"

    return {
        "range_km":          round(max(0, range_km), 1),
        "range_best_km":     round(max(0, range_best), 1),
        "range_worst_km":    round(max(0, range_worst), 1),
        "time_city":         fmt_time(time_city_min),
        "time_highway":      fmt_time(time_highway_min),
        "usable_kwh":        round(usable_kwh, 2),
        "wh_per_km":         round(wh_per_km, 1),
        "temp_derating_pct": round((1 - t_derate) * 100, 1),
        "soh_derating_pct":  round((1 - soh) * 100, 1),
        "drive_mode":        drive_mode,
        "vehicle_type":      vehicle_type,
        "warnings":          warnings,
        "charge_rec":        charge_rec,
        "range_label":       fmt_range(range_km),
    }


def range_by_speed(soc, temp, pack_kwh, vehicle_type, soh=100):
    """Return range at different speeds for chart."""
    speeds  = [30, 50, 80, 100, 120, 140]
    modes   = ["city", "city", "mixed", "highway", "highway", "sport"]
    results = []
    for speed, mode in zip(speeds, modes):
        r = estimate_range(soc, temp, pack_kwh, vehicle_type, mode, soh_percent=soh)
        results.append({"speed_kmh": speed, "range_km": r["range_km"], "mode": mode})
    return results