# rul.py
"""
Remaining Useful Life (RUL) Estimator for Li-ion batteries.

RUL = estimated number of full charge/discharge cycles remaining
      before the battery's capacity drops below 80% of nominal
      (industry-standard End-of-Life threshold).

Without multi-cycle measured data, we use a physics-informed
degradation model based on known Li-ion stress factors.
"""

import numpy as np


# ── Battery life parameters ───────────────────────────────────────────────────
NOMINAL_CYCLE_LIFE   = 500     # typical 18650 rated cycle life at 25°C, 1C
EOL_SOH_THRESHOLD    = 0.80    # 80% capacity = End of Life
CALENDAR_LIFE_YEARS  = 5       # typical calendar life


def estimate_rul(soh_percent: float,
                 avg_temperature: float  = 25.0,
                 avg_current_rate: float = 1.0,
                 depth_of_discharge: float = 0.8,
                 cycles_done: int = 0) -> dict:
    """
    Estimate Remaining Useful Life in cycles and approximate time.

    Parameters:
      soh_percent       : current SoH (0–100)
      avg_temperature   : average operating temperature (°C)
      avg_current_rate  : average C-rate (1.0 = 1C)
      depth_of_discharge: fraction of capacity used per cycle (0–1)
      cycles_done       : number of cycles already completed

    Returns dict with RUL estimate and contributing factors.
    """
    soh = soh_percent / 100.0

    # ── Stress factors (each degrades cycle life) ─────────────────────────
    # 1. Temperature stress (Arrhenius): doubles degradation every ~10°C above 25°C
    temp_factor = 2.0 ** ((avg_temperature - 25.0) / 10.0)
    temp_factor = max(0.5, temp_factor)   # cold also hurts, floor at 0.5

    # 2. C-rate stress: high current degrades faster
    crate_factor = 1.0 + 0.3 * max(0, avg_current_rate - 1.0)

    # 3. DoD stress: deeper discharge = fewer cycles (Wöhler curve)
    dod_factor = 1.0 + 1.5 * max(0, depth_of_discharge - 0.5)

    # Combined stress multiplier
    stress = temp_factor * crate_factor * dod_factor

    # Effective total cycle life under current conditions
    effective_life = NOMINAL_CYCLE_LIFE / stress

    # Capacity fade per cycle (linear approximation)
    fade_per_cycle = (1.0 - EOL_SOH_THRESHOLD) / effective_life

    # Remaining capacity to lose before EOL
    remaining_capacity = soh - EOL_SOH_THRESHOLD

    if remaining_capacity <= 0:
        rul_cycles = 0
        health_stage = "END OF LIFE"
        health_color = "#dc2626"
    else:
        rul_cycles = max(0, int(remaining_capacity / fade_per_cycle))

        if soh > 0.95:
            health_stage = "New / Excellent"
            health_color = "#16a34a"
        elif soh > 0.90:
            health_stage = "Good"
            health_color = "#65a30d"
        elif soh > 0.85:
            health_stage = "Normal Aging"
            health_color = "#d97706"
        elif soh > 0.80:
            health_stage = "Approaching EOL"
            health_color = "#ea580c"
        else:
            health_stage = "END OF LIFE"
            health_color = "#dc2626"

    # Time estimate (assuming 1 cycle/day average usage)
    rul_days   = max(0, rul_cycles)
    rul_months = rul_days / 30.0
    rul_years  = rul_days / 365.0

    if rul_cycles <= 0:
        time_str = "End of Life reached"
    elif rul_years >= 1:
        time_str = f"~{rul_years:.1f} years"
    elif rul_months >= 1:
        time_str = f"~{rul_months:.0f} months"
    else:
        time_str = f"~{rul_days} days"

    # Percentage of life consumed
    if cycles_done > 0:
        pct_used = min(100, round(cycles_done / effective_life * 100, 1))
    else:
        pct_used = round((1.0 - soh) / (1.0 - EOL_SOH_THRESHOLD) * 100, 1)

    return {
        "rul_cycles":       rul_cycles,
        "rul_time_str":     time_str,
        "health_stage":     health_stage,
        "health_color":     health_color,
        "pct_life_used":    pct_used,
        "pct_life_left":    round(100 - pct_used, 1),
        "effective_life":   int(effective_life),
        "stress_multiplier":round(stress, 2),
        "temp_factor":      round(temp_factor, 2),
        "crate_factor":     round(crate_factor, 2),
        "dod_factor":       round(dod_factor, 2),
        "eol_threshold":    EOL_SOH_THRESHOLD * 100,
        "cycles_done":      cycles_done,
    }


def rul_trend(soh_values: list, n_forecast: int = 20) -> dict:
    """
    Fit a linear degradation trend to historical SoH values
    and forecast when battery will hit 80% SOH.

    Returns forecast cycles list and projected EOL cycle.
    """
    if len(soh_values) < 3:
        return {"forecast": [], "eol_cycle": None}

    x = np.arange(len(soh_values))
    y = np.array(soh_values)

    # Linear fit
    coeffs = np.polyfit(x, y, 1)
    slope, intercept = coeffs

    if slope >= 0:
        # Not degrading — can't forecast EOL
        return {"forecast": [], "eol_cycle": None, "slope": 0}

    # Forecast next n_forecast points
    x_future  = np.arange(len(soh_values), len(soh_values) + n_forecast)
    y_forecast = np.polyval(coeffs, x_future)
    y_forecast = np.clip(y_forecast, 0, 1)

    # When does it cross 80%?
    eol_cycle = int((EOL_SOH_THRESHOLD - intercept) / slope) if slope != 0 else None

    return {
        "forecast":      y_forecast.tolist(),
        "eol_cycle":     eol_cycle,
        "slope_per_cycle": round(float(slope), 6),
        "x_future":      x_future.tolist(),
    }