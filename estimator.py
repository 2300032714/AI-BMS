# estimator.py

# Nominal capacity in Ah (typical 18650 cell = 3.0 Ah)
NOMINAL_CAPACITY_AH = 3.0


def estimate_remaining_time(soc_percent: float, current_a: float,
                             capacity_ah: float = NOMINAL_CAPACITY_AH) -> dict:
    """
    Estimate remaining battery time based on SoC and current draw.

    Returns a dict with:
      - remaining_ah      : charge left in Amp-hours
      - hours / minutes   : time remaining (None if charging or idle)
      - time_str          : human-readable string
      - status            : 'discharging' | 'charging' | 'idle'
      - charge_time_str   : estimated time to full if charging
      - power_w           : approximate power draw (needs voltage)
    """
    remaining_ah = (soc_percent / 100.0) * capacity_ah

    if current_a > 0.05:           # discharging
        hours_left = remaining_ah / current_a
        minutes_left = hours_left * 60
        status = "discharging"

        if hours_left >= 1:
            h = int(hours_left)
            m = int((hours_left - h) * 60)
            time_str = f"{h}h {m:02d}m remaining"
        else:
            m = int(minutes_left)
            time_str = f"{m} min remaining"

        if soc_percent < 15:
            time_str += " ⚠️ CRITICAL"
        elif soc_percent < 25:
            time_str += " — charge soon"

        charge_time_str = "—"

    elif current_a < -0.05:        # charging
        empty_ah = capacity_ah - remaining_ah
        charge_rate = abs(current_a)
        hours_to_full = empty_ah / charge_rate
        status = "charging"

        if hours_to_full >= 1:
            h = int(hours_to_full)
            m = int((hours_to_full - h) * 60)
            charge_time_str = f"{h}h {m:02d}m to full"
        else:
            m = int(hours_to_full * 60)
            charge_time_str = f"{m} min to full"

        time_str = "Charging..."
        hours_left = None
        minutes_left = None

    else:                           # idle / standby
        status = "idle"
        time_str = "Standby — no significant load"
        charge_time_str = "—"
        hours_left = None
        minutes_left = None

    return {
        "remaining_ah":    round(remaining_ah, 3),
        "capacity_ah":     capacity_ah,
        "hours_left":      round(hours_left, 2) if hours_left else None,
        "minutes_left":    round(minutes_left, 1) if hours_left else None,
        "time_str":        time_str,
        "charge_time_str": charge_time_str,
        "status":          status,
        "soc_percent":     soc_percent,
    }


def estimate_power(voltage: float, current: float) -> float:
    """Return power in Watts (positive = discharging, negative = charging)."""
    return round(voltage * current, 3)


def energy_remaining_wh(soc_percent: float, voltage: float,
                        capacity_ah: float = NOMINAL_CAPACITY_AH) -> float:
    """Remaining energy in Watt-hours."""
    return round((soc_percent / 100.0) * capacity_ah * voltage, 3)