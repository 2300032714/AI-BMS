# utils.py

# ── Safe (hard cutoff) limits ─────────────────────────────────────────────────
SAFE_VOLTAGE_MIN  = 2.5
SAFE_VOLTAGE_MAX  = 4.5    # expanded
SAFE_CURRENT_MAX  = 6.0    # expanded
SAFE_TEMP_MIN     = -10
SAFE_TEMP_MAX     = 65     # CRITICAL above 65°C

# ── Warning level 2 (CRITICAL WARNING — act soon) ────────────────────────────
WARN2_VOLTAGE_MIN = 2.8
WARN2_VOLTAGE_MAX = 4.25
WARN2_CURRENT_MAX = 4.5
WARN2_TEMP_MIN    = -5
WARN2_TEMP_MAX    = 60

# ── Warning level 1 (EARLY WARNING — monitor closely) ────────────────────────
WARN1_VOLTAGE_MIN = 3.0
WARN1_VOLTAGE_MAX = 4.15
WARN1_CURRENT_MAX = 3.0
WARN1_TEMP_MIN    = 0
WARN1_TEMP_MAX    = 50     # warning starts at 50°C as requested


def safety_check(voltage: float, current: float, temperature: float):
    """
    Returns (severity, message) where severity is:
      None       — all good
      'ADVISORY' — early warning, monitor
      'WARNING'  — elevated risk, act soon
      'CRITICAL' — dangerous, act immediately
    """
    alerts = []

    # ── CRITICAL checks ───────────────────────────────────────────────────────
    if voltage < SAFE_VOLTAGE_MIN:
        alerts.append(('CRITICAL', f"Voltage critically low ({voltage:.2f}V) — cell damage risk! Min: {SAFE_VOLTAGE_MIN}V"))
    elif voltage > SAFE_VOLTAGE_MAX:
        alerts.append(('CRITICAL', f"Voltage critically high ({voltage:.2f}V) — overcharge danger! Max: {SAFE_VOLTAGE_MAX}V"))

    if abs(current) > SAFE_CURRENT_MAX:
        alerts.append(('CRITICAL', f"Current critically high ({current:.2f}A) — thermal risk! Max: ±{SAFE_CURRENT_MAX}A"))

    if temperature > SAFE_TEMP_MAX:
        alerts.append(('CRITICAL', f"Temperature critically high ({temperature:.1f}°C) — thermal runaway risk! Max: {SAFE_TEMP_MAX}°C"))
    elif temperature < SAFE_TEMP_MIN:
        alerts.append(('CRITICAL', f"Temperature critically low ({temperature:.1f}°C) — cell freezing risk! Min: {SAFE_TEMP_MIN}°C"))

    if alerts:
        # Return the first critical alert
        return alerts[0]

    # ── WARNING checks ────────────────────────────────────────────────────────
    if voltage < WARN2_VOLTAGE_MIN:
        alerts.append(('WARNING', f"Voltage low ({voltage:.2f}V) — approaching cutoff threshold"))
    elif voltage > WARN2_VOLTAGE_MAX:
        alerts.append(('WARNING', f"Voltage high ({voltage:.2f}V) — overcharge threshold approaching"))

    if abs(current) > WARN2_CURRENT_MAX:
        alerts.append(('WARNING', f"High current ({current:.2f}A) — elevated stress on cells"))

    if temperature > WARN2_TEMP_MAX:
        alerts.append(('WARNING', f"High temperature ({temperature:.1f}°C) — significant degradation risk"))
    elif temperature < WARN2_TEMP_MIN:
        alerts.append(('WARNING', f"Low temperature ({temperature:.1f}°C) — reduced capacity expected"))

    if alerts:
        return alerts[0]

    # ── ADVISORY checks ───────────────────────────────────────────────────────
    if voltage < WARN1_VOLTAGE_MIN:
        alerts.append(('ADVISORY', f"Voltage slightly low ({voltage:.2f}V) — consider charging soon"))
    elif voltage > WARN1_VOLTAGE_MAX:
        alerts.append(('ADVISORY', f"Voltage slightly elevated ({voltage:.2f}V) — monitor charging"))

    if abs(current) > WARN1_CURRENT_MAX:
        alerts.append(('ADVISORY', f"Moderate current draw ({current:.2f}A) — monitor temperature"))

    if temperature >= WARN1_TEMP_MAX:
        alerts.append(('ADVISORY', f"Temperature elevated ({temperature:.1f}°C) — cooling recommended above 50°C"))
    elif temperature < WARN1_TEMP_MIN:
        alerts.append(('ADVISORY', f"Temperature low ({temperature:.1f}°C) — capacity may be reduced"))

    if alerts:
        return alerts[0]

    return (None, None)


def get_all_alerts(voltage: float, current: float, temperature: float) -> list:
    """
    Returns ALL active alerts across all parameters as a list of (severity, message) tuples.
    Useful for showing a full alert panel.
    """
    alerts = []

    # Voltage
    if voltage < SAFE_VOLTAGE_MIN:
        alerts.append(('CRITICAL', f"Voltage critically low ({voltage:.2f}V)"))
    elif voltage > SAFE_VOLTAGE_MAX:
        alerts.append(('CRITICAL', f"Voltage critically high ({voltage:.2f}V)"))
    elif voltage < WARN2_VOLTAGE_MIN:
        alerts.append(('WARNING',  f"Voltage low ({voltage:.2f}V)"))
    elif voltage > WARN2_VOLTAGE_MAX:
        alerts.append(('WARNING',  f"Voltage high ({voltage:.2f}V)"))
    elif voltage < WARN1_VOLTAGE_MIN:
        alerts.append(('ADVISORY', f"Voltage slightly low ({voltage:.2f}V)"))
    elif voltage > WARN1_VOLTAGE_MAX:
        alerts.append(('ADVISORY', f"Voltage slightly elevated ({voltage:.2f}V)"))

    # Current
    if abs(current) > SAFE_CURRENT_MAX:
        alerts.append(('CRITICAL', f"Current critically high ({current:.2f}A)"))
    elif abs(current) > WARN2_CURRENT_MAX:
        alerts.append(('WARNING',  f"High current ({current:.2f}A)"))
    elif abs(current) > WARN1_CURRENT_MAX:
        alerts.append(('ADVISORY', f"Moderate current ({current:.2f}A)"))

    # Temperature
    if temperature > SAFE_TEMP_MAX:
        alerts.append(('CRITICAL', f"Temperature critically high ({temperature:.1f}°C)"))
    elif temperature < SAFE_TEMP_MIN:
        alerts.append(('CRITICAL', f"Temperature critically low ({temperature:.1f}°C)"))
    elif temperature > WARN2_TEMP_MAX:
        alerts.append(('WARNING',  f"Temperature very high ({temperature:.1f}°C)"))
    elif temperature < WARN2_TEMP_MIN:
        alerts.append(('WARNING',  f"Temperature very low ({temperature:.1f}°C)"))
    elif temperature >= WARN1_TEMP_MAX:
        alerts.append(('ADVISORY', f"Temperature elevated ({temperature:.1f}°C) — above 50°C threshold"))
    elif temperature < WARN1_TEMP_MIN:
        alerts.append(('ADVISORY', f"Temperature low ({temperature:.1f}°C)"))

    return alerts


def soc_status(soc_percent: float) -> str:
    if soc_percent < 10:
        return "EMERGENCY — Shutdown Imminent"
    if soc_percent < 20:
        return "CRITICAL — Charge Immediately"
    if soc_percent < 35:
        return "LOW — Charge Soon"
    if soc_percent < 50:
        return "Below Half — Conserve Power"
    if soc_percent > 95:
        return "Full — Disconnect Charger"
    if soc_percent > 80:
        return "Good — Healthy Charge"
    return "Normal Operation"


def soh_status(soh_percent: float) -> str:
    if soh_percent > 90:
        return "Excellent"
    if soh_percent > 75:
        return "Good"
    if soh_percent > 60:
        return "Degraded"
    return "Replace Battery"


def detect_faults(voltage: float, current: float, temperature: float, soc: float) -> list:
    """
    Returns a list of detected fault strings (empty = no faults).
    """
    faults = []

    # Thermal runaway risk
    if temperature > 55 and abs(current) > 3.0:
        faults.append("Thermal Runaway Risk — High temp + high current simultaneously")

    # Severe thermal stress
    if temperature > 65:
        faults.append(f"Severe Thermal Stress — {temperature:.1f}°C exceeds safe operating zone")

    # Overcharge pattern
    if voltage > 4.2 and current > 0 and soc > 90:
        faults.append("Overcharge Pattern Detected — voltage high while charging at high SoC")

    # Deep discharge
    if voltage < 3.0 and soc < 15:
        faults.append("Deep Discharge Risk — voltage and SoC both critically low")

    # Voltage-SoC mismatch
    expected_v = 2.8 + (soc / 100) * 1.4
    if abs(voltage - expected_v) > 0.45:
        faults.append(f"Voltage/SoC Mismatch ({voltage:.2f}V vs expected {expected_v:.2f}V) — possible cell imbalance")

    # High current + low SoC
    if abs(current) > 3.5 and soc < 20:
        faults.append("High Load at Low SoC — risk of sudden voltage collapse")

    return faults