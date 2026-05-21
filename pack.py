# pack.py
import numpy as np

PACK_CONFIGS = {
    "EV — Standard Range (60 kWh)": {
        "series": 96, "parallel": 1, "label": "96S1P",
        "vehicle": "EV", "capacity_kwh": 60, "cell_capacity_ah": 3.0,
        "nominal_voltage": 355.2, "max_voltage": 403.2, "min_voltage": 268.8,
        "max_current": 300, "max_temp": 45, "warn_temp": 35,
        "description": "Standard EV like Nissan Leaf, Chevy Bolt", "icon": "⚡🚗",
    },
    "EV — Long Range (100 kWh)": {
        "series": 108, "parallel": 2, "label": "108S2P",
        "vehicle": "EV", "capacity_kwh": 100, "cell_capacity_ah": 3.0,
        "nominal_voltage": 399.6, "max_voltage": 453.6, "min_voltage": 302.4,
        "max_current": 500, "max_temp": 45, "warn_temp": 35,
        "description": "Long range EV like Tesla Model S/3", "icon": "⚡🚗",
    },
    "EV — Performance (75 kWh)": {
        "series": 96, "parallel": 2, "label": "96S2P",
        "vehicle": "EV", "capacity_kwh": 75, "cell_capacity_ah": 3.0,
        "nominal_voltage": 355.2, "max_voltage": 403.2, "min_voltage": 268.8,
        "max_current": 600, "max_temp": 50, "warn_temp": 38,
        "description": "Performance EV — high power discharge", "icon": "⚡🏎️",
    },
    "Hybrid — Standard (1.5 kWh)": {
        "series": 28, "parallel": 1, "label": "28S1P",
        "vehicle": "Hybrid", "capacity_kwh": 1.5, "cell_capacity_ah": 6.5,
        "nominal_voltage": 201.6, "max_voltage": 235.2, "min_voltage": 168.0,
        "max_current": 100, "max_temp": 50, "warn_temp": 40,
        "description": "Toyota Prius style hybrid", "icon": "⛽🔋",
    },
    "Hybrid — PHEV (8 kWh)": {
        "series": 40, "parallel": 1, "label": "40S1P",
        "vehicle": "Hybrid", "capacity_kwh": 8, "cell_capacity_ah": 5.0,
        "nominal_voltage": 148.0, "max_voltage": 168.0, "min_voltage": 112.0,
        "max_current": 150, "max_temp": 50, "warn_temp": 40,
        "description": "Plug-in Hybrid like Toyota RAV4 PHEV", "icon": "⛽⚡",
    },
    "Hybrid — Mild 48V (0.5 kWh)": {
        "series": 16, "parallel": 1, "label": "16S1P",
        "vehicle": "Hybrid", "capacity_kwh": 0.5, "cell_capacity_ah": 3.0,
        "nominal_voltage": 48.0, "max_voltage": 57.6, "min_voltage": 40.0,
        "max_current": 50, "max_temp": 55, "warn_temp": 42,
        "description": "48V mild hybrid — regen assist only", "icon": "⛽🔌",
    },
    "AV — Urban Robotaxi (30 kWh)": {
        "series": 80, "parallel": 1, "label": "80S1P",
        "vehicle": "AV", "capacity_kwh": 30, "cell_capacity_ah": 3.0,
        "nominal_voltage": 296.0, "max_voltage": 336.0, "min_voltage": 224.0,
        "max_current": 200, "max_temp": 40, "warn_temp": 30,
        "description": "Autonomous robotaxi — Waymo style", "icon": "🤖🚕",
    },
    "AV — Highway AV (60 kWh)": {
        "series": 96, "parallel": 1, "label": "96S1P",
        "vehicle": "AV", "capacity_kwh": 60, "cell_capacity_ah": 3.0,
        "nominal_voltage": 355.2, "max_voltage": 403.2, "min_voltage": 268.8,
        "max_current": 250, "max_temp": 40, "warn_temp": 30,
        "description": "Highway autonomous vehicle — long range", "icon": "🤖🚗",
    },
    "AV — Delivery Robot (10 kWh)": {
        "series": 24, "parallel": 2, "label": "24S2P",
        "vehicle": "AV", "capacity_kwh": 10, "cell_capacity_ah": 3.0,
        "nominal_voltage": 88.8, "max_voltage": 100.8, "min_voltage": 67.2,
        "max_current": 80, "max_temp": 45, "warn_temp": 35,
        "description": "Last-mile autonomous delivery robot", "icon": "🤖📦",
    },
}

VEHICLE_TYPES = {
    "EV":     [k for k,v in PACK_CONFIGS.items() if v["vehicle"]=="EV"],
    "Hybrid": [k for k,v in PACK_CONFIGS.items() if v["vehicle"]=="Hybrid"],
    "AV":     [k for k,v in PACK_CONFIGS.items() if v["vehicle"]=="AV"],
}

CELL_VOLTAGE_MIN = 2.8
CELL_VOLTAGE_MAX = 4.2
CELL_VOLTAGE_NOM = 3.7


def simulate_cell_voltages(pack_voltage, n_series, soc, seed=None):
    rng = np.random.default_rng(seed)
    avg_cell_v = pack_voltage / n_series
    imbalance_factor = 0.015 + 0.02 * (1 - abs(soc / 100 - 0.5) * 2)
    variations = rng.normal(0, imbalance_factor * avg_cell_v, n_series)
    cell_voltages = avg_cell_v + variations
    cell_voltages = cell_voltages / cell_voltages.sum() * pack_voltage
    return [round(float(v), 4) for v in cell_voltages]


def pack_stats(cell_voltages):
    vmin = min(cell_voltages); vmax = max(cell_voltages)
    delta = vmax - vmin
    if delta < 0.02:   imb = ("Excellent", "#16a34a")
    elif delta < 0.05: imb = ("Good", "#65a30d")
    elif delta < 0.10: imb = ("Moderate — balance recommended", "#d97706")
    elif delta < 0.20: imb = ("Poor — balance required", "#dc2626")
    else:              imb = ("Critical — cell failure risk", "#dc2626")
    weak_soc = max(0, min(100, (vmin - CELL_VOLTAGE_MIN) / (CELL_VOLTAGE_MAX - CELL_VOLTAGE_MIN) * 100))
    return {
        "min_v": round(vmin,4), "max_v": round(vmax,4),
        "avg_v": round(sum(cell_voltages)/len(cell_voltages),4),
        "delta_mv": round(delta*1000,1),
        "pack_voltage": round(sum(cell_voltages),3),
        "imbalance_status": imb[0], "imbalance_color": imb[1],
        "weak_cell_idx": cell_voltages.index(vmin)+1,
        "weak_cell_soc": round(weak_soc,1), "n_cells": len(cell_voltages),
    }


def get_pack_voltage(cell_voltage, n_series):
    return round(cell_voltage * n_series, 2)

def get_pack_capacity(cell_capacity_ah, n_parallel):
    return round(cell_capacity_ah * n_parallel, 2)

def cell_status(voltage):
    if voltage < 3.0:   return ("CRITICAL", "#dc2626")
    if voltage < 3.2:   return ("LOW",      "#d97706")
    if voltage < 3.5:   return ("OKAY",     "#65a30d")
    if voltage <= 4.15: return ("GOOD",     "#16a34a")
    if voltage <= 4.2:  return ("HIGH",     "#d97706")
    return ("OVERCHARGE", "#dc2626")

def get_vehicle_badge_color(vehicle_type):
    return {"EV": "#2563eb", "Hybrid": "#d97706", "AV": "#7c3aed"}.get(vehicle_type, "#64748b")

def get_vehicle_stats(pack_key):
    cfg = PACK_CONFIGS[pack_key]
    return {
        "pack_voltage_nominal": cfg["nominal_voltage"],
        "pack_voltage_max":     cfg["max_voltage"],
        "pack_voltage_min":     cfg["min_voltage"],
        "capacity_kwh":         cfg["capacity_kwh"],
        "max_current_a":        cfg["max_current"],
        "max_power_kw":         round(cfg["nominal_voltage"] * cfg["max_current"] / 1000, 1),
        "warn_temp":            cfg["warn_temp"],
        "max_temp":             cfg["max_temp"],
        "description":          cfg["description"],
        "vehicle":              cfg["vehicle"],
        "icon":                 cfg["icon"],
        "label":                cfg["label"],
    }