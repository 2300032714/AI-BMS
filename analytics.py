# analytics.py
import os
import csv
from datetime import datetime


LOG_FILE = "bms_session_log.csv"
FIELDNAMES = ["timestamp", "voltage", "current", "temperature", "soc", "soh", "faults", "alert_severity"]


def log_reading(voltage: float, current: float, temperature: float,
                soc: float, soh: float, faults: list, severity: str,
                log_file: str = LOG_FILE):
    """Append one sensor reading to the CSV log."""
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "voltage": round(voltage, 3),
        "current": round(current, 3),
        "temperature": round(temperature, 2),
        "soc": round(soc, 2),
        "soh": round(soh, 2),
        "faults": "|".join(faults) if faults else "",
        "alert_severity": severity or "OK",
    }
    file_exists = os.path.exists(log_file)
    with open(log_file, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def load_log(log_file: str = LOG_FILE) -> list:
    """Load all rows from the session log CSV as a list of dicts."""
    if not os.path.exists(log_file):
        return []
    with open(log_file, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)


def clear_log(log_file: str = LOG_FILE):
    if os.path.exists(log_file):
        os.remove(log_file)


def count_charge_cycles(log: list) -> int:
    """
    Estimate charge cycles from log history.
    A cycle = SoC drops below 20% then rises above 80%.
    """
    if not log:
        return 0
    cycles = 0
    low_seen = False
    for row in log:
        try:
            soc = float(row["soc"])
        except (ValueError, KeyError):
            continue
        if soc < 20:
            low_seen = True
        elif soc > 80 and low_seen:
            cycles += 1
            low_seen = False
    return cycles


def session_summary(log: list) -> dict:
    """Return a summary dict for the current session log."""
    if not log:
        return {}
    socs  = [float(r["soc"])  for r in log if r.get("soc")]
    sohs  = [float(r["soh"])  for r in log if r.get("soh")]
    temps = [float(r["temperature"]) for r in log if r.get("temperature")]
    faults_total = sum(1 for r in log if r.get("faults"))

    return {
        "readings":      len(log),
        "avg_soc":       round(sum(socs)  / len(socs),  1) if socs  else None,
        "min_soc":       round(min(socs),  1) if socs  else None,
        "max_soc":       round(max(socs),  1) if socs  else None,
        "avg_soh":       round(sum(sohs)  / len(sohs),  1) if sohs  else None,
        "avg_temp":      round(sum(temps) / len(temps), 1) if temps else None,
        "fault_events":  faults_total,
        "charge_cycles": count_charge_cycles(log),
        "session_start": log[0]["timestamp"]  if log else None,
        "session_end":   log[-1]["timestamp"] if log else None,
    }