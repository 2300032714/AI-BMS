# models.py
import os
import joblib
import numpy as np

MODEL_FILE = "production_bms_model.pkl"


def _build_features(voltage: float, current: float, temperature: float,
                    cycle: int = 0) -> np.ndarray:
    """
    Build feature vector — MUST match engineer_features() in training.py exactly.
    Always update both together if you add/remove features.

    Features (11):
      voltage, current, temperature, power, r_proxy, temp_stress,
      v_deviation, c_rate, charge_flag, vt_interaction, cycle_norm
    """
    v, i, t = voltage, current, temperature

    power          = v * i
    r_proxy        = abs(v - 3.7) / (abs(i) + 1e-3) if abs(i) > 0.01 else 0.0
    temp_stress    = np.exp((t - 25) / 35)
    v_dev          = v - 3.7
    c_rate         = abs(i) / 3.0          # normalised to 3 Ah nominal
    charge_flag    = float(np.sign(i))
    vt_interaction = v * (t / 25.0)
    cycle_norm     = float(cycle) / 300.0  # normalised to 300 cycle max

    return np.array([[v, i, t, power, r_proxy, temp_stress,
                      v_dev, c_rate, charge_flag, vt_interaction,
                      cycle_norm]])


def save_model_bundle(model, scaler, path: str = MODEL_FILE, soh_model=None):
    bundle = {"model": model, "scaler": scaler}
    if soh_model is not None:
        bundle["soh_model"] = soh_model
    joblib.dump(bundle, path)
    print(f"✅ Model bundle saved → {os.path.abspath(path)}")


def load_model_bundle(path: str = MODEL_FILE):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model not found: {os.path.abspath(path)}\n"
            f"Run: python training.py"
        )
    bundle = joblib.load(path)
    return bundle["model"], bundle["scaler"], bundle.get("soh_model", None)


def predict_soc_percent(model, scaler,
                        voltage: float, current: float, temperature: float,
                        cycle: int = 0) -> float:
    X        = _build_features(voltage, current, temperature, cycle)
    X_scaled = scaler.transform(X)
    soc      = float(np.clip(model.predict(X_scaled)[0], 0.0, 1.0))
    return round(soc * 100.0, 2)


def predict_soh_percent(soh_model, scaler,
                        voltage: float, current: float, temperature: float,
                        cycle: int = 0) -> float:
    if soh_model is not None:
        X        = _build_features(voltage, current, temperature, cycle)
        X_scaled = scaler.transform(X)
        soh      = float(np.clip(soh_model.predict(X_scaled)[0], 0.60, 1.0))
        return round(soh * 100.0, 2)

    # Physics-based fallback (no model)
    temp_stress = max(0.0, (temperature - 25) / 60)
    volt_stress = max(0.0, (voltage - 4.1) / 0.2)
    cycle_fade  = cycle * 0.0004
    soh = 1.0 - 0.15 * temp_stress - 0.10 * volt_stress - cycle_fade
    return round(float(np.clip(soh, 0.60, 1.0)) * 100.0, 2)