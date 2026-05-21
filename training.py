# training.py
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

from data import load_dataset
from models import save_model_bundle
from nasa_data import load_or_generate

try:
    from xgboost import XGBRegressor
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    print("⚠️  XGBoost not installed — run: pip install xgboost")


def engineer_features(df: "pd.DataFrame"):
    """
    Build 12-dimensional feature vector from raw readings.
    Uses cycle info if available (NASA dataset).
    """
    v = df["voltage"].values
    i = df["current"].values
    t = df["temperature"].values

    power          = v * i
    r_proxy        = np.where(np.abs(i) > 0.01, np.abs(v - 3.7) / (np.abs(i) + 1e-3), 0.0)
    temp_stress    = np.exp((t - 25) / 35)
    v_dev          = v - 3.7
    c_rate         = np.abs(i) / 3.0   # 3Ah nominal
    charge_flag    = np.sign(i)
    vt_interaction = v * (t / 25.0)

    feature_names = ["voltage", "current", "temperature", "power",
                     "r_proxy", "temp_stress", "v_deviation",
                     "c_rate", "charge_flag", "vt_interaction"]
    arrays = [v, i, t, power, r_proxy, temp_stress, v_dev,
              c_rate, charge_flag, vt_interaction]

    # Add cycle feature if NASA dataset
    if "cycle" in df.columns:
        cycle_norm = df["cycle"].values / df["cycle"].max()
        arrays.append(cycle_norm)
        feature_names.append("cycle_norm")

    if "c_rate" in df.columns and "c_rate" not in feature_names:
        arrays.append(df["c_rate"].values)
        feature_names.append("c_rate_true")

    return np.column_stack(arrays), feature_names


def train_and_save(data_csv="battery_data.csv", model_out="production_bms_model.pkl"):
    print("📥 Loading / generating dataset...")

    # Use NASA-style dataset (generates if not present or old format)
    df = load_or_generate(data_csv)
    print(f"   Dataset shape: {df.shape}")

    # Feature engineering
    print("🔧 Engineering features...")
    X, feature_names = engineer_features(df)
    y_soc = np.clip(df["soc"].values, 0.0, 1.0)

    # Use real SoH labels if available (NASA dataset has them)
    if "soh" in df.columns:
        y_soh = np.clip(df["soh"].values, 0.60, 1.0)
        print(f"   Using REAL SoH labels from dataset")
    else:
        # Fallback synthetic SoH
        y_soh = np.clip(1.0 - 0.35 * np.clip((df["temperature"].values - 25) / 40, 0, 1), 0.60, 1.0)
        print(f"   Using synthetic SoH labels")

    print(f"   SoH range: {y_soh.min():.3f} – {y_soh.max():.3f} | Mean: {y_soh.mean():.3f}")
    print(f"   Features ({len(feature_names)}): {feature_names}")

    X_train, X_test, y_soc_train, y_soc_test, y_soh_train, y_soh_test = train_test_split(
        X, y_soc, y_soh, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # ── SoC: Random Forest ────────────────────────────────────────────────────
    print("\n🌳 Training Random Forest (SoC)...")
    rf = RandomForestRegressor(n_estimators=300, max_depth=14,
                               min_samples_leaf=2, random_state=42, n_jobs=-1)
    rf.fit(X_train_s, y_soc_train)
    rf_pred = np.clip(rf.predict(X_test_s), 0, 1)
    rf_r2   = r2_score(y_soc_test, rf_pred)

    soc_model = rf

    # ── SoC: XGBoost + Ensemble ───────────────────────────────────────────────
    if XGB_AVAILABLE:
        print("⚡ Training XGBoost (SoC)...")
        xgb = XGBRegressor(n_estimators=400, max_depth=8, learning_rate=0.04,
                           subsample=0.85, colsample_bytree=0.85,
                           random_state=42, n_jobs=-1, verbosity=0)
        xgb.fit(X_train_s, y_soc_train)
        xgb_pred = np.clip(xgb.predict(X_test_s), 0, 1)
        xgb_r2   = r2_score(y_soc_test, xgb_pred)
        ens_pred = np.clip((rf_pred + xgb_pred) / 2, 0, 1)
        ens_r2   = r2_score(y_soc_test, ens_pred)

        print(f"\n   {'Model':<12} {'R²':>8} {'RMSE':>10}")
        print(f"   {'─'*32}")
        for name, pred, r2 in [("RF", rf_pred, rf_r2), ("XGBoost", xgb_pred, xgb_r2), ("Ensemble", ens_pred, ens_r2)]:
            rmse = np.sqrt(mean_squared_error(y_soc_test, pred))
            print(f"   {name:<12} {r2:>8.4f} {rmse:>10.5f}")

        soc_model = xgb if xgb_r2 >= rf_r2 else rf
        print(f"\n   ✅ Using {'XGBoost' if xgb_r2 >= rf_r2 else 'RF'} as SoC model")

    # ── SoH Model (now with real labels!) ────────────────────────────────────
    print("\n🔬 Training SoH model (real multi-cycle labels)...")
    soh_model = RandomForestRegressor(n_estimators=300, max_depth=12,
                                      min_samples_leaf=3, random_state=42, n_jobs=-1)
    soh_model.fit(X_train_s, y_soh_train)
    soh_pred = soh_model.predict(X_test_s)
    soh_r2   = r2_score(y_soh_test, soh_pred)
    soh_rmse = np.sqrt(mean_squared_error(y_soh_test, soh_pred))
    print(f"   ✅ SoH model | R²={soh_r2:.4f} | RMSE={soh_rmse:.5f}")

    # ── Cross-validation ──────────────────────────────────────────────────────
    print("\n🔁 Cross-validating SoC (5-fold)...")
    cv = cross_val_score(soc_model, scaler.transform(X), y_soc, cv=5, scoring="r2", n_jobs=-1)
    print(f"   CV R²: {cv.round(4)} | Mean={cv.mean():.4f} ± {cv.std():.4f}")

    # ── Feature importance ────────────────────────────────────────────────────
    if hasattr(soc_model, "feature_importances_"):
        print("\n📊 Feature importance (SoC):")
        fi = soc_model.feature_importances_
        for idx in np.argsort(fi)[::-1]:
            if idx < len(feature_names):
                bar = "█" * int(fi[idx] * 40)
                print(f"   {feature_names[idx]:18s} {bar} {fi[idx]:.3f}")

    print("\n📊 Feature importance (SoH):")
    fi_soh = soh_model.feature_importances_
    for idx in np.argsort(fi_soh)[::-1]:
        if idx < len(feature_names):
            bar = "█" * int(fi_soh[idx] * 40)
            print(f"   {feature_names[idx]:18s} {bar} {fi_soh[idx]:.3f}")

    save_model_bundle(soc_model, scaler, model_out, soh_model=soh_model)
    print(f"\n🎉 Done! Model saved to {model_out}")
    return soc_model, scaler, soh_model


if __name__ == "__main__":
    train_and_save("battery_data.csv", "production_bms_model.pkl")