# dashboard.py
# Run with: streamlit run dashboard.py

import time
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

from models        import load_model_bundle, predict_soc_percent, predict_soh_percent
from utils         import safety_check, get_all_alerts, soc_status, soh_status, detect_faults
from analytics     import log_reading, load_log, clear_log, session_summary
from estimator     import estimate_remaining_time, estimate_power, energy_remaining_wh
from pack          import PACK_CONFIGS, VEHICLE_TYPES, simulate_cell_voltages, pack_stats, cell_status, get_pack_voltage, get_pack_capacity, get_vehicle_badge_color, get_vehicle_stats
from alerts        import send_email_alert, build_alert_body, SOUND_CRITICAL_JS, SOUND_WARNING_JS
from rul           import estimate_rul, rul_trend
from range_estimator import estimate_range, range_by_speed, VEHICLE_PROFILES
from thermal       import (classify_thermal_zone, thermal_runaway_risk,
                            time_to_critical, cooling_recommendation, ThermalTracker)
from arduino_serial import list_ports, start_serial, stop_serial, get_latest, is_connected, SyntheticStream

st.set_page_config(
    page_title="AI Battery Management System",
    page_icon="🔋",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');
:root {
  --bg-main:#f0f4f8;--bg-white:#fff;
  --blue:#2563eb;--blue-light:#eff6ff;--blue-mid:#bfdbfe;
  --green:#16a34a;--green-light:#f0fdf4;--green-mid:#bbf7d0;
  --red:#dc2626;--red-light:#fef2f2;--red-mid:#fecaca;
  --amber:#d97706;--amber-light:#fffbeb;--amber-mid:#fde68a;
  --sky:#0284c7;--sky-light:#f0f9ff;--sky-mid:#bae6fd;
  --purple:#7c3aed;--purple-light:#f5f3ff;--purple-mid:#ddd6fe;
  --text-dark:#0f172a;--text-body:#334155;--text-muted:#64748b;--text-faint:#94a3b8;
  --border:#e2e8f0;
  --shadow-sm:0 1px 3px rgba(0,0,0,0.08);
  --shadow-md:0 4px 12px rgba(0,0,0,0.08);
  --shadow-lg:0 10px 24px rgba(0,0,0,0.09);
}
html,body,[class*="css"],.stApp{font-family:'DM Sans',sans-serif !important;background:var(--bg-main) !important;color:var(--text-body) !important;}
.block-container{padding:1.5rem 2.5rem !important;max-width:100% !important;}
[data-testid="stSidebar"]{background:#1e293b !important;}
[data-testid="stSidebar"] *{color:#e2e8f0 !important;}
[data-testid="stSidebar"] label{font-family:'DM Sans',sans-serif !important;font-size:0.78rem !important;letter-spacing:0.04em !important;color:#cbd5e1 !important;font-weight:600 !important;}
[data-testid="stSidebar"] [data-baseweb="select"] > div{background:#0f172a !important;border:1.5px solid #3b82f6 !important;border-radius:8px !important;color:#fff !important;}
[data-testid="stSidebar"] [data-baseweb="select"] > div:hover{border-color:#60a5fa !important;background:#1e3a5f !important;}
[data-testid="stSidebar"] [data-baseweb="select"] span{color:#ffffff !important;font-weight:600 !important;font-size:0.85rem !important;}
[data-testid="stSidebar"] [data-baseweb="select"] svg{fill:#60a5fa !important;}
[data-testid="stSidebar"] [data-baseweb="popover"] li{background:#1e293b !important;color:#e2e8f0 !important;}
[data-testid="stSidebar"] [data-baseweb="popover"] li:hover{background:#2563eb !important;color:#fff !important;}
[data-testid="stSidebar"] [data-baseweb="popover"] [aria-selected="true"]{background:#1d4ed8 !important;color:#fff !important;font-weight:700 !important;}
[data-testid="stSidebar"] [data-baseweb="popover"] [aria-selected="true"]::after{content:" ✓";color:#60a5fa;}
[data-testid="stSidebar"] [data-baseweb="input"]{background:#0f172a !important;border:1.5px solid #3b82f6 !important;border-radius:8px !important;}
[data-testid="stSidebar"] [data-baseweb="input"] input{color:#ffffff !important;font-size:0.85rem !important;font-weight:500 !important;}
[data-testid="stSidebar"] [data-baseweb="input"]:focus-within{border-color:#60a5fa !important;box-shadow:0 0 0 2px rgba(96,165,250,0.2) !important;}
[data-testid="stSidebar"] [data-testid="stNumberInput"] input{color:#ffffff !important;background:#0f172a !important;font-size:0.9rem !important;font-weight:600 !important;}
[data-testid="stSidebar"] [data-testid="stNumberInput"] > div > div{background:#0f172a !important;border:1.5px solid #3b82f6 !important;border-radius:8px !important;}
[data-testid="stSidebar"] [data-testid="stNumberInput"] button{background:#1e3a5f !important;border-color:#3b82f6 !important;color:#60a5fa !important;}
[data-testid="stSidebar"] [data-testid="stCheckbox"] label{color:#e2e8f0 !important;font-size:0.85rem !important;font-weight:600 !important;}
[data-testid="stSidebar"] [data-testid="stCheckbox"] [role="checkbox"]{background:#0f172a !important;border:2px solid #3b82f6 !important;border-radius:4px !important;}
[data-testid="stSidebar"] [data-testid="stCheckbox"] [aria-checked="true"]{background:#2563eb !important;border-color:#2563eb !important;}
[data-testid="stSidebar"] [data-testid="stTextInput"] input{color:#ffffff !important;background:#0f172a !important;border:1.5px solid #3b82f6 !important;border-radius:8px !important;font-size:0.85rem !important;padding:0.4rem 0.7rem !important;}
[data-testid="stSidebar"] [data-testid="stTextInput"] input::placeholder{color:#475569 !important;}
[data-testid="stSidebar"] [data-testid="stRadio"] label{color:#e2e8f0 !important;font-size:0.85rem !important;font-weight:500 !important;}
[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stTickBar"]{color:#64748b !important;}
[data-testid="stSidebar"] p{color:#e2e8f0 !important;font-size:0.85rem !important;}
.sidebar-brand{font-size:1.05rem;font-weight:700;color:#fff !important;padding:0.5rem 0 1rem;border-bottom:1px solid #334155;margin-bottom:1.2rem;}
.sidebar-section{font-family:'DM Sans',sans-serif;font-size:0.78rem;font-weight:700;letter-spacing:0.06em;text-transform:uppercase;color:#94a3b8 !important;border-bottom:1px solid #334155;padding-bottom:0.5rem;margin:1.4rem 0 0.9rem;}
.stButton>button{font-family:'DM Sans',sans-serif !important;font-size:0.8rem !important;font-weight:600 !important;background:#2563eb !important;color:#fff !important;border:none !important;border-radius:8px !important;padding:0.55rem 1rem !important;transition:all 0.18s !important;}
.stButton>button:hover{background:#1d4ed8 !important;box-shadow:0 4px 12px rgba(37,99,235,0.35) !important;transform:translateY(-1px) !important;}
[data-testid="stDownloadButton"] button{background:#334155 !important;font-size:0.75rem !important;}
.main-header{background:linear-gradient(135deg,#1e3a8a 0%,#1d4ed8 50%,#2563eb 100%);border-radius:16px;padding:1.6rem 2rem;margin-bottom:1.2rem;box-shadow:var(--shadow-lg);display:flex;align-items:center;justify-content:space-between;position:relative;overflow:hidden;}
.main-header::before{content:'';position:absolute;top:-50px;right:-50px;width:200px;height:200px;background:rgba(255,255,255,0.05);border-radius:50%;}
.header-title{font-size:1.75rem;font-weight:700;color:#fff;margin:0 0 0.25rem;line-height:1;}
.header-sub{font-family:'DM Mono',monospace;font-size:0.68rem;letter-spacing:0.12em;color:rgba(255,255,255,0.5);text-transform:uppercase;}
.status-pill{display:inline-flex;align-items:center;gap:0.4rem;background:rgba(34,197,94,0.2);border:1px solid rgba(34,197,94,0.35);border-radius:20px;padding:0.25rem 0.8rem;font-size:0.7rem;font-weight:600;color:#86efac;margin-top:0.4rem;}
.status-dot{width:6px;height:6px;border-radius:50%;background:#4ade80;box-shadow:0 0 6px #4ade80;animation:blink 2s ease-in-out infinite;}
.live-pill{display:inline-flex;align-items:center;gap:0.4rem;background:rgba(220,38,38,0.15);border:1px solid rgba(220,38,38,0.35);border-radius:20px;padding:0.25rem 0.8rem;font-size:0.7rem;font-weight:600;color:#fca5a5;margin-top:0.4rem;margin-left:0.5rem;}
.live-dot{width:6px;height:6px;border-radius:50%;background:#f87171;box-shadow:0 0 6px #f87171;animation:blink 0.8s ease-in-out infinite;}
.header-badge{background:rgba(255,255,255,0.12);border:1px solid rgba(255,255,255,0.2);border-radius:12px;padding:0.8rem 1.3rem;text-align:right;z-index:1;}
.header-badge-label{font-family:'DM Mono',monospace;font-size:0.6rem;letter-spacing:0.12em;color:rgba(255,255,255,0.55);text-transform:uppercase;margin-bottom:0.15rem;}
.header-badge-value{font-size:0.9rem;font-weight:600;color:#fff;}
.alert-critical{background:var(--red-light);border:1.5px solid var(--red-mid);border-left:5px solid var(--red);border-radius:10px;color:var(--red);font-weight:600;font-size:0.9rem;padding:0.9rem 1.4rem;margin:0.6rem 0;box-shadow:0 2px 12px rgba(220,38,38,0.15);animation:pulseRed 1.4s ease-in-out infinite;display:flex;align-items:center;gap:0.6rem;}
.alert-warning{background:var(--amber-light);border:1.5px solid var(--amber-mid);border-left:5px solid var(--amber);border-radius:10px;color:var(--amber);font-weight:600;font-size:0.9rem;padding:0.9rem 1.4rem;margin:0.6rem 0;display:flex;align-items:center;gap:0.6rem;}
.alert-advisory{background:var(--sky-light);border:1.5px solid var(--sky-mid);border-left:5px solid var(--sky);border-radius:10px;color:var(--sky);font-weight:600;font-size:0.9rem;padding:0.9rem 1.4rem;margin:0.6rem 0;display:flex;align-items:center;gap:0.6rem;}
.alert-ok{background:var(--green-light);border:1.5px solid var(--green-mid);border-left:5px solid var(--green);border-radius:10px;color:var(--green);font-weight:600;font-size:0.9rem;padding:0.9rem 1.4rem;margin:0.6rem 0;display:flex;align-items:center;gap:0.6rem;}
.alert-row-critical{background:var(--red-light);border:1px solid var(--red-mid);border-left:4px solid var(--red);border-radius:8px;color:#b91c1c;font-size:0.82rem;font-weight:500;padding:0.55rem 1rem;margin:0.25rem 0;display:flex;align-items:center;gap:0.5rem;}
.alert-row-warning{background:var(--amber-light);border:1px solid var(--amber-mid);border-left:4px solid var(--amber);border-radius:8px;color:#92400e;font-size:0.82rem;font-weight:500;padding:0.55rem 1rem;margin:0.25rem 0;display:flex;align-items:center;gap:0.5rem;}
.alert-row-advisory{background:var(--sky-light);border:1px solid var(--sky-mid);border-left:4px solid var(--sky);border-radius:8px;color:#075985;font-size:0.82rem;font-weight:500;padding:0.55rem 1rem;margin:0.25rem 0;display:flex;align-items:center;gap:0.5rem;}
.info-card{background:var(--bg-white);border:1.5px solid var(--border);border-radius:14px;padding:1.1rem 1.3rem;box-shadow:var(--shadow-sm);height:100%;transition:box-shadow 0.2s,transform 0.2s;}
.info-card:hover{box-shadow:var(--shadow-md);transform:translateY(-2px);}
.info-card-title{font-family:'DM Mono',monospace;font-size:0.6rem;letter-spacing:0.16em;text-transform:uppercase;color:var(--text-faint);margin-bottom:0.6rem;}
.info-card-value{font-family:'DM Mono',monospace;font-size:1.55rem;font-weight:500;color:var(--text-dark);line-height:1.1;}
.info-card-sub{font-size:0.75rem;color:var(--text-muted);margin-top:0.3rem;}
.info-card-icon{font-size:1.4rem;margin-bottom:0.4rem;}
.metric-card{background:var(--bg-white);border:1.5px solid var(--border);border-radius:14px;padding:1.1rem 1.3rem;margin-bottom:0.6rem;box-shadow:var(--shadow-sm);transition:box-shadow 0.2s,transform 0.2s;}
.metric-card:hover{box-shadow:var(--shadow-md);transform:translateY(-2px);}
.metric-card-top{display:flex;align-items:center;justify-content:space-between;margin-bottom:0.5rem;}
.metric-label{font-family:'DM Mono',monospace;font-size:0.62rem;letter-spacing:0.14em;text-transform:uppercase;color:var(--text-faint);}
.metric-icon{font-size:1rem;opacity:0.7;}
.metric-value{font-family:'DM Mono',monospace;font-size:1.65rem;font-weight:500;color:var(--text-dark);line-height:1.1;}
.metric-unit{font-size:0.8rem;color:var(--text-faint);margin-left:0.2rem;}
.gauge-card{background:var(--bg-white);border:1.5px solid var(--border);border-radius:14px;padding:0.5rem;box-shadow:var(--shadow-sm);}
.cell-chip{display:inline-flex;flex-direction:column;align-items:center;background:var(--bg-white);border:1.5px solid var(--border);border-radius:10px;padding:0.6rem 0.9rem;margin:0.25rem;min-width:80px;box-shadow:var(--shadow-sm);}
.cell-chip-label{font-family:'DM Mono',monospace;font-size:0.58rem;color:var(--text-faint);text-transform:uppercase;letter-spacing:0.1em;margin-bottom:0.2rem;}
.cell-chip-v{font-family:'DM Mono',monospace;font-size:1.05rem;font-weight:600;}
.cell-chip-status{font-size:0.6rem;font-weight:600;margin-top:0.15rem;}
.fault-item{background:#fff5f5;border:1.5px solid #fca5a5;border-left:4px solid var(--red);border-radius:8px;padding:0.65rem 1rem;margin:0.35rem 0;color:#b91c1c;font-size:0.84rem;font-weight:500;display:flex;align-items:center;gap:0.5rem;}
.param-bar-wrap{background:var(--bg-white);border:1.5px solid var(--border);border-radius:14px;padding:1.1rem 1.4rem;box-shadow:var(--shadow-sm);margin-bottom:0.6rem;}
.param-bar-label{font-family:'DM Mono',monospace;font-size:0.62rem;letter-spacing:0.14em;text-transform:uppercase;color:var(--text-faint);margin-bottom:0.35rem;display:flex;justify-content:space-between;align-items:center;}
.param-bar-value{font-weight:700;font-size:0.82rem;}
.param-bar-track{height:8px;border-radius:4px;background:#f1f5f9;overflow:hidden;margin-top:0.4rem;}
.param-bar-fill{height:100%;border-radius:4px;transition:width 0.4s ease;}
.section-header{font-family:'DM Mono',monospace;font-size:0.65rem;letter-spacing:0.16em;text-transform:uppercase;color:var(--text-faint);border-bottom:2px solid var(--border);padding-bottom:0.5rem;margin:1.4rem 0 1rem;}
.serial-connected{background:#052e16;border:1.5px solid #16a34a;border-left:4px solid #22c55e;border-radius:8px;padding:0.6rem 1rem;color:#86efac;font-size:0.82rem;font-weight:600;margin:0.4rem 0;}
.serial-disconnected{background:#1c0a0a;border:1.5px solid #dc2626;border-left:4px solid #ef4444;border-radius:8px;padding:0.6rem 1rem;color:#fca5a5;font-size:0.82rem;font-weight:600;margin:0.4rem 0;word-break:break-word;}
.serial-connecting{background:#0c1a2e;border:1.5px solid #3b82f6;border-left:4px solid #60a5fa;border-radius:8px;padding:0.6rem 1rem;color:#93c5fd;font-size:0.82rem;font-weight:600;margin:0.4rem 0;}
.serial-warning{background:#1c1200;border:1.5px solid #d97706;border-left:4px solid #f59e0b;border-radius:8px;padding:0.6rem 1rem;color:#fcd34d;font-size:0.82rem;font-weight:600;margin:0.4rem 0;}
[data-testid="stMetric"]{background:var(--bg-white) !important;border:1.5px solid var(--border) !important;border-radius:12px !important;padding:1rem 1.2rem !important;box-shadow:var(--shadow-sm) !important;}
[data-testid="stMetricLabel"] p{font-family:'DM Mono',monospace !important;font-size:0.62rem !important;letter-spacing:0.12em !important;color:var(--text-faint) !important;text-transform:uppercase !important;}
[data-testid="stMetricValue"]{font-family:'DM Mono',monospace !important;color:var(--text-dark) !important;font-size:1.4rem !important;}
@keyframes pulseRed{0%,100%{box-shadow:0 2px 8px rgba(220,38,38,0.15);}50%{box-shadow:0 2px 22px rgba(220,38,38,0.35);}}
@keyframes blink{0%,100%{opacity:1;}50%{opacity:0.3;}}
#MainMenu,footer{visibility:hidden;}
</style>
""", unsafe_allow_html=True)


# ── Load model ─────────────────────────────────────────────────────────────────
@st.cache_resource
def get_models():
    return load_model_bundle("production_bms_model.pkl")

try:
    model, scaler, soh_model = get_models()
except Exception as e:
    st.error(f"Model load failed: {e} — Run `python training.py` first.")
    st.stop()

# ── Session state ──────────────────────────────────────────────────────────────
for key, default in [("history", []), ("last_severity", None),
                     ("serial_stream", None), ("soh_history", []),
                     ("cycle_count", 0), ("thermal_tracker", ThermalTracker(window=20))]:
    if key not in st.session_state:
        st.session_state[key] = default


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-brand">🔋 AI-BMS Control Panel</div>', unsafe_allow_html=True)

    # ── Data Source ────────────────────────────────────────────────────────
    st.markdown('<div class="sidebar-section">Data Source</div>', unsafe_allow_html=True)
    data_source = st.radio("Input mode", ["Manual Sliders", "Arduino/ESP32 Serial", "Auto Simulation"],
                           label_visibility="collapsed")

    if data_source == "Arduino/ESP32 Serial":
        ports = list_ports()
        if ports:
            selected_port = st.selectbox("Serial Port", ports)
            baud_rate     = st.selectbox("Baud Rate", [9600, 115200, 57600], index=0)
            col_s1, col_s2 = st.columns(2)
            with col_s1:
                if st.button("Connect", use_container_width=True):
                    start_serial(selected_port, baud_rate)
                    st.markdown(f'<div class="serial-connecting">🔵 Connecting to {selected_port}...</div>', unsafe_allow_html=True)
            with col_s2:
                if st.button("Disconnect", use_container_width=True):
                    stop_serial()
            latest = get_latest()
            if latest.get("connected"):
                st.markdown('<div class="serial-connected">🟢 Arduino Connected — Live Data</div>', unsafe_allow_html=True)
            elif latest.get("error"):
                st.markdown(f'<div class="serial-disconnected">🔴 {latest["error"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="serial-warning">⚠️ No serial ports found. Connect your Arduino/ESP32.</div>', unsafe_allow_html=True)
            st.markdown("""<div style='font-family:DM Mono,monospace;font-size:0.65rem;color:#64748b;line-height:1.8;'>
            Install: pip install pyserial<br>
            Then connect Arduino via USB.
            </div>""", unsafe_allow_html=True)

    elif data_source == "Auto Simulation":
        sim_speed = st.slider("Update interval (sec)", 0.5, 5.0, 1.0, 0.5)
        if "synth_stream" not in st.session_state:
            st.session_state.synth_stream = SyntheticStream()

    # ── Manual sliders (shown in all modes as reference) ───────────────────
    st.markdown('<div class="sidebar-section">Sensor Values</div>', unsafe_allow_html=True)
    if data_source == "Manual Sliders":
        voltage     = st.slider("Voltage (V)",      min_value=2.5,   max_value=4.5,  value=3.78, step=0.01)
        current     = st.slider("Current (A)",      min_value=-6.0,  max_value=6.0,  value=0.68, step=0.01)
        temperature = st.slider("Temperature (°C)", min_value=-10.0, max_value=80.0, value=25.0, step=0.5)
    elif data_source == "Arduino/ESP32 Serial":
        live = get_latest()
        voltage     = live.get("voltage",     None) or 3.78
        current     = live.get("current",     None) or 0.68
        temperature = live.get("temperature", None) or 25.0
        gas_live    = live.get("gas_ppm",     None) or 0
        pir_live    = live.get("pir",         False)
        r1_live     = live.get("relay1",      False)
        r2_live     = live.get("relay2",      False)
        # Ensure numeric types — never None
        voltage     = float(voltage)     if voltage     is not None else 3.78
        current     = float(current)     if current     is not None else 0.68
        temperature = float(temperature) if temperature is not None else 25.0
        gas_live    = int(gas_live)      if gas_live    is not None else 0

        # Show waiting message if no data yet
        if live.get("voltage") is None:
            st.markdown('<div class="serial-connecting">⏳ Waiting for first reading...</div>', unsafe_allow_html=True)

        # Show labeled live readings in sidebar
        pir_color  = "#ef4444" if pir_live  else "#22c55e"
        pir_text   = "DETECTED" if pir_live  else "CLEAR"
        r1_color   = "#ef4444" if r1_live   else "#22c55e"
        r1_text    = "TRIPPED"  if r1_live   else "OFF"
        r2_color   = "#f59e0b"  if r2_live   else "#22c55e"
        r2_text    = "ACTIVE"   if r2_live   else "OFF"
        gas_color  = "#ef4444"  if gas_live >= 600 else ("#f59e0b" if gas_live >= 300 else "#22c55e")

        st.markdown(f"""
        <div style='background:#0f172a;border:1.5px solid #1e3a5f;border-radius:10px;
                    padding:0.9rem 1rem;margin:0.4rem 0;font-family:DM Mono,monospace;'>
            <div style='font-size:0.62rem;color:#64748b;letter-spacing:0.1em;
                        text-transform:uppercase;margin-bottom:0.6rem;'>
                Live ESP32 Readings
            </div>
            <div style='display:flex;justify-content:space-between;
                        padding:0.3rem 0;border-bottom:1px solid #1e293b;'>
                <span style='color:#94a3b8;font-size:0.75rem;'>🎛️ Voltage</span>
                <span style='color:#38bdf8;font-size:0.8rem;font-weight:700;'>{voltage:.3f} V</span>
            </div>
            <div style='display:flex;justify-content:space-between;
                        padding:0.3rem 0;border-bottom:1px solid #1e293b;'>
                <span style='color:#94a3b8;font-size:0.75rem;'>💡 Temperature</span>
                <span style='color:#fb923c;font-size:0.8rem;font-weight:700;'>{temperature:.1f} °C</span>
            </div>
            <div style='display:flex;justify-content:space-between;
                        padding:0.3rem 0;border-bottom:1px solid #1e293b;'>
                <span style='color:#94a3b8;font-size:0.75rem;'>💨 Gas PPM</span>
                <span style='color:{gas_color};font-size:0.8rem;font-weight:700;'>{gas_live} ppm</span>
            </div>
            <div style='display:flex;justify-content:space-between;
                        padding:0.3rem 0;border-bottom:1px solid #1e293b;'>
                <span style='color:#94a3b8;font-size:0.75rem;'>🚶 PIR</span>
                <span style='color:{pir_color};font-size:0.8rem;font-weight:700;'>{pir_text}</span>
            </div>
            <div style='display:flex;justify-content:space-between;
                        padding:0.3rem 0;border-bottom:1px solid #1e293b;'>
                <span style='color:#94a3b8;font-size:0.75rem;'>⚡ Relay 1</span>
                <span style='color:{r1_color};font-size:0.8rem;font-weight:700;'>{r1_text}</span>
            </div>
            <div style='display:flex;justify-content:space-between;padding:0.3rem 0;'>
                <span style='color:#94a3b8;font-size:0.75rem;'>⚡ Relay 2</span>
                <span style='color:{r2_color};font-size:0.8rem;font-weight:700;'>{r2_text}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        voltage, current, temperature = 3.78, 0.68, 25.0   # defaults for auto sim

    # ── Safety net — ensure values are never None before prediction ──────────
    voltage     = float(voltage)     if voltage     is not None else 3.78
    current     = float(current)     if current     is not None else 0.68
    temperature = float(temperature) if temperature is not None else 25.0

    # ── Pack config ─────────────────────────────────────────────────────────
    st.markdown('<div class="sidebar-section">Vehicle Type</div>', unsafe_allow_html=True)
    vehicle_type = st.selectbox("Vehicle", ["⚡ Electric Vehicle (EV)", "⛽ Hybrid Vehicle", "🤖 Autonomous Vehicle (AV)"],
                                label_visibility="collapsed")
    vtype_key = "EV" if "EV" in vehicle_type else ("Hybrid" if "Hybrid" in vehicle_type else "AV")
    available_packs = VEHICLE_TYPES[vtype_key]
    pack_choice = st.selectbox("Pack Model", available_packs, label_visibility="collapsed")

    # Show vehicle specs
    vcfg = PACK_CONFIGS[pack_choice]
    vbadge_color = get_vehicle_badge_color(vtype_key)
    st.markdown(f"""<div style='background:{vbadge_color}18;border:1px solid {vbadge_color}44;
        border-radius:8px;padding:0.7rem 0.9rem;margin:0.4rem 0;
        font-family:DM Mono,monospace;font-size:0.62rem;color:#94a3b8;line-height:1.9;'>
        <span style='color:{vbadge_color};font-weight:700;'>{vcfg['icon']} {vcfg['label']}</span><br>
        {vcfg['description']}<br>
        Voltage &nbsp; {vcfg['nominal_voltage']}V nominal<br>
        Capacity &nbsp; {vcfg['capacity_kwh']} kWh<br>
        Max Current &nbsp; {vcfg['max_current']}A<br>
        Warn Temp &nbsp; &gt;{vcfg['warn_temp']}°C
        </div>""", unsafe_allow_html=True)

    capacity_ah = vcfg["cell_capacity_ah"]

    # ── RUL + Range inputs ──────────────────────────────────────────────────
    st.markdown('<div class="sidebar-section">AI Predictions</div>', unsafe_allow_html=True)
    cycles_done = st.number_input("Cycles completed", min_value=0, max_value=5000, value=0, step=10)
    dod_pct     = st.slider("Avg Depth of Discharge (%)", 20, 100, 80, 5)
    drive_mode  = st.selectbox("Drive Mode", ["city", "mixed", "highway", "sport"], index=1)

    # ── Alert settings ──────────────────────────────────────────────────────
    st.markdown('<div class="sidebar-section">Alerts</div>', unsafe_allow_html=True)
    sound_alerts = st.checkbox("Sound alerts", value=True)
    email_alerts = st.checkbox("Email alerts", value=False)
    if email_alerts:
        email_to   = st.text_input("Recipient email", placeholder="you@gmail.com")
        email_from = st.text_input("Sender Gmail",    placeholder="sender@gmail.com")
        email_pass = st.text_input("App Password",    type="password")
    else:
        email_to = email_from = email_pass = ""

    # Test email button
    if email_alerts and email_to and email_from and email_pass:
        if st.button("📧 Test Email Now", use_container_width=True):
            from alerts import send_email_alert
            ok, msg = send_email_alert(
                "Test Alert — AI-BMS",
                "This is a test email from your AI-BMS dashboard.\nEmail alerts are working correctly!",
                sender=email_from, password=email_pass, receiver=email_to
            )
            if ok:
                st.session_state["last_email_sent"]   = datetime.now().strftime("%H:%M:%S")
                st.session_state["last_email_status"] = "sent"
            else:
                st.session_state["last_email_status"] = f"failed: {msg}"

    # Show email status in sidebar
    if email_alerts:
        last_sent   = st.session_state.get("last_email_sent",   None)
        last_status = st.session_state.get("last_email_status", None)
        if last_sent and last_status == "sent":
            st.markdown(f'''<div class="serial-connected">
                ✅ Last email sent at {last_sent}<br>
                <span style="font-size:0.72rem;opacity:0.8;">Next alert in 2 minutes</span>
            </div>''', unsafe_allow_html=True)
        elif last_status and "failed" in str(last_status):
            st.markdown(f'''<div class="serial-disconnected">
                ❌ {last_status}
            </div>''', unsafe_allow_html=True)
        else:
            st.markdown('''<div class="serial-connecting">
                📧 Email ready — waiting for CRITICAL alert
            </div>''', unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section">Options</div>', unsafe_allow_html=True)
    auto_log = st.checkbox("Auto-log readings", value=True)

    st.markdown("---")
    predict_btn = st.button("⚡  Predict Now", use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        if st.button("🗑  Clear", use_container_width=True):
            clear_log(); st.session_state.history = []
            st.session_state.soh_history = []; st.success("Cleared")
    with c2:
        log_data = load_log()
        if log_data:
            st.download_button("📥  Export", pd.DataFrame(log_data).to_csv(index=False),
                               "bms_log.csv", "text/csv", use_container_width=True)
    st.markdown("---")
    st.markdown("""<div style='font-family:DM Mono,monospace;font-size:0.62rem;color:#475569;line-height:2;'>
    Dataset &nbsp; NASA-style multi-cycle<br>
    Model &nbsp;&nbsp;&nbsp; RF + XGBoost<br>
    Features &nbsp; 11-dimensional<br>
    Version &nbsp;&nbsp; AI-BMS v3.0
    </div>""", unsafe_allow_html=True)


# ── Pack config ────────────────────────────────────────────────────────────────
pack_cfg   = PACK_CONFIGS[pack_choice]
n_series   = pack_cfg["series"]
n_parallel = pack_cfg["parallel"]
pack_v     = get_pack_voltage(3.7, n_series)   # use nominal cell voltage for pack display
pack_cap   = get_pack_capacity(capacity_ah, n_parallel)
vstats     = get_vehicle_stats(pack_choice)
vcolor     = get_vehicle_badge_color(pack_cfg["vehicle"])
is_live    = (data_source != "Manual Sliders")

live_badge = '<span class="live-pill"><span class="live-dot"></span> LIVE DATA</span>' if is_live else ""
badge_label = "LIVE" if is_live else "Last Updated"
time_now    = datetime.now().strftime("%H:%M:%S")
date_now    = datetime.now().strftime("%d %b %Y")

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown(
    "<div class='main-header'>"
    "<div>"
    "<div class='header-title'>&#128267; AI Battery Management System</div>"
    "<div class='header-sub'>SOC &middot; SOH &middot; RUL &middot; Pack Monitor &middot; 3D Visualizer &middot; Real-Time Streaming</div>"
    "<div style='display:flex;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-top:0.5rem;'>"
    f"<span class='status-pill'><span class='status-dot'></span> {pack_cfg['icon']} {pack_cfg['label']} &mdash; {pack_cfg['vehicle']}</span>"
    f"<span style='background:rgba(255,255,255,0.15);border:1px solid rgba(255,255,255,0.25);"
    f"border-radius:20px;padding:0.2rem 0.75rem;font-size:0.7rem;font-weight:600;color:#fff;'>"
    f"{vstats['pack_voltage_nominal']}V &middot; {vstats['capacity_kwh']} kWh &middot; {vstats['max_power_kw']} kW max</span>"
    f"{live_badge}"
    "</div>"
    "</div>"
    "<div class='header-badge'>"
    f"<div class='header-badge-label'>{badge_label}</div>"
    f"<div class='header-badge-value'>{time_now}</div>"
    f"<div style='font-family:DM Mono,monospace;font-size:0.65rem;color:rgba(255,255,255,0.45);margin-top:0.2rem;'>{date_now}</div>"
    "</div>"
    "</div>",
    unsafe_allow_html=True,
)

# ── Placeholders ───────────────────────────────────────────────────────────────
ph_alert   = st.empty()
ph_params  = st.empty()
ph_est     = st.empty()
ph_gauges  = st.empty()
ph_metrics = st.empty()
ph_rul     = st.empty()
ph_3d      = st.empty()
ph_pack    = st.empty()
ph_faults  = st.empty()
ph_esp32   = st.empty()
ph_range   = st.empty()
ph_thermal = st.empty()
ph_charts  = st.empty()
ph_summary = st.empty()


# ── Chart builders ─────────────────────────────────────────────────────────────
def make_gauge(title, value, max_val, color_stops, unit="%"):
    def to_rgba(h, a): return f"rgba({int(h[1:3],16)},{int(h[3:5],16)},{int(h[5:7],16)},{a})"
    pct = value / max_val
    bar_color = "#dc2626" if pct < 0.2 else ("#d97706" if pct < 0.5 else "#16a34a")
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={"suffix": unit, "font": {"size": 40, "color": "#0f172a", "family": "DM Mono"}, "valueformat": ".1f"},
        title={"text": f"<b>{title}</b>", "font": {"size": 12, "color": "#94a3b8", "family": "DM Sans"}},
        gauge={
            "axis": {"range": [0, max_val], "tickcolor": "#e2e8f0",
                     "tickfont": {"color": "#cbd5e1", "size": 10, "family": "DM Mono"}},
            "bar": {"color": bar_color, "thickness": 0.22},
            "bgcolor": "#f8fafc", "borderwidth": 1, "bordercolor": "#e2e8f0",
            "steps": [{"range": [s[0], e[0]], "color": to_rgba(s[1], 0.08)}
                      for s, e in zip(color_stops[:-1], color_stops[1:])],
            "threshold": {"line": {"color": bar_color, "width": 3}, "thickness": 0.80, "value": value},
        },
    ))
    fig.update_layout(height=240, margin=dict(l=28, r=28, t=48, b=12),
                      paper_bgcolor="#ffffff", font_color="#334155")
    return fig


def make_rul_gauge(rul_cycles, effective_life):
    pct = min(100, rul_cycles / max(effective_life, 1) * 100)
    color = "#16a34a" if pct > 50 else ("#d97706" if pct > 20 else "#dc2626")
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=rul_cycles,
        number={"suffix": " cycles", "font": {"size": 28, "color": "#0f172a", "family": "DM Mono"}},
        delta={"reference": effective_life, "valueformat": ".0f",
               "font": {"size": 12}, "relative": False},
        title={"text": "<b>Remaining Useful Life</b>",
               "font": {"size": 12, "color": "#94a3b8", "family": "DM Sans"}},
        gauge={
            "axis": {"range": [0, effective_life],
                     "tickfont": {"color": "#cbd5e1", "size": 9, "family": "DM Mono"}},
            "bar": {"color": color, "thickness": 0.22},
            "bgcolor": "#f8fafc", "borderwidth": 1, "bordercolor": "#e2e8f0",
            "steps": [
                {"range": [0, effective_life * 0.2],  "color": "rgba(220,38,38,0.08)"},
                {"range": [effective_life * 0.2, effective_life * 0.5],  "color": "rgba(217,119,6,0.06)"},
                {"range": [effective_life * 0.5, effective_life], "color": "rgba(22,163,74,0.06)"},
            ],
            "threshold": {"line": {"color": color, "width": 3}, "thickness": 0.80, "value": rul_cycles},
        },
    ))
    fig.update_layout(height=240, margin=dict(l=28, r=28, t=48, b=12),
                      paper_bgcolor="#ffffff", font_color="#334155")
    return fig


def make_3d_pack(cell_voltages, temperatures, n_series):
    """3D bar chart showing each cell's voltage and thermal state."""
    n = len(cell_voltages)
    colors = []
    for cv in cell_voltages:
        pct = (cv - 2.8) / (4.2 - 2.8)
        if pct < 0.2: colors.append("#dc2626")
        elif pct < 0.5: colors.append("#d97706")
        else: colors.append("#16a34a")

    # Temperature heat mapped to opacity / color shift
    temp_norm = [max(0.0, min(1.0, (t - 20) / 60)) for t in temperatures]

    fig = go.Figure()
    for idx in range(n):
        fig.add_trace(go.Bar(
            x=[f"Cell {idx+1}"],
            y=[cell_voltages[idx]],
            name=f"Cell {idx+1}",
            marker=dict(
                color=colors[idx],
                opacity=max(0.0, min(1.0, 0.7 + 0.3 * (1 - temp_norm[idx]))),
                line=dict(color="white", width=1)
            ),
            text=f"{cell_voltages[idx]:.3f}V",
            textposition="outside",
            textfont=dict(family="DM Mono", size=10),
        ))

    fig.update_layout(
        title=dict(text=f"Cell Voltage Distribution — {pack_cfg['label']} Pack",
                   font=dict(family="DM Sans", size=13, color="#334155")),
        showlegend=False,
        paper_bgcolor="#ffffff", plot_bgcolor="#f8fafc",
        height=280,
        margin=dict(l=40, r=20, t=50, b=40),
        yaxis=dict(title="Voltage (V)", range=[2.4, 4.6],
                   gridcolor="#f1f5f9", tickfont=dict(family="DM Mono", size=10)),
        xaxis=dict(tickfont=dict(family="DM Mono", size=10)),
        font=dict(color="#64748b"),
        bargap=0.3,
    )

    # Add safe zone band
    fig.add_hrect(y0=3.0, y1=4.15, fillcolor="rgba(22,163,74,0.05)",
                  line_width=0, annotation_text="Safe Zone",
                  annotation_font=dict(size=9, color="#16a34a"))
    fig.add_hline(y=3.0, line_dash="dot", line_color="#d97706", line_width=1)
    fig.add_hline(y=4.15, line_dash="dot", line_color="#d97706", line_width=1)

    return fig


def make_soh_trend_chart(soh_history):
    """SoH trend over readings with RUL forecast line."""
    if len(soh_history) < 3:
        return None
    from rul import rul_trend
    trend = rul_trend(soh_history, n_forecast=15)

    fig = go.Figure()
    x_hist = list(range(len(soh_history)))
    fig.add_trace(go.Scatter(
        x=x_hist, y=soh_history,
        mode="lines+markers",
        line=dict(color="#7c3aed", width=2.5),
        marker=dict(size=5, color="#7c3aed"),
        name="SoH History",
        fill="tozeroy", fillcolor="rgba(124,58,237,0.05)",
    ))

    if trend["forecast"]:
        x_future = [len(soh_history) + i for i in range(len(trend["forecast"]))]
        fig.add_trace(go.Scatter(
            x=x_future, y=trend["forecast"],
            mode="lines",
            line=dict(color="#dc2626", width=2, dash="dash"),
            name="Forecast",
        ))
        fig.add_hline(y=0.80, line_dash="dot", line_color="#dc2626",
                      annotation_text="End of Life (80%)",
                      annotation_font=dict(size=9, color="#dc2626"))

    fig.update_layout(
        title=dict(text="SoH Trend & RUL Forecast",
                   font=dict(family="DM Sans", size=12, color="#334155")),
        paper_bgcolor="#ffffff", plot_bgcolor="#f8fafc",
        height=240,
        margin=dict(l=48, r=20, t=36, b=36),
        xaxis=dict(title="Reading #", showgrid=False,
                   tickfont=dict(family="DM Mono", size=10, color="#94a3b8")),
        yaxis=dict(title="SoH", range=[0.55, 1.05], showgrid=True,
                   gridcolor="#f1f5f9",
                   tickfont=dict(family="DM Mono", size=10, color="#94a3b8")),
        legend=dict(bgcolor="rgba(255,255,255,0.8)", bordercolor="#e2e8f0",
                    borderwidth=1, font=dict(family="DM Mono", size=10)),
    )
    return fig


# ── Main prediction + render ───────────────────────────────────────────────────
def run_prediction(v, i, t):
    soc        = predict_soc_percent(model, scaler, v, i, t)
    soh        = predict_soh_percent(soh_model, scaler, v, i, t)
    severity, alert_msg = safety_check(v, i, t)
    all_alerts = get_all_alerts(v, i, t)
    faults     = detect_faults(v, i, t, soc)
    s_status   = soc_status(soc)
    h_status   = soh_status(soh)

    est        = estimate_remaining_time(soc, i, pack_cap)
    power_w    = estimate_power(v * n_series, i)
    energy_wh  = energy_remaining_wh(soc, v * n_series, pack_cap)

    cell_voltages = simulate_cell_voltages(pack_v, n_series, soc)
    cell_temps    = [t + np.random.normal(0, 1.5) for _ in cell_voltages]
    p_stats       = pack_stats(cell_voltages)

    rul_data   = estimate_rul(soh, avg_temperature=t, avg_current_rate=abs(i)/3.0,
                              depth_of_discharge=dod_pct/100, cycles_done=cycles_done)

    st.session_state.soh_history.append(round(soh / 100, 4))
    if len(st.session_state.soh_history) > 80:
        st.session_state.soh_history = st.session_state.soh_history[-80:]

    if auto_log:
        log_reading(v, i, t, soc, soh, faults, severity)

    st.session_state.history.append({
        "time": datetime.now().strftime("%H:%M:%S"),
        "voltage": v, "current": i, "temperature": t,
        "soc": round(soc, 2), "soh": round(soh, 2),
    })
    if len(st.session_state.history) > 120:
        st.session_state.history = st.session_state.history[-120:]

    # Sound
    if sound_alerts and severity != st.session_state.last_severity:
        if severity == "CRITICAL":
            st.components.v1.html(SOUND_CRITICAL_JS, height=0)
        elif severity == "WARNING":
            st.components.v1.html(SOUND_WARNING_JS, height=0)
        st.session_state.last_severity = severity

    # Email
    if email_alerts and email_to and email_from and email_pass:
        if severity == "CRITICAL":
            body = build_alert_body(v, i, t, soc, soh, faults, severity)
            ok, msg = send_email_alert(
                alert_msg or "Critical threshold crossed", body,
                sender=email_from, password=email_pass, receiver=email_to
            )
            if ok:
                st.toast(f"✅ Alert email sent to {email_to}", icon="✅")
                st.session_state["last_email_sent"] = datetime.now().strftime("%H:%M:%S")
                st.session_state["last_email_status"] = "sent"
            else:
                # Only show error toast if not a cooldown message
                if "cooldown" not in msg.lower():
                    st.toast(f"❌ Email failed: {msg}", icon="❌")
                    st.session_state["last_email_status"] = f"failed: {msg}"
        elif severity != "CRITICAL" and st.session_state.get("last_email_status") == "sent":
            pass  # already sent, waiting for next critical

    # ── Alert banner ───────────────────────────────────────────────────────
    with ph_alert.container():
        if severity == "CRITICAL":
            st.markdown(f'<div class="alert-critical">🚨 <strong>CRITICAL</strong> — {alert_msg}</div>', unsafe_allow_html=True)
        elif severity == "WARNING":
            st.markdown(f'<div class="alert-warning">⚠️ <strong>WARNING</strong> — {alert_msg}</div>', unsafe_allow_html=True)
        elif severity == "ADVISORY":
            st.markdown(f'<div class="alert-advisory">ℹ️ <strong>ADVISORY</strong> — {alert_msg}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="alert-ok">✅ <strong>All Systems Normal</strong> — {s_status}</div>', unsafe_allow_html=True)

    # ── Parameter bars ──────────────────────────────────────────────────────
    with ph_params.container():
        st.markdown('<div class="section-header">Parameter Status</div>', unsafe_allow_html=True)
        p1, p2, p3 = st.columns(3)
        v_pct = (v-2.5)/(4.5-2.5); v_col = "#16a34a" if 3.0<=v<=4.15 else ("#d97706" if (2.8<=v<3.0 or 4.15<v<=4.25) else "#dc2626")
        i_pct = abs(i)/6.0;         i_col = "#16a34a" if abs(i)<3.0 else ("#d97706" if abs(i)<4.5 else "#dc2626")
        t_pct = (t+10)/90;          t_col = "#16a34a" if t<50 else ("#d97706" if t<60 else "#dc2626")
        with p1:
            st.markdown(f"""<div class="param-bar-wrap"><div class="param-bar-label"><span>⚡ Voltage</span>
              <span class="param-bar-value" style="color:{v_col}">{v:.2f} V</span></div>
              <div style="font-size:0.68rem;color:{v_col};margin-bottom:0.3rem;">Safe: 2.5–4.5V · Optimal: 3.0–4.15V</div>
              <div class="param-bar-track"><div class="param-bar-fill" style="width:{min(v_pct*100,100):.1f}%;background:{v_col};"></div></div></div>""", unsafe_allow_html=True)
        with p2:
            st.markdown(f"""<div class="param-bar-wrap"><div class="param-bar-label"><span>🔌 Current</span>
              <span class="param-bar-value" style="color:{i_col}">{i:+.2f} A</span></div>
              <div style="font-size:0.68rem;color:{i_col};margin-bottom:0.3rem;">Safe: ±6.0A · Optimal: ±3.0A</div>
              <div class="param-bar-track"><div class="param-bar-fill" style="width:{min(i_pct*100,100):.1f}%;background:{i_col};"></div></div></div>""", unsafe_allow_html=True)
        with p3:
            st.markdown(f"""<div class="param-bar-wrap"><div class="param-bar-label"><span>🌡️ Temperature</span>
              <span class="param-bar-value" style="color:{t_col}">{t:.1f} °C</span></div>
              <div style="font-size:0.68rem;color:{t_col};margin-bottom:0.3rem;">Safe: -10–80°C · Warning: &gt;50°C</div>
              <div class="param-bar-track"><div class="param-bar-fill" style="width:{min(t_pct*100,100):.1f}%;background:{t_col};"></div></div></div>""", unsafe_allow_html=True)
        if all_alerts:
            icons = {"CRITICAL":"🚨","WARNING":"⚠️","ADVISORY":"ℹ️"}
            css_m = {"CRITICAL":"alert-row-critical","WARNING":"alert-row-warning","ADVISORY":"alert-row-advisory"}
            for sev, msg in all_alerts:
                st.markdown(f'<div class="{css_m[sev]}">{icons[sev]} <strong>{sev}</strong> — {msg}</div>', unsafe_allow_html=True)

    # ── Estimator cards ─────────────────────────────────────────────────────
    with ph_est.container():
        st.markdown('<div class="section-header">⏱️ Battery Estimator</div>', unsafe_allow_html=True)
        e1, e2, e3, e4 = st.columns(4)
        s_icon = {"discharging":"🔋","charging":"⚡","idle":"💤"}.get(est["status"],"🔋")
        s_col  = {"discharging":"#2563eb","charging":"#16a34a","idle":"#64748b"}.get(est["status"],"#334155")
        with e1:
            st.markdown(f"""<div class="info-card"><div class="info-card-title">Time Remaining</div>
              <div class="info-card-icon">{s_icon}</div>
              <div class="info-card-value" style="color:{s_col};font-size:1.1rem;">{est['time_str']}</div>
              <div class="info-card-sub">{est['status'].title()}</div></div>""", unsafe_allow_html=True)
        with e2:
            st.markdown(f"""<div class="info-card"><div class="info-card-title">Charge to Full</div>
              <div class="info-card-icon">🔌</div>
              <div class="info-card-value" style="font-size:1.1rem;">{est['charge_time_str']}</div>
              <div class="info-card-sub">At {abs(i):.2f}A rate</div></div>""", unsafe_allow_html=True)
        with e3:
            st.markdown(f"""<div class="info-card"><div class="info-card-title">Power Draw</div>
              <div class="info-card-icon">⚡</div>
              <div class="info-card-value">{abs(power_w):.1f}<span style="font-size:0.8rem;color:#94a3b8"> W</span></div>
              <div class="info-card-sub">{'Discharging' if power_w>0 else 'Charging' if power_w<0 else 'Idle'}</div></div>""", unsafe_allow_html=True)
        with e4:
            st.markdown(f"""<div class="info-card"><div class="info-card-title">Energy Remaining</div>
              <div class="info-card-icon">🔆</div>
              <div class="info-card-value">{energy_wh:.1f}<span style="font-size:0.8rem;color:#94a3b8"> Wh</span></div>
              <div class="info-card-sub">{est['remaining_ah']:.2f} of {pack_cap:.1f} Ah</div></div>""", unsafe_allow_html=True)

    # ── Gauges ─────────────────────────────────────────────────────────────
    with ph_gauges.container():
        st.markdown('<div class="section-header">Live Readings</div>', unsafe_allow_html=True)
        g1, g2, g3 = st.columns(3)
        soc_c = [(0,"#dc2626"),(20,"#d97706"),(50,"#eab308"),(100,"#16a34a")]
        soh_c = [(0,"#dc2626"),(60,"#d97706"),(80,"#eab308"),(100,"#16a34a")]
        v_c   = [(2.5,"#dc2626"),(3.0,"#d97706"),(4.15,"#16a34a"),(4.5,"#dc2626")]
        for col, title, val, mx, cs, unit in [
            (g1,"State of Charge",soc,100,soc_c,"%"),
            (g2,"State of Health",soh,100,soh_c,"%"),
            (g3,"Terminal Voltage",v,4.5,v_c," V"),
        ]:
            with col:
                st.markdown('<div class="gauge-card">', unsafe_allow_html=True)
                st.plotly_chart(make_gauge(title,val,mx,cs,unit), use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

    # ── Metric cards ────────────────────────────────────────────────────────
    with ph_metrics.container():
        m1, m2, m3, m4 = st.columns(4)
        for col, label, val, unit, icon in [
            (m1,"SOC Status",s_status,"","🔋"),
            (m2,"SOH Status",h_status,"","❤️"),
            (m3,"Current",f"{i:+.2f}"," A","⚡"),
            (m4,"Temperature",f"{t:.1f}"," °C","🌡️"),
        ]:
            with col:
                st.markdown(f"""<div class="metric-card"><div class="metric-card-top">
                  <div class="metric-label">{label}</div><div class="metric-icon">{icon}</div></div>
                  <div class="metric-value">{val}<span class="metric-unit">{unit}</span></div></div>""",
                  unsafe_allow_html=True)

    # ── RUL gauge + SoH trend ───────────────────────────────────────────────
    with ph_rul.container():
        st.markdown('<div class="section-header">🔮 Remaining Useful Life (RUL)</div>', unsafe_allow_html=True)
        r1, r2, r3 = st.columns([1, 1, 1])
        with r1:
            st.markdown('<div class="gauge-card">', unsafe_allow_html=True)
            st.plotly_chart(make_rul_gauge(rul_data["rul_cycles"], rul_data["effective_life"]),
                            use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
        with r2:
            trend_fig = make_soh_trend_chart(st.session_state.soh_history)
            if trend_fig:
                st.markdown('<div class="gauge-card">', unsafe_allow_html=True)
                st.plotly_chart(trend_fig, use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)
        with r3:
            st.markdown(f"""<div class="info-card" style="height:100%;">
              <div class="info-card-title">RUL Summary</div>
              <div style="font-family:DM Mono,monospace;font-size:0.78rem;line-height:2.2;color:#334155;">
                <span style="color:#94a3b8;">Cycles left</span><br>
                <span style="font-size:1.4rem;font-weight:600;color:{rul_data['health_color']};">{rul_data['rul_cycles']:,}</span><br>
                <span style="color:#94a3b8;">Est. time</span><br>
                <span style="font-weight:600;">{rul_data['rul_time_str']}</span><br>
                <span style="color:#94a3b8;">Health stage</span><br>
                <span style="font-weight:600;color:{rul_data['health_color']};">{rul_data['health_stage']}</span><br>
                <span style="color:#94a3b8;">Life used</span><br>
                <span style="font-weight:600;">{rul_data['pct_life_used']:.1f}%</span>
                &nbsp;<span style="color:#94a3b8;">/ left</span>
                <span style="font-weight:600;color:#16a34a;">{rul_data['pct_life_left']:.1f}%</span>
              </div>
            </div>""", unsafe_allow_html=True)

    # ── 3D Pack visualizer ──────────────────────────────────────────────────
    with ph_3d.container():
        st.markdown('<div class="section-header">📊 3D Cell Voltage Visualizer</div>', unsafe_allow_html=True)
        fig_3d = make_3d_pack(cell_voltages, cell_temps, n_series)
        st.plotly_chart(fig_3d, use_container_width=True)

    # ── Pack monitor ────────────────────────────────────────────────────────
    with ph_pack.container():
        st.markdown(f'<div class="section-header">🔲 Pack Monitor — {pack_cfg["label"]} · {p_stats["pack_voltage"]:.2f}V</div>', unsafe_allow_html=True)
        chips_html = '<div style="display:flex;flex-wrap:wrap;gap:0.3rem;margin-bottom:1rem;">'
        for idx, cv in enumerate(cell_voltages):
            st_txt, st_col = cell_status(cv)
            chips_html += f"""<div class="cell-chip" style="border-color:{st_col}33;">
              <div class="cell-chip-label">Cell {idx+1}</div>
              <div class="cell-chip-v" style="color:{st_col}">{cv:.3f}V</div>
              <div class="cell-chip-status" style="color:{st_col}">{st_txt}</div></div>"""
        chips_html += '</div>'
        st.markdown(chips_html, unsafe_allow_html=True)
        pc1, pc2, pc3, pc4 = st.columns(4)
        with pc1:
            st.markdown(f"""<div class="info-card"><div class="info-card-title">Cell Imbalance</div>
              <div class="info-card-value" style="color:{p_stats['imbalance_color']};font-size:1.1rem;">{p_stats['delta_mv']} mV</div>
              <div class="info-card-sub">{p_stats['imbalance_status']}</div></div>""", unsafe_allow_html=True)
        with pc2:
            st.markdown(f"""<div class="info-card"><div class="info-card-title">Min Cell Voltage</div>
              <div class="info-card-value">{p_stats['min_v']:.3f}<span style="font-size:0.8rem;color:#94a3b8"> V</span></div>
              <div class="info-card-sub">Cell #{p_stats['weak_cell_idx']} (weakest)</div></div>""", unsafe_allow_html=True)
        with pc3:
            st.markdown(f"""<div class="info-card"><div class="info-card-title">Max Cell Voltage</div>
              <div class="info-card-value">{p_stats['max_v']:.3f}<span style="font-size:0.8rem;color:#94a3b8"> V</span></div>
              <div class="info-card-sub">Highest in pack</div></div>""", unsafe_allow_html=True)
        with pc4:
            st.markdown(f"""<div class="info-card"><div class="info-card-title">Weakest Cell SoC</div>
              <div class="info-card-value">{p_stats['weak_cell_soc']:.1f}<span style="font-size:0.8rem;color:#94a3b8"> %</span></div>
              <div class="info-card-sub">Limits pack capacity</div></div>""", unsafe_allow_html=True)

    # ── Faults ──────────────────────────────────────────────────────────────
    with ph_faults.container():
        if faults:
            st.markdown('<div class="section-header">⚡ Fault Detection</div>', unsafe_allow_html=True)
            for f in faults:
                st.markdown(f'<div class="fault-item">🔴 {f}</div>', unsafe_allow_html=True)

    # ── ESP32 Sensor Panel ──────────────────────────────────────────────────
    with ph_esp32.container():
        latest  = get_latest()
        gas_ppm = latest.get("gas_ppm", 0)
        pir_on  = latest.get("pir", False)
        relay1  = latest.get("relay1", False)
        relay2  = latest.get("relay2", False)

        if gas_ppm >= 600:   gas_col="#dc2626"; gas_label="CRITICAL — Fumes Detected!"
        elif gas_ppm >= 300: gas_col="#d97706"; gas_label="WARNING — Elevated Gas"
        else:                gas_col="#16a34a"; gas_label="Normal — Air Clean"
        gas_pct = min(100, gas_ppm / 10)

        st.markdown('<div class="section-header">🔌 ESP32 Live Sensors</div>', unsafe_allow_html=True)
        s1, s2, s3, s4 = st.columns(4)
        with s1:
            st.markdown(f"""<div class="info-card">
              <div class="info-card-title">MQ-135 Gas / Fumes</div>
              <div class="info-card-icon">💨</div>
              <div class="info-card-value" style="color:{gas_col};font-size:1.3rem;">{gas_ppm}
                <span style="font-size:0.75rem;color:#94a3b8;">ppm</span></div>
              <div class="info-card-sub" style="color:{gas_col};">{gas_label}</div>
              <div class="param-bar-track" style="margin-top:0.5rem;">
                <div class="param-bar-fill" style="width:{gas_pct:.0f}%;background:{gas_col};"></div>
              </div></div>""", unsafe_allow_html=True)
        with s2:
            pc = "#dc2626" if pir_on else "#16a34a"
            st.markdown(f"""<div class="info-card" style="border-color:{pc}33;">
              <div class="info-card-title">PIR Motion / Safety</div>
              <div class="info-card-icon">{"🚶" if pir_on else "✅"}</div>
              <div class="info-card-value" style="color:{pc};font-size:1.1rem;">
                {"DETECTED" if pir_on else "CLEAR"}</div>
              <div class="info-card-sub" style="color:{pc};">
                {"Human nearby — caution!" if pir_on else "Area safe — no presence"}</div>
            </div>""", unsafe_allow_html=True)
        with s3:
            rc = "#dc2626" if relay1 else "#16a34a"
            st.markdown(f"""<div class="info-card" style="border-color:{rc}33;">
              <div class="info-card-title">Relay CH1 — Disconnect</div>
              <div class="info-card-icon">{"⚡" if relay1 else "🔒"}</div>
              <div class="info-card-value" style="color:{rc};font-size:1.1rem;">
                {"TRIPPED" if relay1 else "NORMAL"}</div>
              <div class="info-card-sub" style="color:{rc};">
                {"Battery DISCONNECTED!" if relay1 else "Battery connected OK"}</div>
            </div>""", unsafe_allow_html=True)
        with s4:
            r2c = "#d97706" if relay2 else "#16a34a"
            st.markdown(f"""<div class="info-card" style="border-color:{r2c}33;">
              <div class="info-card-title">Relay CH2 — Alert</div>
              <div class="info-card-icon">{"🚨" if relay2 else "🟢"}</div>
              <div class="info-card-value" style="color:{r2c};font-size:1.1rem;">
                {"ACTIVE" if relay2 else "STANDBY"}</div>
              <div class="info-card-sub" style="color:{r2c};">
                {"Alert triggered!" if relay2 else "No alert — normal"}</div>
            </div>""", unsafe_allow_html=True)

        # Combined warnings
        if gas_ppm >= 300 and pir_on:
            st.markdown('<div class="alert-critical">🚨 <strong>DANGER</strong> — Elevated gas AND human nearby! Evacuate and check battery immediately.</div>', unsafe_allow_html=True)
        elif relay1:
            st.markdown('<div class="alert-critical">⚡ <strong>RELAY TRIPPED</strong> — Battery auto-disconnected due to critical fault.</div>', unsafe_allow_html=True)
        elif gas_ppm >= 300:
            st.markdown('<div class="alert-warning">💨 <strong>GAS WARNING</strong> — Elevated fumes detected. Improve battery ventilation.</div>', unsafe_allow_html=True)

    # ── Drive Range Estimator ────────────────────────────────────────────────
    with ph_range.container():
        st.markdown('<div class="section-header">🚗 AI Drive Range Estimator</div>', unsafe_allow_html=True)
        rng = estimate_range(
            soc_percent=soc, temperature_c=t,
            pack_kwh=vstats["capacity_kwh"],
            vehicle_type=pack_cfg["vehicle"],
            drive_mode=drive_mode,
            current_a=abs(i),
            pack_nominal_voltage=vstats["pack_voltage_nominal"],
            soh_percent=soh,
        )
        r1, r2, r3, r4 = st.columns(4)
        rng_col = "#16a34a" if rng["range_km"] > 100 else ("#d97706" if rng["range_km"] > 40 else "#dc2626")
        with r1:
            st.markdown(f"""<div class="info-card">
              <div class="info-card-title">Estimated Range</div>
              <div class="info-card-icon">🗺️</div>
              <div class="info-card-value" style="color:{rng_col};font-size:1.6rem;">{rng['range_km']}
                <span style="font-size:0.8rem;color:#94a3b8;">km</span></div>
              <div class="info-card-sub">{drive_mode.title()} driving mode</div>
            </div>""", unsafe_allow_html=True)
        with r2:
            st.markdown(f"""<div class="info-card">
              <div class="info-card-title">Best / Worst Case</div>
              <div class="info-card-icon">📊</div>
              <div class="info-card-value" style="font-size:1rem;">
                <span style="color:#16a34a;">{rng['range_best_km']} km</span>
                <span style="color:#94a3b8;font-size:0.75rem;"> best</span><br>
                <span style="color:#dc2626;">{rng['range_worst_km']} km</span>
                <span style="color:#94a3b8;font-size:0.75rem;"> worst</span>
              </div>
              <div class="info-card-sub">{rng['usable_kwh']} kWh usable</div>
            </div>""", unsafe_allow_html=True)
        with r3:
            st.markdown(f"""<div class="info-card">
              <div class="info-card-title">Travel Time</div>
              <div class="info-card-icon">⏱️</div>
              <div class="info-card-value" style="font-size:0.95rem;">
                🏙️ {rng['time_city']}<br>
                🛣️ {rng['time_highway']}
              </div>
              <div class="info-card-sub">City / Highway estimate</div>
            </div>""", unsafe_allow_html=True)
        with r4:
            st.markdown(f"""<div class="info-card">
              <div class="info-card-title">Charge Advice</div>
              <div class="info-card-icon">🔌</div>
              <div class="info-card-value" style="font-size:0.82rem;color:#334155;line-height:1.5;">
                {rng['charge_rec']}</div>
              <div class="info-card-sub">{rng['wh_per_km']:.0f} Wh/km consumption</div>
            </div>""", unsafe_allow_html=True)

        # Range warnings
        for w in rng["warnings"]:
            st.markdown(f'<div class="alert-warning">⚠️ {w}</div>', unsafe_allow_html=True)

        # Range by speed chart
        speed_data = range_by_speed(soc, t, vstats["capacity_kwh"],
                                    pack_cfg["vehicle"], soh)
        import plotly.graph_objects as go
        fig_range = go.Figure()
        fig_range.add_trace(go.Bar(
            x=[f"{d['speed_kmh']} km/h" for d in speed_data],
            y=[d["range_km"] for d in speed_data],
            marker=dict(
                color=[d["range_km"] for d in speed_data],
                colorscale=[[0,"#dc2626"],[0.4,"#d97706"],[1,"#16a34a"]],
                showscale=False,
            ),
            text=[f"{d['range_km']:.0f} km" for d in speed_data],
            textposition="outside",
            textfont=dict(family="DM Mono", size=10),
        ))
        fig_range.update_layout(
            title=dict(text="Range vs Speed Profile",
                       font=dict(family="DM Sans", size=12, color="#334155")),
            paper_bgcolor="#ffffff", plot_bgcolor="#f8fafc",
            height=220, margin=dict(l=30, r=20, t=40, b=30),
            xaxis=dict(tickfont=dict(family="DM Mono", size=10)),
            yaxis=dict(title="km", gridcolor="#f1f5f9",
                       tickfont=dict(family="DM Mono", size=10)),
            showlegend=False,
        )
        st.plotly_chart(fig_range, use_container_width=True)

    # ── Thermal Management System ─────────────────────────────────────────────
    with ph_thermal.container():
        st.markdown('<div class="section-header">🌡️ AI Thermal Management System</div>', unsafe_allow_html=True)

        # Update thermal tracker
        tracker = st.session_state.thermal_tracker
        tracker.add(t)
        temp_rate  = tracker.rate_per_minute()
        zone       = classify_thermal_zone(t)
        risk       = thermal_runaway_risk(t, temp_rate, abs(i), soc, soh, 0)
        ttc        = time_to_critical(t, temp_rate)
        actions    = cooling_recommendation(t, temp_rate, risk["score"], pack_cfg["vehicle"])

        tm1, tm2, tm3, tm4 = st.columns(4)
        with tm1:
            st.markdown(f"""<div class="info-card" style="border-color:{zone['color']}44;">
              <div class="info-card-title">Thermal Zone</div>
              <div class="info-card-icon">🌡️</div>
              <div class="info-card-value" style="color:{zone['color']};font-size:1rem;">
                {zone['zone'].replace('_',' ')}</div>
              <div class="info-card-sub">{zone['description']}</div>
            </div>""", unsafe_allow_html=True)
        with tm2:
            risk_col = risk["color"]
            st.markdown(f"""<div class="info-card" style="border-color:{risk_col}44;">
              <div class="info-card-title">Runaway Risk Score</div>
              <div class="info-card-icon">⚠️</div>
              <div class="info-card-value" style="color:{risk_col};font-size:1.6rem;">
                {risk['score']}<span style="font-size:0.75rem;color:#94a3b8;">/100</span></div>
              <div class="info-card-sub" style="color:{risk_col};">{risk['level']}</div>
            </div>""", unsafe_allow_html=True)
        with tm3:
            rate_col = "#dc2626" if abs(temp_rate) > 2 else ("#d97706" if abs(temp_rate) > 0.5 else "#16a34a")
            st.markdown(f"""<div class="info-card" style="border-color:{rate_col}44;">
              <div class="info-card-title">Temp Rate of Change</div>
              <div class="info-card-icon">📈</div>
              <div class="info-card-value" style="color:{rate_col};">
                {temp_rate:+.2f}<span style="font-size:0.75rem;color:#94a3b8;"> °C/min</span></div>
              <div class="info-card-sub">
                {"Rising fast!" if temp_rate > 1 else "Cooling" if temp_rate < -0.5 else "Stable"}</div>
            </div>""", unsafe_allow_html=True)
        with tm4:
            ttc_col = "#dc2626" if ttc["urgent"] else "#16a34a"
            st.markdown(f"""<div class="info-card" style="border-color:{ttc_col}44;">
              <div class="info-card-title">Time to Critical (60°C)</div>
              <div class="info-card-icon">⏳</div>
              <div class="info-card-value" style="color:{ttc_col};font-size:0.95rem;">
                {ttc['label']}</div>
              <div class="info-card-sub">Critical threshold: 60°C</div>
            </div>""", unsafe_allow_html=True)

        # Risk gauge
        import plotly.graph_objects as go
        fig_risk = go.Figure(go.Indicator(
            mode="gauge+number",
            value=risk["score"],
            number={"suffix": "/100", "font": {"size": 32, "color": "#0f172a", "family": "DM Mono"}},
            title={"text": "<b>Thermal Runaway Risk</b>",
                   "font": {"size": 11, "color": "#94a3b8", "family": "DM Sans"}},
            gauge={
                "axis": {"range": [0, 100], "tickfont": {"size": 9, "family": "DM Mono", "color": "#cbd5e1"}},
                "bar": {"color": risk["color"], "thickness": 0.22},
                "bgcolor": "#f8fafc", "borderwidth": 1, "bordercolor": "#e2e8f0",
                "steps": [
                    {"range": [0, 15],  "color": "rgba(22,163,74,0.08)"},
                    {"range": [15, 35], "color": "rgba(101,163,13,0.06)"},
                    {"range": [35, 55], "color": "rgba(217,119,6,0.07)"},
                    {"range": [55, 75], "color": "rgba(220,38,38,0.08)"},
                    {"range": [75, 100],"color": "rgba(127,29,29,0.10)"},
                ],
                "threshold": {"line": {"color": risk["color"], "width": 3},
                              "thickness": 0.80, "value": risk["score"]},
            },
        ))
        fig_risk.update_layout(height=220, margin=dict(l=28,r=28,t=40,b=12),
                               paper_bgcolor="#ffffff", font_color="#334155")

        # Thermal history chart
        temp_hist = tracker.get_history()
        fig_temp = go.Figure()
        if len(temp_hist) >= 2:
            fig_temp.add_trace(go.Scatter(
                y=temp_hist, mode="lines+markers",
                line=dict(color="#dc2626", width=2.5),
                marker=dict(size=4),
                fill="tozeroy", fillcolor="rgba(220,38,38,0.05)",
                name="Temperature",
            ))
            fig_temp.add_hline(y=45, line_dash="dot", line_color="#d97706",
                               annotation_text="Warning (45°C)",
                               annotation_font=dict(size=9, color="#d97706"))
            fig_temp.add_hline(y=60, line_dash="dot", line_color="#dc2626",
                               annotation_text="Critical (60°C)",
                               annotation_font=dict(size=9, color="#dc2626"))
        fig_temp.update_layout(
            title=dict(text="Temperature History",
                       font=dict(family="DM Sans", size=11, color="#334155")),
            paper_bgcolor="#ffffff", plot_bgcolor="#f8fafc",
            height=220, margin=dict(l=48,r=20,t=36,b=24),
            showlegend=False,
            yaxis=dict(title="°C", gridcolor="#f1f5f9",
                       tickfont=dict(family="DM Mono", size=9)),
            xaxis=dict(showgrid=False,
                       tickfont=dict(family="DM Mono", size=9)),
        )

        tc1, tc2 = st.columns([1, 2])
        with tc1:
            st.markdown('<div class="gauge-card">', unsafe_allow_html=True)
            st.plotly_chart(fig_risk, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
        with tc2:
            st.markdown('<div class="gauge-card">', unsafe_allow_html=True)
            st.plotly_chart(fig_temp, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        # Cooling recommendations
        st.markdown('<div style="margin-top:0.6rem;">', unsafe_allow_html=True)
        for action in actions:
            if "STOP" in action or "Emergency" in action or "RUNAWAY" in action:
                st.markdown(f'<div class="alert-critical">🚨 {action}</div>', unsafe_allow_html=True)
            elif "⚠️" in action or "Warning" in action or "Reduce" in action:
                st.markdown(f'<div class="alert-warning">{action}</div>', unsafe_allow_html=True)
            elif "✅" in action:
                st.markdown(f'<div class="alert-ok">{action}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="alert-advisory">{action}</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # Risk factors
        if risk["contributing_factors"] and risk["contributing_factors"] != ["No significant risk factors"]:
            st.markdown('<div style="margin-top:0.4rem;">', unsafe_allow_html=True)
            for f in risk["contributing_factors"]:
                st.markdown(f'<div class="alert-row-warning">⚡ Risk factor: {f}</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

    # ── Charts ──────────────────────────────────────────────────────────────
    with ph_charts.container():
        if len(st.session_state.history) >= 2:
            st.markdown('<div class="section-header">📈 Session Telemetry</div>', unsafe_allow_html=True)
            df_h = pd.DataFrame(st.session_state.history)
            base = dict(paper_bgcolor="#ffffff", plot_bgcolor="#f8fafc", font_color="#94a3b8",
                        height=240, margin=dict(l=48,r=20,t=36,b=36),
                        xaxis=dict(showgrid=False, tickfont=dict(family="DM Mono",size=10,color="#94a3b8"), linecolor="#e2e8f0"),
                        yaxis=dict(showgrid=True, gridcolor="#f1f5f9", tickfont=dict(family="DM Mono",size=10,color="#94a3b8"), linecolor="#e2e8f0"),
                        legend=dict(bgcolor="rgba(255,255,255,0.8)", bordercolor="#e2e8f0", borderwidth=1,
                                    font=dict(family="DM Mono",size=10,color="#64748b")))
            c1, c2 = st.columns(2)
            with c1:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=df_h["time"],y=df_h["soc"],fill="tozeroy",
                    line=dict(color="#2563eb",width=2.5),fillcolor="rgba(37,99,235,0.07)",name="SoC %"))
                fig.add_trace(go.Scatter(x=df_h["time"],y=df_h["soh"],
                    line=dict(color="#16a34a",width=2,dash="dot"),name="SoH %"))
                fig.update_layout(title=dict(text="SoC & SoH",font=dict(family="DM Sans",size=12,color="#334155")),**base)
                st.plotly_chart(fig, use_container_width=True)
            with c2:
                fig2 = go.Figure()
                fig2.add_trace(go.Scatter(x=df_h["time"],y=df_h["voltage"],
                    line=dict(color="#d97706",width=2.5),name="Voltage (V)"))
                fig2.add_trace(go.Scatter(x=df_h["time"],y=df_h["temperature"],
                    line=dict(color="#dc2626",width=2,dash="dot"),name="Temp (°C)",yaxis="y2"))
                fig2.update_layout(title=dict(text="Voltage & Temperature",font=dict(family="DM Sans",size=12,color="#334155")),
                    yaxis2=dict(overlaying="y",side="right",showgrid=False,
                                tickfont=dict(family="DM Mono",size=10,color="#94a3b8")),**base)
                st.plotly_chart(fig2, use_container_width=True)

    # ── Summary ─────────────────────────────────────────────────────────────
    with ph_summary.container():
        full_log = load_log()
        if full_log:
            summary = session_summary(full_log)
            st.markdown('<div class="section-header">📋 Session Summary</div>', unsafe_allow_html=True)
            sc1,sc2,sc3,sc4,sc5 = st.columns(5)
            sc1.metric("Total Readings", summary.get("readings",0))
            sc2.metric("Avg SoC",        f"{summary.get('avg_soc','—')}%")
            sc3.metric("Avg SoH",        f"{summary.get('avg_soh','—')}%")
            sc4.metric("Fault Events",   summary.get("fault_events",0))
            sc5.metric("Charge Cycles",  summary.get("charge_cycles",0))


# ── Trigger logic ──────────────────────────────────────────────────────────────
if predict_btn:
    # Always safe to call — values guaranteed not None by safety net above
    run_prediction(voltage, current, temperature)

elif data_source == "Arduino/ESP32 Serial":
    latest = get_latest()
    if latest.get("connected") and latest.get("voltage") is not None:
        v_live = float(latest["voltage"]     or 3.78)
        i_live = float(latest["current"]     or 0.68)
        t_live = float(latest["temperature"] or 25.0)
        run_prediction(v_live, i_live, t_live)
        time.sleep(1)
        st.rerun()
    else:
        st.markdown('<div class="serial-connecting">⏳ Waiting for Arduino data... Make sure your device is connected and sending data.</div>', unsafe_allow_html=True)

elif data_source == "Auto Simulation":
    reading = st.session_state.synth_stream.next_reading()
    run_prediction(reading["voltage"], reading["current"], reading["temperature"])
    time.sleep(sim_speed)
    st.rerun()