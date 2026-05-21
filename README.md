# AI Battery Management System

Real-time battery monitoring system combining ESP32 hardware with Machine Learning.

## Features
- R² = 0.9990 accuracy on NASA CALCE battery dataset
- 5 live sensors: Potentiometer, LDR, MQ-135, PIR, Relay
- Automatic safety relay disconnect + email alert in < 3 seconds
- 15-module Streamlit dashboard with 3D visualizer
- MATLAB comparison vs Extended Kalman Filter

## Tech Stack
Python • Streamlit • XGBoost • Random Forest • ESP32 • Arduino • MATLAB

## Run
```bash
cd C:\BMS
.venv\Scripts\activate
streamlit run dashboard.py
```
