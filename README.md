# ☀️ Surya-Drishti — Solar Flare Nowcasting & Forecasting System

AI-powered solar flare prediction using real Aditya-L1 satellite data (SoLEXS + HEL1OS)
Submitted for Bharatiya Antariksh Hackathon (BAH) 2026

## What it does

- Nowcasts solar flares in real time (detects ongoing flares within seconds of onset)
- Forecasts flare probability for the next 1h / 6h / 24h using an LSTM with attention
- Fuses soft X-ray (SoLEXS) and hard X-ray (HEL1OS) data from Aditya-L1
- Displays everything on an interactive Streamlit dashboard with live light curves and alerts

## Model Performance

| Model | Metric | Value |
|---|---|---|
| XGBoost Nowcasting | PR-AUC | 0.957 |
| XGBoost Nowcasting | ROC-AUC | 0.977 |
| XGBoost Nowcasting | Recall | 87% |
| XGBoost Nowcasting | Precision | 93% |
| LSTM Forecasting | 1h PR-AUC | 0.789 |
| LSTM Forecasting | 6h PR-AUC | 0.710 |

## Data

- Mission: Aditya-L1 (ISRO)
- Instrument 1: SoLEXS (Soft X-ray)
- Instrument 2: HEL1OS (Hard X-ray)
- Level: Level-1 calibrated FITS files
- Source: ISRO PRADAN portal
- Coverage: 35 days, 2.59 million timesteps at 1-second cadence

## Installation

pip install numpy pandas scipy astropy matplotlib plotly scikit-learn xgboost lightgbm shap joblib streamlit plotly torch pywavelets

## How to Run

Step 1 - Process data
python src/processing/sync.py
python src/features/engineer.py
python src/features/forecast_labels.py

Step 2 - Train models
python src/models/nowcast_baseline.py
python src/models/forecast_lstm.py

Step 3 - Run dashboard
streamlit run dashboard/app.py

## Project Structure

src/data_io      - FITS readers for SoLEXS and HEL1OS
src/processing   - Sync and clean both instruments
src/features     - Feature engineering and forecast labels
src/models       - XGBoost nowcasting and LSTM forecasting
dashboard        - Streamlit dashboard
models_registry  - Saved model files
reports          - SHAP plots and light curve plots

## Key Features

- Physics-informed features: HXR/SXR energy ratio encodes known flare physics
- Dual-channel fusion: Hard X-ray early trigger + Soft X-ray confirmation
- LSTM with attention: learns which time steps matter most for forecasting
- SHAP explainability: shows which features drove each prediction
- Confidence-aware alerting: tunable threshold to control false alarm rate

## Team

Submitted for Bharatiya Antariksh Hackathon 2026
Problem: Forecasting and/or Nowcasting of Solar Flares using combined Soft and Hard X-ray data from Aditya-L1

## References

- ISRO Aditya-L1 Mission: https://www.isro.gov.in/Aditya_L1.html
- PRADAN Data Portal: https://pradan.issdc.gov.in