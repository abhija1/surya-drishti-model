import streamlit as st
import pandas as pd
import numpy as np
import joblib
import torch
import torch.nn as nn
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

st.set_page_config(page_title="Surya-Drishti", page_icon="☀️", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.stApp { background-color: #04071C; }
.alert-red { background: #2D0000; border: 2px solid #FF4C4C; border-radius: 8px; padding: 10px; color: #FF4C4C; font-weight: bold; margin-bottom: 8px; }
.alert-orange { background: #2D1800; border: 1px solid #F5A623; border-radius: 8px; padding: 10px; color: #F5A623; margin-bottom: 8px; }
.alert-green { background: #002D10; border: 1px solid #00D97E; border-radius: 8px; padding: 10px; color: #00D97E; margin-bottom: 8px; }
.forecast-card { background: #0C1640; border: 1px solid #F5A623; border-radius: 12px; padding: 20px; text-align: center; margin: 5px; }
</style>
""", unsafe_allow_html=True)

class SolarFlareLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, dropout=dropout, batch_first=True)
        self.attention = nn.Linear(hidden_size, 1)
        self.head = nn.Sequential(nn.Linear(hidden_size, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 3), nn.Sigmoid())
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = (attn_weights * lstm_out).sum(dim=1)
        return self.head(context)

@st.cache_data
def load_data():
    df = pd.read_parquet('data/features/features.parquet')
    df['time'] = pd.to_datetime(df['time'], utc=True)
    return df

@st.cache_resource
def load_nowcast_model():
    saved = joblib.load('models_registry/xgb_nowcast_v1.pkl')
    return saved['model'], saved['threshold']

@st.cache_resource
def load_forecast_model():
    try:
        checkpoint = torch.load('models_registry/lstm_forecast_v1.pt', map_location='cpu')
        norm = joblib.load('models_registry/lstm_norm_stats.pkl')
        model = SolarFlareLSTM(input_size=11, hidden_size=64, num_layers=2)
        model.load_state_dict(checkpoint['model_state'])
        model.eval()
        return model, norm, True
    except Exception as e:
        return None, None, False

df = load_data()
nowcast_model, nowcast_threshold = load_nowcast_model()
lstm_model, norm_stats, lstm_loaded = load_forecast_model()

NOWCAST_COLS = ['sxr_flux','hxr_flux','hxr_error','sxr_deriv1','hxr_deriv1','sxr_deriv2','sxr_mean_60','sxr_std_60','sxr_max_60','hxr_mean_60','hxr_std_60','sxr_mean_300','sxr_std_300','sxr_max_300','hxr_mean_300','hxr_std_300','sxr_mean_1800','sxr_std_1800','sxr_max_1800','hxr_mean_1800','hxr_std_1800','hxr_sxr_ratio','sxr_lag_60','hxr_lag_60','sxr_lag_300','hxr_lag_300','sxr_lag_900','hxr_lag_900','sxr_lag_1800','hxr_lag_1800','sxr_log','hxr_log','hour','day_of_week']
LSTM_COLS = ['sxr_flux','hxr_flux','sxr_deriv1','hxr_deriv1','sxr_log','hxr_log','hxr_sxr_ratio','sxr_mean_60','hxr_mean_60','sxr_std_60','hxr_std_60']

st.markdown("<div style='background:#0A1235; padding:16px 24px; border-bottom:2px solid #00C2E0; margin-bottom:20px;'><span style='font-size:26px; font-weight:900; color:white; letter-spacing:2px;'>☀️ SURYA-DRISHTI</span><span style='color:#00C2E0; margin-left:20px; font-size:13px;'>Intelligent Solar Flare Nowcasting & Forecasting | Aditya-L1</span><span style='margin-left:auto; color:#00D97E; font-weight:bold; font-size:13px; float:right;'>🟢 LIVE</span></div>", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### ⚙️ Controls")
    st.markdown("---")
    available_dates = sorted(df['time'].dt.date.unique())
    selected_date = st.selectbox("Select date", available_dates, index=len(available_dates)-1)
    window_hours = st.slider("Time window (hours)", 1, 24, 6)
    conf_threshold = st.slider("Alert threshold", 0.1, 0.9, 0.5, 0.05)
    st.markdown("---")
    st.markdown("### 📊 Model Performance")
    st.markdown("**Nowcasting (XGBoost)**")
    st.markdown("PR-AUC: **0.957** | ROC-AUC: **0.977**")
    st.markdown("Recall: **87%** | Precision: **93%**")
    st.markdown("---")
    st.markdown("**Forecasting (LSTM)**")
    st.markdown("1h PR-AUC: **0.789**")
    st.markdown("6h PR-AUC: **0.710**")
    st.markdown("---")
    st.markdown("**Data:** Aditya-L1 L1")

day_df = df[df['time'].dt.date == selected_date].copy()
if len(day_df) == 0:
    st.error("No data for selected date.")
    st.stop()

X_day = day_df[NOWCAST_COLS].fillna(0)
day_df['flare_prob'] = nowcast_model.predict_proba(X_day)[:, 1]
day_df['alert'] = (day_df['flare_prob'] >= conf_threshold).astype(int)
cutoff = day_df['time'].max() - pd.Timedelta(hours=window_hours)
plot_df = day_df[day_df['time'] >= cutoff]

forecast_probs = {'1h': None, '6h': None, '24h': None}
if lstm_loaded and len(plot_df) >= 300:
    try:
        seq_df = plot_df[LSTM_COLS].fillna(0).tail(300).copy()
        seq_df = (seq_df - norm_stats['means']) / norm_stats['stds']
        seq_tensor = torch.tensor(seq_df.values[np.newaxis, :, :], dtype=torch.float32)
        with torch.no_grad():
            out = lstm_model(seq_tensor).numpy()[0]
        forecast_probs = {'1h': float(out[0]), '6h': float(out[1]), '24h': float(out[2])}
    except Exception as e:
        st.warning(f"Forecast error: {e}")

current_sxr = plot_df['sxr_flux'].iloc[-1] if len(plot_df) > 0 else 0
current_hxr = plot_df['hxr_flux'].iloc[-1] if len(plot_df) > 0 else 0
current_prob = plot_df['flare_prob'].iloc[-1] if len(plot_df) > 0 else 0
total_alerts = plot_df['alert'].sum()
status = "🔴 ELEVATED" if current_prob > 0.7 else "🟡 MODERATE" if current_prob > 0.4 else "🟢 NOMINAL"

c1,c2,c3,c4,c5 = st.columns(5)
with c1: st.metric("Solar Activity", status)
with c2: st.metric("SoLEXS Flux", f"{current_sxr:.1f} cts/s")
with c3: st.metric("HEL1OS Flux", f"{current_hxr:.1f} cts/s")
with c4: st.metric("Now Probability", f"{current_prob*100:.1f}%")
with c5: st.metric("Alerts Fired", f"{total_alerts}")

st.markdown("---")
st.markdown("### 🔮 Flare Forecast")
fc1, fc2, fc3 = st.columns(3)

def prob_color(p):
    if p is None: return "#6878A0"
    return "#FF4C4C" if p > 0.7 else "#F5A623" if p > 0.4 else "#00D97E"

def prob_label(p):
    if p is None: return "N/A"
    return "HIGH" if p > 0.7 else "MODERATE" if p > 0.4 else "LOW"

for col, horizon, key in [(fc1,"Next 1 hour","1h"),(fc2,"Next 6 hours","6h"),(fc3,"Next 24 hours","24h")]:
    p = forecast_probs[key]
    pct = f"{p*100:.1f}%" if p is not None else "N/A"
    col_ = prob_color(p)
    lbl = prob_label(p)
    with col:
        st.markdown(f"<div class='forecast-card'><div style='color:#F5A623; font-size:13px; font-weight:bold; margin-bottom:8px;'>{horizon}</div><div style='color:{col_}; font-size:42px; font-weight:900; line-height:1;'>{pct}</div><div style='color:#6878A0; font-size:11px; margin-top:4px;'>probability</div><div style='background:{col_}33; color:{col_}; border:1px solid {col_}; border-radius:20px; padding:3px 12px; display:inline-block; font-size:11px; font-weight:bold; margin-top:8px;'>{lbl}</div></div>", unsafe_allow_html=True)

st.markdown("---")
st.markdown("### 📈 Live Light Curves")

fig = make_subplots(rows=3, cols=1, shared_xaxes=True, subplot_titles=("SoLEXS Soft X-ray (cts/sec)", "HEL1OS Hard X-ray (cts/sec)", "Nowcast Flare Probability"), vertical_spacing=0.08, row_heights=[0.35,0.35,0.30])
fig.add_trace(go.Scatter(x=plot_df['time'], y=plot_df['sxr_flux'], name='SoLEXS (SXR)', line=dict(color='#00C2E0', width=1.5), fill='tozeroy', fillcolor='rgba(0,194,224,0.1)'), row=1, col=1)
fig.add_trace(go.Scatter(x=plot_df['time'], y=plot_df['hxr_flux'], name='HEL1OS (HXR)', line=dict(color='#F5A623', width=1.5), fill='tozeroy', fillcolor='rgba(245,166,35,0.1)'), row=2, col=1)
fig.add_trace(go.Scatter(x=plot_df['time'], y=plot_df['flare_prob'], name='Flare prob', line=dict(color='#A67CFF', width=2), fill='tozeroy', fillcolor='rgba(166,124,255,0.15)'), row=3, col=1)
fig.add_hline(y=conf_threshold, line_dash="dash", line_color="#FF4C4C", line_width=1.5, row=3, col=1)
fig.update_yaxes(type='log', row=1, col=1)
fig.update_yaxes(type='log', row=2, col=1)
fig.update_yaxes(range=[0,1], row=3, col=1)
fig.update_layout(height=600, paper_bgcolor='#04071C', plot_bgcolor='#0C1640', font=dict(color='white'), legend=dict(bgcolor='#0C1640'), margin=dict(l=60,r=20,t=40,b=20))
fig.update_xaxes(gridcolor='#283560')
fig.update_yaxes(gridcolor='#283560')
st.plotly_chart(fig, use_container_width=True)

st.markdown("### 🚨 Alert History")
alert_df = plot_df[plot_df['alert']==1][['time','sxr_flux','hxr_flux','flare_prob']].copy()
alert_df = alert_df.iloc[::60]
if len(alert_df) > 0:
    for _, row in alert_df.tail(5).iloc[::-1].iterrows():
        cls = 'X-class' if row['sxr_flux']>2000 else 'M-class' if row['sxr_flux']>500 else 'C-class'
        css = 'alert-red' if 'X' in cls else 'alert-orange' if 'M' in cls else 'alert-green'
        t = pd.to_datetime(row['time']).strftime('%H:%M:%S UTC')
        st.markdown(f"<div class='{css}'>● {cls} event &nbsp;|&nbsp; {t} &nbsp;|&nbsp; Confidence: {row['flare_prob']*100:.1f}% &nbsp;|&nbsp; SXR: {row['sxr_flux']:.0f} cts/s</div>", unsafe_allow_html=True)
else:
    st.markdown("<div class='alert-green'>✅ No alerts in selected window</div>", unsafe_allow_html=True)

st.markdown("---")
s1,s2,s3 = st.columns(3)
with s1:
    st.markdown("**Nowcasting Model**")
    st.markdown("XGBoost | PR-AUC: **0.957** | ROC-AUC: **0.977**")
    st.markdown("Recall: **87%** | Precision: **93%**")
with s2:
    st.markdown("**Current Window**")
    st.markdown(f"Points: **{len(plot_df):,}** | Alerts: **{total_alerts}**")
    st.markdown(f"Max SXR: **{plot_df['sxr_flux'].max():.1f} cts/s**")
with s3:
    st.markdown("**Data Source**")
    st.markdown("Mission: **Aditya-L1** | Level: **L1**")
    st.markdown("SoLEXS (SXR) + HEL1OS (HXR)")

st.markdown("<div style='text-align:center; color:#6878A0; font-size:12px; margin-top:20px;'>Surya-Drishti v1.0 | XGBoost Nowcasting + LSTM Forecasting | Aditya-L1 | BAH 2026</div>", unsafe_allow_html=True)
