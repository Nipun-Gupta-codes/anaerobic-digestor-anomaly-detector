"""
Page 6: Time-Series Forecasting
===============================
LSTM Neural Network & Baseline Forecasting for Digester Stability Indicators
"""
import sys
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

# Robust project root on sys.path
ROOT = Path(__file__).resolve().parent
for parent in [ROOT] + list(ROOT.parents):
    if (parent / "src").is_dir() and (parent / "data").is_dir():
        ROOT = parent
        break
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    st.set_page_config(page_title="Time-Series Forecasting", page_icon="🔮", layout="wide")
except Exception:
    pass

from src.lstm_forecasting import make_sequences

st.title("🔮 Time-Series Forecasting of Stability Indicators")
st.caption("Deep-learning recurrent neural network (LSTM) and autoregressive persistence benchmarks across real and synthetic horizons.")

# -----------------------------------------------------------------------------
# Data Loading
# -----------------------------------------------------------------------------
@st.cache_data
def load_metrics():
    real_csv = ROOT / "reports" / "lstm_metrics_real.csv"
    syn_csv = ROOT / "reports" / "lstm_metrics_synthetic.csv"
    dfs = []
    if real_csv.exists():
        dfs.append(pd.read_csv(real_csv))
    if syn_csv.exists():
        dfs.append(pd.read_csv(syn_csv))
    if dfs:
        return pd.concat(dfs, ignore_index=True)
    return pd.DataFrame()

metrics_df = load_metrics()

# -----------------------------------------------------------------------------
# Controls
# -----------------------------------------------------------------------------
col1, col2 = st.columns([1, 1])
with col1:
    dataset_choice = st.selectbox(
        "Select Operating Environment",
        ["Pilot Digester 1 (PD1)", "Pilot Digester 2 (PD2)", "AM2 Synthetic Kinetics"],
    )
with col2:
    horizon_choice = st.selectbox(
        "Forecast Horizon",
        ["1-Day Ahead (h=1)", "3-Day Ahead (h=3)", "7-Day Ahead (h=7)"],
    )

h_map = {"1-Day Ahead (h=1)": 1, "3-Day Ahead (h=3)": 3, "7-Day Ahead (h=7)": 7}
sys_key = {
    "Pilot Digester 1 (PD1)": "pilot_D1",
    "Pilot Digester 2 (PD2)": "pilot_D2",
    "AM2 Synthetic Kinetics": "AM2_synthetic",
}[dataset_choice]
h_val = h_map[horizon_choice]

# -----------------------------------------------------------------------------
# Metrics Summary
# -----------------------------------------------------------------------------
st.subheader("📊 Forecast Evaluation Metrics")

if not metrics_df.empty:
    sub_metrics = metrics_df[
        (metrics_df["system"] == sys_key) & (metrics_df["horizon"] == h_val)
    ].copy()

    if not sub_metrics.empty:
        cols = st.columns(len(sub_metrics))
        for i, (_, row) in enumerate(sub_metrics.iterrows()):
            with cols[i]:
                m_name = row["model"]
                mae = row["MAE"]
                rmse = row["RMSE"]
                r2 = row["R2"]
                st.metric(
                    label=f"**{m_name}**",
                    value=f"MAE: {mae:.4f}",
                    delta=f"R²: {r2:.3f}",
                    delta_color="normal" if r2 > 0 else "inverse",
                )
                st.caption(f"RMSE: `{rmse:.4f}` | Backend: `{row.get('model_backend', 'N/A')}`")

        with st.expander("View Full Benchmark Table", expanded=False):
            st.dataframe(
                sub_metrics[["model", "horizon", "MAE", "RMSE", "R2", "target", "target_label"]],
                use_container_width=True,
            )
    else:
        st.info("Metrics for the selected combination are being generated.")
else:
    st.warning("No LSTM benchmark reports found in reports/.")

st.markdown("---")

# -----------------------------------------------------------------------------
# Forecast Visualisation & Test Block Inference
# -----------------------------------------------------------------------------
st.subheader(f"📈 Prediction Overlay ({dataset_choice} — {horizon_choice})")

if sys_key in ["pilot_D1", "pilot_D2"]:
    csv_path = ROOT / "data" / "processed" / f"{sys_key}_harmonised.csv"
    target_col = "va_alk"
    y_label = "VA/Alk Ratio (g/g)"
    title_suffix = "Real Plant VA/Alk"
else:
    csv_path = ROOT / "data" / "synthetic" / "am2_synthetic_labelled.csv"
    target_col = "sim_fos_tac_proxy"
    y_label = "Simulated FOS/TAC Proxy"
    title_suffix = "AM2 Kinetic Simulation"

if csv_path.exists():
    df = pd.read_csv(csv_path)
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"])
        time_col = "datetime"
    elif "time" in df.columns:
        time_col = "time"
    elif "day" in df.columns:
        time_col = "day"
    else:
        time_col = df.columns[0]

    df = df.sort_values(time_col).reset_index(drop=True)
    valid_df = df.dropna(subset=[target_col]).copy()

    # Chronological 80/20 train/test split matching training pipeline
    n_total = len(valid_df)
    n_train = int(n_total * 0.8)
    train_df = valid_df.iloc[:n_train]
    test_df = valid_df.iloc[n_train:]

    fig = go.Figure()

    # Historical Training Data
    fig.add_trace(
        go.Scatter(
            x=train_df[time_col],
            y=train_df[target_col],
            mode="lines",
            name="Training History",
            line=dict(color="#457b9d", width=1.5),
        )
    )

    # Actual Held-out Test Data
    fig.add_trace(
        go.Scatter(
            x=test_df[time_col],
            y=test_df[target_col],
            mode="lines+markers",
            name="Actual (Test Block)",
            line=dict(color="#1d3557", width=2.5),
            marker=dict(size=4),
        )
    )

    # Persistence Benchmark Forecast
    # Persistence: y_hat[t+h] = y[t]
    pers_preds = test_df[target_col].shift(h_val).bfill()
    fig.add_trace(
        go.Scatter(
            x=test_df[time_col],
            y=pers_preds,
            mode="lines",
            name=f"Persistence (t-{h_val})",
            line=dict(color="#e63946", dash="dot", width=1.5),
        )
    )

    # Cutoff line
    cutoff_val = test_df[time_col].iloc[0]
    fig.add_vline(
        x=cutoff_val,
        line_dash="dash",
        line_color="#e76f51",
        annotation_text="Train / Test Cutoff",
        annotation_position="top left",
    )

    # Warning band threshold
    if target_col == "va_alk":
        fig.add_hline(
            y=0.30,
            line_dash="dash",
            line_color="#f4a261",
            annotation_text="0.30 Project Warning Threshold",
            annotation_position="bottom right",
        )

    fig.update_layout(
        title=f"Forecasting {title_suffix} — Horizon = {h_val} day(s)",
        xaxis_title="Timeline",
        yaxis_title=y_label,
        hovermode="x unified",
        template="plotly_white",
        height=480,
    )
    st.plotly_chart(fig, use_container_width=True)

# -----------------------------------------------------------------------------
# Methodology and Academic Context
# -----------------------------------------------------------------------------
st.markdown("---")
st.subheader("💡 Scientific Context & Architectural Design")
c_left, c_right = st.columns(2)
with c_left:
    st.markdown(r"""
    **LSTM Architecture & Sequence Generation:**
    - Sliding window: 7-day lookback sequence ($X_{t-6 \dots t}$) mapping to future state $y_{t+h}$.
    - Standardized using `StandardScaler` fitted **strictly on training partitions** to eliminate data leakage.
    - Dropout layer ($p=0.20$) to prevent memorization of high-frequency sensor noise.
    - Early stopping on validation loss to maintain generalizability.
    """)
with c_right:
    st.markdown("""
    **Persistence vs. Machine Learning:**
    - In highly autocorrelated, slowly-varying biological systems, **$t-1$ persistence** forms an exceptionally demanding baseline.
    - For real digesters exhibiting high operating stability, simple persistence often matches or surpasses recurrent networks.
    - Conversely, during abrupt dynamic upsets (as demonstrated in synthetic AM2 overload transitions), dynamic models capture non-linear rate inflection earlier.
    """)
