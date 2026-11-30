"""
Page 8: MPC Simulation
======================
Model Predictive Control (MPC) Demonstration for Souring Prevention
"""
import sys
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Robust project root on sys.path
ROOT = Path(__file__).resolve().parent
for parent in [ROOT] + list(ROOT.parents):
    if (parent / "src").is_dir() and (parent / "data").is_dir():
        ROOT = parent
        break
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    st.set_page_config(page_title="MPC Simulation", page_icon="🎛️", layout="wide")
except Exception:
    pass

from src.mpc_simulator import run_mpc_simulation

st.title("🎛️ Model Predictive Control (MPC) Demonstration")
st.caption("Receding-horizon optimization to regulate dilution rate ($D$), prevent organic acidification, and stabilize methane yield.")

# -----------------------------------------------------------------------------
# Academic Disclaimer
# -----------------------------------------------------------------------------
st.warning(
    "⚠️ **Simulation Notice**: This MPC implementation uses the AM2 mechanistic model as a plant proxy. "
    "It demonstrates process systems engineering principles for an academic chemical engineering capstone. "
    "It is not an industrially certified hardware-in-the-loop controller."
)

# -----------------------------------------------------------------------------
# Simulation Data Loading or Execution
# -----------------------------------------------------------------------------
ctrl_path = ROOT / "reports" / "mpc_controlled.csv"
base_path = ROOT / "reports" / "mpc_baseline.csv"

@st.cache_data
def load_cached_mpc():
    if ctrl_path.exists() and base_path.exists():
        return pd.read_csv(ctrl_path), pd.read_csv(base_path)
    return None, None

cached_ctrl, cached_base = load_cached_mpc()

st.sidebar.markdown("### ⚙️ MPC Simulation Settings")
t_total = st.sidebar.slider("Simulation Horizon (days)", min_value=30, max_value=120, value=100, step=10)
run_live = st.sidebar.button("Run Live Simulation", type="primary")

if run_live:
    with st.spinner("Solving dynamic optimization across receding horizon..."):
        mpc_df, bl_df = run_mpc_simulation(t_total=t_total)
else:
    if cached_ctrl is not None:
        mpc_df, bl_df = cached_ctrl, cached_base
    else:
        with st.spinner("Generating initial baseline vs MPC run..."):
            mpc_df, bl_df = run_mpc_simulation(t_total=100)

# -----------------------------------------------------------------------------
# Comparative Key Metrics
# -----------------------------------------------------------------------------
st.subheader("📊 Closed-Loop Performance Comparison")

max_vfa_bl = bl_df["vfa_mgl"].max()
max_vfa_mpc = mpc_df["vfa_mgl"].max()
min_ph_bl = bl_df["pH"].min()
min_ph_mpc = mpc_df["pH"].min()
final_ch4_bl = bl_df["q_CH4_Ld"].iloc[-1]
final_ch4_mpc = mpc_df["q_CH4_Ld"].iloc[-1]

m1, m2, m3, m4 = st.columns(4)
with m1:
    st.metric(
        "Peak VFA: Baseline (Uncontrolled)",
        f"{max_vfa_bl:.1f} mg/L",
        delta="Severe Overload",
        delta_color="inverse",
    )
with m2:
    st.metric(
        "Peak VFA: MPC Controlled",
        f"{max_vfa_mpc:.1f} mg/L",
        delta=f"-{max_vfa_bl - max_vfa_mpc:.1f} mg/L",
        delta_color="normal",
    )
with m3:
    st.metric(
        "Minimum pH: Baseline",
        f"{min_ph_bl:.2f}",
        delta="Buffer Depletion",
        delta_color="inverse",
    )
with m4:
    st.metric(
        "Minimum pH: MPC Controlled",
        f"{min_ph_mpc:.2f}",
        delta="Protected",
        delta_color="normal",
    )

st.markdown("---")

# -----------------------------------------------------------------------------
# Multi-Panel State & Manipulated Variable Trajectories
# -----------------------------------------------------------------------------
st.subheader("📈 State Evolution & Control Input Over Time")

fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.08,
    subplot_titles=(
        "Volatile Fatty Acids ($S_2$) Accumulation [mg/L]",
        "Reactor pH Trajectory & Buffer Stability",
        "Manipulated Dilution Rate $D$ [day⁻¹] & Methane Yield",
    ),
)

# Panel 1: VFA
fig.add_trace(
    go.Scatter(x=bl_df["day"], y=bl_df["vfa_mgl"], name="Baseline (Fixed Feed)", line=dict(color="#e63946", width=2)),
    row=1, col=1,
)
fig.add_trace(
    go.Scatter(x=mpc_df["day"], y=mpc_df["vfa_mgl"], name="MPC Stabilized", line=dict(color="#2a9d8f", width=2.5)),
    row=1, col=1,
)
fig.add_hline(y=1000, line_dash="dash", line_color="#e76f51", row=1, col=1, annotation_text="1000 mg/L Souring Threshold")

# Panel 2: pH
fig.add_trace(
    go.Scatter(x=bl_df["day"], y=bl_df["pH"], name="Baseline pH", line=dict(color="#e63946", dash="dot")),
    row=2, col=1,
)
fig.add_trace(
    go.Scatter(x=mpc_df["day"], y=mpc_df["pH"], name="MPC pH", line=dict(color="#2a9d8f")),
    row=2, col=1,
)
fig.add_hline(y=6.5, line_dash="dash", line_color="#d62828", row=2, col=1, annotation_text="pH 6.5 Methanogen Inhibition")

# Panel 3: Manipulated Variable (D) & Gas
fig.add_trace(
    go.Scatter(x=mpc_df["day"], y=mpc_df["D_applied"], name="MPC Dilution Rate (D)", line=dict(color="#1d3557", width=2)),
    row=3, col=1,
)
fig.add_trace(
    go.Scatter(x=bl_df["day"], y=bl_df["D_applied"], name="Baseline Fixed D", line=dict(color="#6c757d", dash="dash")),
    row=3, col=1,
)

fig.update_layout(
    height=750,
    hovermode="x unified",
    template="plotly_white",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
fig.update_xaxes(title_text="Simulation Day", row=3, col=1)

st.plotly_chart(fig, use_container_width=True)

# -----------------------------------------------------------------------------
# Methodology & Engineering Details
# -----------------------------------------------------------------------------
st.markdown("---")
st.subheader("💡 Process Control Architecture")
st.markdown(r"""
The MPC controller operates on an optimization formulation designed to balance productivity with stability:

$$J = \min_{D} \sum_{k=1}^{H_p} \left[ w_{\text{VFA}} (S_{2,k} - S_{2,\text{target}})^2 + w_{\text{CH4}} (q_{\text{CH4},k} - q_{\text{CH4},\text{target}})^2 + w_{\Delta D} (D_k - D_{k-1})^2 \right]$$

1. **Receding Horizon**: Optimizes dilution rate candidate trajectories over the prediction horizon $H_p$, applying only the first step.
2. **Substrate Washout Prevention**: When high influent COD triggers $S_2$ accumulation, the controller automatically suppresses feeding ($D$), allowing the slower methanogenic population ($X_2$) to metabolize intermediate acids before severe souring ensues.
3. **Move Suppression**: Penalizes excessive mechanical actuator wear by restricting rapid cycling of feed pumps.
""")
