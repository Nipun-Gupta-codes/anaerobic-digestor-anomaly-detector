"""
Page 7: Early Warning System
============================
Biochemical Indicator Thresholds, Alert Zones & Automated Corrective Action Guidance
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
    st.set_page_config(page_title="Early Warning System", page_icon="🚨", layout="wide")
except Exception:
    pass

from src.early_warning import THRESHOLDS, LEVEL_NAMES, SUGGESTED_ACTIONS, classify_ratio

st.title("🚨 Biochemical Early Warning System (EWS)")
st.caption("Automated digester souring risk stratification based on multi-tier titration and ratio thresholds.")

# -----------------------------------------------------------------------------
# Threshold Definition Cards
# -----------------------------------------------------------------------------
st.subheader("🎯 Indicator Tier Classification & Action Matrix")
c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.info("ℹ️ **Underfed**\n\n`< 0.23`\n\nLow VFA accumulation; capacity underutilised.")
with c2:
    st.success("✅ **Optimal**\n\n`0.23 – 0.30`\n\nEquilibrium methanogenesis; high buffer capacity.")
with c3:
    st.warning("⚠️ **Early Warning**\n\n`0.30 – 0.40`\n\nIncipient acid accumulation; close surveillance.")
with c4:
    st.error("🟠 **High Risk**\n\n`0.40 – 1.00`\n\nSevere VFA accumulation; reduce feeding.")
with c5:
    st.error("🚨 **Severe Souring**\n\n`> 1.00`\n\nAcid crash / buffer depletion; emergency alkali addition.")

st.markdown("---")

# -----------------------------------------------------------------------------
# Interactive Real-Time Evaluation
# -----------------------------------------------------------------------------
st.subheader("🧪 Live Ratio Risk Assessment Calculator")
col_input, col_status = st.columns([1, 2])

with col_input:
    input_ratio = st.slider(
        "Current Measured Ratio (VA/Alk or FOS/TAC):",
        min_value=0.05,
        max_value=1.50,
        value=0.34,
        step=0.01,
        help="Standard German VDI 4630 / Lossie & Pütz advisory ratio.",
    )
    ratio_type = st.radio(
        "Measurement Standard",
        ["Real Operational VA/Alk (Pilot data)", "Titration FOS/TAC (AM2 simulation)"],
    )

cat = classify_ratio(input_ratio)
lvl_name = LEVEL_NAMES.get(cat, cat)
actions = SUGGESTED_ACTIONS.get(cat, [])

with col_status:
    st.markdown("#### Diagnostic Status:")
    if cat == "optimal":
        st.success(f"### {lvl_name} (Ratio = {input_ratio:.2f})")
    elif cat == "underfed":
        st.info(f"### {lvl_name} (Ratio = {input_ratio:.2f})")
    elif cat == "warning":
        st.warning(f"### {lvl_name} (Ratio = {input_ratio:.2f})")
    else:
        st.error(f"### {lvl_name} (Ratio = {input_ratio:.2f})")

    st.markdown("**Automated Recommended Corrective Interventions:**")
    for act in actions:
        st.markdown(f"- {act}")

st.markdown("---")

# -----------------------------------------------------------------------------
# Historical Alert Scans across Datasets
# -----------------------------------------------------------------------------
st.subheader("📜 Historical Alert Logs & Timeline Analysis")

alert_dataset = st.selectbox(
    "Select Plant History Log",
    ["Pilot Digester 1 (PD1)", "Pilot Digester 2 (PD2)"],
)
ds_key = "pilot_D1" if "D1" in alert_dataset else "pilot_D2"
log_path = ROOT / "reports" / f"early_warnings_{ds_key}.csv"

if log_path.exists():
    log_df = pd.read_csv(log_path, parse_dates=["timestamp"])
    log_df = log_df.sort_values("timestamp").reset_index(drop=True)

    counts = log_df["category"].value_counts()
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("Total Operating Days Logged", len(log_df))
    with k2:
        st.metric("Underfed Days", counts.get("underfed", 0))
    with k3:
        st.metric("Optimal Days", counts.get("optimal", 0))
    with k4:
        st.metric("Warning / Alert Days", counts.get("warning", 0) + counts.get("high_risk", 0) + counts.get("souring", 0))

    # Plot Timeline
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=log_df["timestamp"],
            y=log_df["ratio"],
            mode="lines+markers",
            name="VA/Alk Ratio",
            line=dict(color="#1f77b4", width=1.5),
            marker=dict(size=4),
        )
    )

    # Shaded threshold bands
    fig.add_hrect(y0=0.0, y1=0.23, fillcolor="#a8dadc", opacity=0.2, line_width=0, annotation_text="Underfed (<0.23)")
    fig.add_hrect(y0=0.23, y1=0.30, fillcolor="#2a9d8f", opacity=0.2, line_width=0, annotation_text="Optimal (0.23-0.30)")
    fig.add_hrect(y0=0.30, y1=0.40, fillcolor="#e9c46a", opacity=0.25, line_width=0, annotation_text="Early Warning (0.30-0.40)")
    fig.add_hrect(y0=0.40, y1=1.50, fillcolor="#e76f51", opacity=0.2, line_width=0, annotation_text="High Risk / Souring (>0.40)")

    fig.update_layout(
        title=f"{alert_dataset}: Operational Stability Timeline & Risk Zones",
        xaxis_title="Date",
        yaxis_title="VA/Alk Ratio (g/g)",
        template="plotly_white",
        height=450,
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("View Full Alerts Log Dataframe", expanded=False):
        st.dataframe(log_df, use_container_width=True)
else:
    st.info("Generating early warnings log table...")

# -----------------------------------------------------------------------------
# Scientific Rigour Callout
# -----------------------------------------------------------------------------
st.info(
    "🔬 **Analytical Chemistry Distinction Notice**:\n\n"
    "- **VA/Alk**: Mass concentration ratio of Volatile Fatty Acids (as acetic acid eq, mg/L) to Alkalinity (as $CaCO_3$ eq, mg/L).\n"
    "- **FOS/TAC**: Two-endpoint titration volume ratio (Nordmann method: titration to pH 5.0 and pH 4.4). "
    "While strongly correlated, numerical values and standard cutoffs differ slightly. "
    "All thresholds on this page are presented with full methodological transparency."
)
