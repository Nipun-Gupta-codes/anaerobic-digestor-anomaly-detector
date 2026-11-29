"""
generate_souring_graphs.py
==========================
Generates 4 publication-quality, standalone scientific graphs in a dedicated folder:
  reports/souring_dynamics/

Requested Graphs:
  1. VFA vs Time            (Time in days | VFA concentration in mg/L | Acid accumulation during overloading)
  2. pH vs Time             (Time in days | pH (-) | Declining pH during acidification)
  3. Alkalinity vs Time     (Time in days | Alkalinity in mg/L as CaCO3 | Depletion of buffering capacity)
  4. Methane Production vs Time (Time in days | Methane production in L/L/day | Declining methane during souring & recovery)

Plus a synchronized 4-in-1 consolidated dashboard for comprehensive chemical engineering review.
"""

from __future__ import annotations
import os
import sys
from pathlib import Path

# Set MPLCONFIGDIR before importing matplotlib
os.environ["MPLCONFIGDIR"] = str(Path(__file__).resolve().parents[1] / ".mplcache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.am2_model import solve_am2, estimate_alkalinity_and_pH, vfa_mmol_to_mgl

OUT_DIR = ROOT / "reports" / "souring_dynamics"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Styling parameters
plt.rcParams.update({
    "figure.dpi": 160,
    "font.size": 10.5,
    "axes.titlesize": 12.5,
    "axes.labelsize": 11,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": ":",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

def simulate_full_souring_and_recovery_cycle():
    """
    Simulates a continuous 140-day transition cycle across 4 distinct phases:
      Phase I   (Days 0-25)   : Normal steady-state operation
      Phase II  (Days 25-60)  : Organic overloading -> rapid VFA accumulation
      Phase III (Days 60-85)  : Acidification & severe souring -> buffer depletion, pH collapse, gas crash
      Phase IV  (Days 85-140) : Corrective intervention -> feed attenuation & alkalinity dosing -> recovery
    """
    y0 = [5.0, 0.5, 2.0, 0.5]  # [S1, X1, S2, X2]

    # Dilution rate D(t)
    def D(t):
        if t < 25: return 0.40
        if t < 60: return 0.50
        if t < 85: return 0.50
        return 0.25

    # Influent substrate S1_in(t) in g COD/L
    def S1_in(t):
        if t < 25: return 10.0
        if t < 60: return 28.0
        if t < 85: return 28.0
        return 10.0

    # Sequential ODE integration with state continuity
    res1 = solve_am2((0, 25), y0, D, S1_in, alk_in_mmol=22.0)
    y1 = [res1.S1[-1], res1.X1[-1], res1.S2[-1], res1.X2[-1]]
    
    res2 = solve_am2((25, 60), y1, D, S1_in, alk_in_mmol=22.0)
    y2 = [res2.S1[-1], res2.X1[-1], res2.S2[-1], res2.X2[-1]]
    
    res3 = solve_am2((60, 85), y2, D, S1_in, alk_in_mmol=18.0)
    y3 = [res3.S1[-1], res3.X1[-1], res3.S2[-1], res3.X2[-1]]
    
    res4 = solve_am2((85, 140), y3, D, S1_in, alk_in_mmol=32.0)

    # Concatenate continuous profiles
    t = np.concatenate([res1.t, res2.t, res3.t, res4.t])
    S1 = np.concatenate([res1.S1, res2.S1, res3.S1, res4.S1])
    X1 = np.concatenate([res1.X1, res2.X1, res3.X1, res4.X1])
    S2 = np.concatenate([res1.S2, res2.S2, res3.S2, res4.S2])
    X2 = np.concatenate([res1.X2, res2.X2, res3.X2, res4.X2])
    q_CH4 = np.concatenate([res1.q_CH4_Ld, res2.q_CH4_Ld, res3.q_CH4_Ld, res4.q_CH4_Ld])

    vfa_mgl = vfa_mmol_to_mgl(S2)

    # Compute continuous Alkalinity and pH
    alk_mgl = np.zeros_like(S2)
    pH = np.zeros_like(S2)
    for i, (ti, s2_val) in enumerate(zip(t, S2)):
        alk_inf = 22.0 if ti < 60 else (18.0 if ti < 85 else 32.0)
        a, p = estimate_alkalinity_and_pH(s2_val, alk_inf)
        alk_mgl[i] = a
        pH[i] = p

    df = pd.DataFrame({
        "time_days": t,
        "vfa_mgl": vfa_mgl,
        "pH": pH,
        "alkalinity_mgl": alk_mgl,
        "methane_production_L_L_d": q_CH4,
        "S1_g_COD_L": S1,
        "X1_g_VS_L": X1,
        "S2_mmol_L": S2,
        "X2_g_VS_L": X2
    })
    return df

def add_phase_shading(ax, y_min=None, y_max=None):
    """Adds standard shaded operational phase intervals across all graphs."""
    ax.axvspan(0, 25, color="#e8f5e9", alpha=0.55, label="Phase I: Normal Stable Operation (Days 0-25)")
    ax.axvspan(25, 60, color="#fff3e0", alpha=0.55, label="Phase II: Organic Overloading (Days 25-60)")
    ax.axvspan(60, 85, color="#ffebee", alpha=0.65, label="Phase III: Severe Souring Crisis (Days 60-85)")
    ax.axvspan(85, 140, color="#e0f2f1", alpha=0.55, label="Phase IV: Corrective Action & Recovery (Days 85-140)")
    ax.set_xlim(0, 140)

def save(fig: plt.Figure, filename: str):
    fig.tight_layout()
    path = OUT_DIR / filename
    fig.savefig(path, bbox_inches="tight", dpi=180)
    plt.close(fig)
    print(f"  [SAVED] {path.relative_to(ROOT)}")


# ==============================================================================
# GRAPH 1: VFA vs Time
# ==============================================================================
def plot_vfa_vs_time(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    add_phase_shading(ax)
    
    t = df["time_days"]
    vfa = df["vfa_mgl"]
    
    ax.plot(t, vfa, color="#b71c1c", lw=2.4, label="VFA Concentration (mg/L)")
    
    # Thresholds
    ax.axhline(500, color="#388e3c", ls="--", lw=1.2, label="Normal Operation Boundary (< 500 mg/L)")
    ax.axhline(1000, color="#f57c00", ls="--", lw=1.2, label="Early Warning Threshold (1,000 mg/L)")
    ax.axhline(2000, color="#d32f2f", ls=":", lw=1.5, label="Critical Souring Alarm (> 2,000 mg/L)")
    
    # Annotations
    peak_idx = vfa.idxmax()
    ax.annotate(f"Peak VFA: {vfa.max():.0f} mg/L\n(Severe Methanogenic Inhibition)",
                xy=(t[peak_idx], vfa.max()),
                xytext=(t[peak_idx] - 30, vfa.max() - 400),
                arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
                fontweight="bold", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#ffcdd2", edgecolor="#d32f2f", alpha=0.9))
                
    ax.annotate("Acid Accumulation\n(Overload $S_{1,in} \\uparrow$)",
                xy=(45, 1200),
                xytext=(32, 1900),
                arrowprops=dict(arrowstyle="->", color="#e65100", lw=1.2),
                fontweight="bold", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#ffe0b2", edgecolor="#f57c00", alpha=0.9))
                
    ax.annotate("VFA Washout & Consumption\n(Recovery Intervention)",
                xy=(105, 500),
                xytext=(100, 1500),
                arrowprops=dict(arrowstyle="->", color="#00796b", lw=1.2),
                fontweight="bold", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#b2dfdb", edgecolor="#00796b", alpha=0.9))

    ax.set_title("1. Volatile Fatty Acids (VFA) vs. Time: Acid Accumulation During Overloading", pad=12)
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("VFA Concentration (mg/L as acetic acid)")
    ax.set_ylim(0, 3600)
    ax.legend(loc="upper left", framealpha=0.92)
    
    save(fig, "1_vfa_vs_time.png")


# ==============================================================================
# GRAPH 2: pH vs Time
# ==============================================================================
def plot_ph_vs_time(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    add_phase_shading(ax)
    
    t = df["time_days"]
    ph = df["pH"]
    
    ax.plot(t, ph, color="#6a1b9a", lw=2.4, label="Reactor pH (-)")
    
    # Critical stability lines
    ax.axhline(6.8, color="#2e7d32", ls="--", lw=1.2, label="Optimal Anaerobic Stability (pH 6.8 - 7.4)")
    ax.axhline(6.5, color="#f57c00", ls="--", lw=1.2, label="Acidification Warning (pH < 6.5)")
    ax.axhline(6.0, color="#d32f2f", ls=":", lw=1.5, label="Severe Methanogen Inhibition (pH < 6.0)")
    
    # Annotations
    min_idx = ph.idxmin()
    ax.annotate(f"Trough pH: {ph.min():.2f}\n(Acidification Collapse)",
                xy=(t[min_idx], ph.min()),
                xytext=(t[min_idx] - 25, ph.min() + 0.6),
                arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
                fontweight="bold", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#e1bee7", edgecolor="#6a1b9a", alpha=0.9))

    ax.annotate("pH Stabilization via\nAlkalinity Dosing & Rest",
                xy=(115, 7.0),
                xytext=(95, 6.2),
                arrowprops=dict(arrowstyle="->", color="#00796b", lw=1.2),
                fontweight="bold", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#b2dfdb", edgecolor="#00796b", alpha=0.9))

    ax.set_title("2. pH vs. Time: Declining pH During Acidification and Post-Souring Restoration", pad=12)
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("pH (-)")
    ax.set_ylim(4.5, 7.8)
    ax.legend(loc="lower left", framealpha=0.92)
    
    save(fig, "2_ph_vs_time.png")


# ==============================================================================
# GRAPH 3: Alkalinity vs Time
# ==============================================================================
def plot_alkalinity_vs_time(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    add_phase_shading(ax)
    
    t = df["time_days"]
    alk = df["alkalinity_mgl"]
    
    ax.plot(t, alk, color="#00695c", lw=2.4, label="Total Alkalinity (mg/L as CaCO3)")
    
    # Thresholds
    ax.axhline(1000, color="#2e7d32", ls="--", lw=1.2, label="Adequate Buffering Capacity (> 1,000 mg/L)")
    ax.axhline(500, color="#e65100", ls="--", lw=1.2, label="Buffer Exhaustion Warning (< 500 mg/L)")
    ax.axhline(250, color="#b71c1c", ls=":", lw=1.5, label="Critical Depletion (< 250 mg/L)")

    # Annotations
    min_idx = alk.idxmin()
    ax.annotate(f"Minimum Buffer: {alk.min():.0f} mg/L\n(Total Buffer Depletion)",
                xy=(t[min_idx], alk.min()),
                xytext=(t[min_idx] - 35, alk.min() + 300),
                arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
                fontweight="bold", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#ffcdd2", edgecolor="#d32f2f", alpha=0.9))

    ax.annotate("Simulated Alkalinity Addition\n($NaHCO_3$ Dosing $Alk_{in} \\uparrow$)",
                xy=(90, 800),
                xytext=(92, 450),
                arrowprops=dict(arrowstyle="->", color="#004d40", lw=1.2),
                fontweight="bold", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#b2dfdb", edgecolor="#004d40", alpha=0.9))

    ax.set_title("3. Alkalinity vs. Time: Depletion of Buffering Capacity During Souring and Replenishment", pad=12)
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Alkalinity (mg/L as CaCO3)")
    ax.set_ylim(0, 1600)
    ax.legend(loc="upper right", framealpha=0.92)
    
    save(fig, "3_alkalinity_vs_time.png")


# ==============================================================================
# GRAPH 4: Methane Production vs Time
# ==============================================================================
def plot_methane_production_vs_time(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    add_phase_shading(ax)
    
    t = df["time_days"]
    q = df["methane_production_L_L_d"]
    
    ax.plot(t, q, color="#1565C0", lw=2.4, label=r"Methane Production Rate $q_{CH4}$ (L/L/day)")
    
    # Thresholds
    ax.axhline(0.70, color="#2e7d32", ls="--", lw=1.2, label="Target Production Level (~0.75 L/L/d)")
    ax.axhline(0.30, color="#d32f2f", ls=":", lw=1.5, label="Severe Souring Gas Collapse (< 0.30 L/L/d)")

    # Annotations
    min_idx = q[t.between(60, 95)].idxmin()
    ax.annotate(f"Gas Crash: {q[min_idx]:.2f} L/L/d\n(Washout & VFA Inhibition)",
                xy=(t[min_idx], q[min_idx]),
                xytext=(t[min_idx] - 30, q[min_idx] + 0.35),
                arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
                fontweight="bold", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#ffcdd2", edgecolor="#d32f2f", alpha=0.9))

    ax.annotate("Methanogenic Activity Restored\n(Full Gas Recovery)",
                xy=(125, 0.70),
                xytext=(95, 0.50),
                arrowprops=dict(arrowstyle="->", color="#1b5e20", lw=1.2),
                fontweight="bold", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#c8e6c9", edgecolor="#2e7d32", alpha=0.9))

    ax.set_title("4. Methane Production vs. Time: Declining Generation During Souring and Full Recovery", pad=12)
    ax.set_xlabel("Time (days)")
    ax.set_ylabel(r"Volumetric Methane Production Rate ($L_{CH4} / L_{reactor} \cdot day$)")
    ax.set_ylim(0, 0.95)
    ax.legend(loc="lower left", framealpha=0.92)
    
    save(fig, "4_methane_production_vs_time.png")


# ==============================================================================
# 5. SYNCHRONIZED 4-IN-1 DASHBOARD
# ==============================================================================
def plot_combined_souring_dashboard(df: pd.DataFrame):
    """Synchronized 4-panel dashboard linking all four stability indicators."""
    fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
    t = df["time_days"]
    
    # 1. VFA
    ax0 = axes[0]
    add_phase_shading(ax0)
    ax0.plot(t, df["vfa_mgl"], color="#b71c1c", lw=2.0)
    ax0.axhline(500, color="#388e3c", ls="--", lw=1.0)
    ax0.axhline(2000, color="#d32f2f", ls=":", lw=1.2)
    ax0.set_ylabel("VFA (mg/L)")
    ax0.set_title("A. Acid Accumulation: Volatile Fatty Acids (VFA)", fontsize=11)
    
    # 2. pH
    ax1 = axes[1]
    add_phase_shading(ax1)
    ax1.plot(t, df["pH"], color="#6a1b9a", lw=2.0)
    ax1.axhline(6.8, color="#2e7d32", ls="--", lw=1.0)
    ax1.axhline(6.5, color="#f57c00", ls="--", lw=1.0)
    ax1.set_ylabel("pH (-)")
    ax1.set_title("B. Acidification Dynamics: Reactor pH", fontsize=11)
    ax1.set_ylim(4.5, 7.8)
    
    # 3. Alkalinity
    ax2 = axes[2]
    add_phase_shading(ax2)
    ax2.plot(t, df["alkalinity_mgl"], color="#00695c", lw=2.0)
    ax2.axhline(1000, color="#2e7d32", ls="--", lw=1.0)
    ax2.axhline(500, color="#e65100", ls="--", lw=1.0)
    ax2.set_ylabel("Alk (mg/L CaCO3)")
    ax2.set_title("C. Buffering Capacity: Total Alkalinity", fontsize=11)
    
    # 4. Methane Production
    ax3 = axes[3]
    add_phase_shading(ax3)
    ax3.plot(t, df["methane_production_L_L_d"], color="#1565C0", lw=2.0)
    ax3.axhline(0.70, color="#2e7d32", ls="--", lw=1.0)
    ax3.axhline(0.30, color="#d32f2f", ls=":", lw=1.2)
    ax3.set_ylabel(r"$q_{CH4}$ (L/L/d)")
    ax3.set_xlabel("Time (days)")
    ax3.set_title("D. Biogas Performance: Volumetric Methane Production Rate", fontsize=11)
    
    fig.suptitle("Anaerobic Digester Souring & Recovery Dynamics (Synchronized 4-Indicator Dashboard)", fontsize=13)
    save(fig, "0_combined_souring_dynamics_dashboard.png")


# ==============================================================================
# MAIN ENTRYPOINT
# ==============================================================================
def main():
    print("=" * 70)
    print("Simulating AM2 Souring and Recovery Cycle...")
    df = simulate_full_souring_and_recovery_cycle()
    csv_path = OUT_DIR / "souring_dynamics_simulation.csv"
    df.to_csv(csv_path, index=False)
    print(f"Simulation data saved: {csv_path.relative_to(ROOT)} ({len(df)} time points)")
    
    print("\nGenerating 4 Key Stability Graphs into reports/souring_dynamics/ ...")
    plot_vfa_vs_time(df)
    plot_ph_vs_time(df)
    plot_alkalinity_vs_time(df)
    plot_methane_production_vs_time(df)
    plot_combined_souring_dashboard(df)
    
    print("\n" + "=" * 70)
    print(f"All 4 graphs successfully created in: {OUT_DIR.relative_to(ROOT)}")
    print("=" * 70)

if __name__ == "__main__":
    main()

