"""
SHAP Feature Importance Analysis – Random Forest Classifier
============================================================
Loads the pre-trained RandomForestClassifier (trained on AM2 synthetic data)
and produces a comprehensive set of SHAP-based feature importance plots.

Output folder:  reports/shap_importance/

Plots generated
---------------
1.  shap_bar_global.png                     – Mean |SHAP| bar chart (all classes)
2.  shap_beeswarm_global.png                – Beeswarm dot plot (mean SHAP, all classes)
3.  shap_heatmap.png                        – SHAP heatmap (samples × features)
4.  shap_bar_class_<n>_<name>.png          – Per-class mean |SHAP| bar chart  (×6)
5.  shap_beeswarm_class_<n>_<name>.png     – Per-class beeswarm                (×6)
6.  shap_dependence_<feature>.png          – Dependence plots for top-5 features
7.  shap_waterfall_severe_souring.png       – Waterfall for one souring sample
8.  shap_decision_class_<n>_<name>.png     – Decision plot (30 samples/class)   (×6)
9.  shap_feature_importance.csv            – Numeric SHAP table

SHAP array shape from sklearn RF: (n_samples, n_features, n_classes)

IMPORTANT CAVEATS
-----------------
* Trained on SYNTHETIC AM2 simulation data — NOT real plant data.
* SHAP values reflect the model's logic on that synthetic data only.
* Do NOT interpret as experimentally validated causal drivers.

References
----------
Lundberg & Lee (2017). A unified approach to interpreting model predictions.
NeurIPS 30.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
# Must be on sys.path so pickled src.* classes can unpickle
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODEL_PATH = ROOT / "models" / "clf_randomforest.pkl"
DATA_PATH  = ROOT / "data" / "synthetic" / "am2_synthetic_labelled.csv"
OUT_DIR    = ROOT / "reports" / "shap_importance"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = {
    0: "Normal",
    1: "Overloading",
    2: "Early Acidification",
    3: "High VFA",
    4: "Severe Souring",
    5: "Recovery",
}
CLASS_COLOURS = ["#2196F3", "#FF9800", "#F44336", "#9C27B0", "#795548", "#4CAF50"]

FEAT_LABELS = {
    "S1_g_COD_L":       "S₁ – Substrate (g COD/L)",
    "X1_g_VS_L":        "X₁ – Acidogens (g VS/L)",
    "S2_mmol_L":        "S₂ – VFA (mmol/L)",
    "X2_g_VS_L":        "X₂ – Methanogens (g VS/L)",
    "q_CH4_mmol_L_d":   "q_CH₄ (mmol/L/d)",
    "q_CH4_L_L_d":      "q_CH₄ (L/L/d)",
    "vfa_mgl":          "VFA (mg/L)",
    "alkalinity_mgl":   "Alkalinity (mg/L)",
    "pH":               "pH",
    "D_per_day":        "Dilution rate D (d⁻¹)",
    "sim_fos_tac_proxy":"Simulated FOS/TAC proxy",
}

plt.rcParams.update({
    "figure.dpi":        150,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "font.size":         11,
    "axes.titlesize":    13,
})


def _save(fig: plt.Figure, name: str) -> None:
    path = OUT_DIR / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] {path.relative_to(ROOT)}")


def _safe(name: str) -> str:
    return name.replace(" ", "_").replace("/", "_")


# ── Load ───────────────────────────────────────────────────────────────────────
print("\n=== SHAP Feature Importance Analysis ===")
print(f"Output: {OUT_DIR.relative_to(ROOT)}\n")

rf = joblib.load(MODEL_PATH)
print(f"Model  : {type(rf).__name__}  |  n_estimators={rf.n_estimators}  |  classes={rf.classes_}")

df = pd.read_csv(DATA_PATH)
FEATURES      = list(rf.feature_names_in_)
display_names = [FEAT_LABELS.get(f, f) for f in FEATURES]
X = df[FEATURES].dropna().reset_index(drop=True)
y = df.loc[X.index, "label"].astype(int).reset_index(drop=True)
X_disp = X.copy(); X_disp.columns = display_names
n_feat   = len(FEATURES)
n_cls    = len(CLASS_NAMES)
print(f"Samples: {len(X)}, Features: {n_feat}, Classes: {n_cls}\n")

# ── SHAP values ───────────────────────────────────────────────────────────────
print("Computing SHAP values via TreeExplainer …")
explainer = shap.TreeExplainer(rf)
sv_3d = explainer.shap_values(X)   # shape: (n_samples, n_features, n_classes)
ev    = explainer.expected_value    # shape: (n_classes,)
print(f"  sv_3d.shape = {sv_3d.shape}  (samples × features × classes)\n")

# Helpers to slice per-class
def sv_cls(c: int) -> np.ndarray:
    """Return (n_samples, n_features) for class c."""
    return sv_3d[:, :, c]

# Mean SHAP per feature averaged across all classes
mean_abs_global = np.abs(sv_3d).mean(axis=(0, 2))   # (n_features,)
order_global    = np.argsort(mean_abs_global)[::-1]

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  1. Global mean |SHAP| bar chart
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("Plot 1 : Global bar chart …")
fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.barh(
    [display_names[i] for i in order_global],
    mean_abs_global[order_global],
    color="#1565C0", edgecolor="white", linewidth=0.4,
)
ax.set_xlabel("Mean |SHAP value|  (average impact on model output)")
ax.set_title("Global Feature Importance — Random Forest (6-Class)\n"
             "AM2 Synthetic Data · All Classes Combined", pad=10)
ax.invert_yaxis()
ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=9)
fig.tight_layout()
_save(fig, "shap_bar_global.png")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  2. Global beeswarm (mean SHAP across classes)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("Plot 2 : Global beeswarm …")
sv_mean = sv_3d.mean(axis=2)   # (n_samples, n_features)
shap.summary_plot(sv_mean, X_disp, plot_type="dot", show=False,
                  color_bar=True, max_display=11)
plt.title("SHAP Beeswarm — All Classes (Mean SHAP)\nAM2 Synthetic Data", pad=10)
plt.tight_layout()
_save(plt.gcf(), "shap_beeswarm_global.png")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  3. SHAP heatmap (subsample)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("Plot 3 : Heatmap …")
rng = np.random.default_rng(42)
idx = rng.choice(len(X), min(200, len(X)), replace=False)
sv_sub = sv_mean[idx]   # (200, n_feat)
lim = np.percentile(np.abs(sv_sub), 95)

fig, ax = plt.subplots(figsize=(13, 7))
im = ax.imshow(sv_sub.T, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
ax.set_yticks(range(n_feat))
ax.set_yticklabels(display_names, fontsize=9)
ax.set_xlabel("Sample index (random subsample of 200)")
ax.set_title("SHAP Value Heatmap — Features × Samples\n"
             "(Mean SHAP across classes, AM2 Synthetic Data)", pad=10)
plt.colorbar(im, ax=ax, label="SHAP value")
fig.tight_layout()
_save(fig, "shap_heatmap.png")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  4 & 5. Per-class bar + beeswarm
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("Plots 4 & 5 : Per-class bar + beeswarm …")
for c in range(n_cls):
    lbl   = CLASS_NAMES[c]
    sv_c  = sv_cls(c)                             # (n, f)
    ma    = np.abs(sv_c).mean(axis=0)             # (f,)
    oc    = np.argsort(ma)[::-1]
    col   = CLASS_COLOURS[c % len(CLASS_COLOURS)]

    # bar
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh([display_names[i] for i in oc], ma[oc],
                   color=col, edgecolor="white", linewidth=0.4)
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title(f"Feature Importance — Class {c}: {lbl}\nAM2 Synthetic Data", pad=10)
    ax.invert_yaxis()
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=9)
    fig.tight_layout()
    _save(fig, f"shap_bar_class_{c}_{_safe(lbl)}.png")

    # beeswarm
    shap.summary_plot(sv_c, X_disp, plot_type="dot", show=False,
                      color_bar=True, max_display=11)
    plt.title(f"SHAP Beeswarm — Class {c}: {lbl}\nAM2 Synthetic Data", pad=10)
    plt.tight_layout()
    _save(plt.gcf(), f"shap_beeswarm_class_{c}_{_safe(lbl)}.png")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  6. Dependence plots — top-5 global features
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("Plot 6 : Dependence plots (top-5) …")
for fi in order_global[:5]:
    feat     = FEATURES[fi]
    feat_lbl = FEAT_LABELS.get(feat, feat)
    fig, ax  = plt.subplots(figsize=(8, 5))
    shap.dependence_plot(fi, sv_mean, X_disp, ax=ax, show=False,
                         dot_size=25, alpha=0.7)
    ax.set_title(f"SHAP Dependence — {feat_lbl}\n"
                 "(Mean SHAP, AM2 Synthetic Data)", pad=10)
    ax.set_xlabel(feat_lbl)
    ax.set_ylabel(f"SHAP value for\n{feat_lbl}")
    fig.tight_layout()
    _save(fig, f"shap_dependence_{_safe(feat)}.png")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  7. Waterfall — most-souring sample
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("Plot 7 : Waterfall (Severe Souring sample) …")
SOURING = 4
sv_s    = sv_cls(SOURING)
best    = int(np.argmax(sv_s.sum(axis=1)))

expl = shap.Explanation(
    values       = sv_s[best],
    base_values  = float(ev[SOURING]),
    data         = X_disp.iloc[best].values,
    feature_names= display_names,
)
shap.waterfall_plot(expl, max_display=11, show=False)
plt.title(f"SHAP Waterfall — Sample #{best} (Class 4: Severe Souring)\n"
          "AM2 Synthetic Data", pad=10)
plt.tight_layout()
_save(plt.gcf(), "shap_waterfall_severe_souring.png")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  8. Decision plots — 30 random samples per class
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("Plot 8 : Decision plots …")
rng2 = np.random.default_rng(0)
for c in range(n_cls):
    lbl      = CLASS_NAMES[c]
    mask     = np.where(y == c)[0]
    if len(mask) == 0:
        continue
    sel      = rng2.choice(mask, min(30, len(mask)), replace=False)
    sv_sel   = sv_cls(c)[sel]
    base     = float(ev[c])

    shap.decision_plot(base, sv_sel, X_disp.iloc[sel],
                       feature_names=display_names, show=False,
                       auto_size_plot=False)
    plt.title(f"SHAP Decision Plot — Class {c}: {lbl}\n"
              f"({len(sel)} samples, AM2 Synthetic Data)", pad=10)
    plt.tight_layout()
    _save(plt.gcf(), f"shap_decision_class_{c}_{_safe(lbl)}.png")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  9. Numeric SHAP table
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("Saving numeric table …")
rows = []
for c in range(n_cls):
    sv_c = sv_cls(c)
    for fi, feat in enumerate(FEATURES):
        rows.append({
            "class_id":      c,
            "class_name":    CLASS_NAMES[c],
            "feature":       feat,
            "feature_label": FEAT_LABELS.get(feat, feat),
            "mean_abs_shap": float(np.abs(sv_c[:, fi]).mean()),
            "mean_shap":     float(sv_c[:, fi].mean()),
            "std_shap":      float(sv_c[:, fi].std()),
        })
shap_df = pd.DataFrame(rows).sort_values(["class_id", "mean_abs_shap"],
                                          ascending=[True, False])
csv_path = OUT_DIR / "shap_feature_importance.csv"
shap_df.to_csv(csv_path, index=False)
print(f"  [saved] {csv_path.relative_to(ROOT)}")

# ── Global ranking printout ────────────────────────────────────────────────────
print("\n=== Global Feature Ranking (mean |SHAP| across all classes) ===")
g = (shap_df.groupby(["feature", "feature_label"])["mean_abs_shap"]
     .mean().reset_index()
     .sort_values("mean_abs_shap", ascending=False))
for _, r in g.iterrows():
    print(f"  {r['feature_label']:<42s}  {r['mean_abs_shap']:.5f}")

total = len(list(OUT_DIR.iterdir()))
print(f"\n✅  Done — {total} files in reports/shap_importance/")
