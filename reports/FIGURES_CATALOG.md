# Real Graphs and Figures Catalog
## Advanced Machine Learning for Early Anomaly Detection in Anaerobic Digesters
**Location:** `reports/figures/` and `reports/shap_importance/`

All figures below are generated directly from the Python implementation using actual experimental data, mechanistic AM2 differential equation solutions, and trained ML pipelines.

---

## 1. AM2 Mechanistic Kinetic Simulation Graphs

| Filename | Description & Scientific Significance |
|---|---|
| [`am2_scenarios_overview.png`](file:///c:/C++/anaerobic-digester-anomaly-detection/reports/figures/am2_scenarios_overview.png) | **5-Scenario Comparative Time Courses**: Multi-panel dynamics of Substrate $S_1$, Biomass $X_1$ (acidogens) & $X_2$ (methanogens), VFA $S_2$, pH, and Methane rate $q_{CH4}$ across Scenarios A (Normal), B (Overloading), C (Severe Souring), D (Recovery via Alkalinity), and E (Mild Stress). |
| [`am2_souring_mechanisms_detail.png`](file:///c:/C++/anaerobic-digester-anomaly-detection/reports/figures/am2_souring_mechanisms_detail.png) | **Mechanism of Reactor Souring**: 4-panel breakdown comparing Normal vs Severe Souring vs Recovery. Illustrates VFA accumulation (>2,000 mg/L), methanogenic biomass washout ($X_2 \to 0$), pH crash (<6.5), and volumetric methane collapse. |
| [`am2_fos_tac_warning_bands.png`](file:///c:/C++/anaerobic-digester-anomaly-detection/reports/figures/am2_fos_tac_warning_bands.png) | **Simulated FOS/TAC Stability Bands**: Color-coded early warning thresholds (<0.23 Underfed, 0.23–0.30 Optimal, 0.30–0.40 Early Warning, 0.40–1.00 High Risk, >1.00 Souring) mapped onto Souring vs. Recovery scenarios. |
| [`am2_mpc_control_comparison.png`](file:///c:/C++/anaerobic-digester-anomaly-detection/reports/figures/am2_mpc_control_comparison.png) | **Simulated Model Predictive Control (MPC)**: Baseline uncontrolled souring vs. MPC-controlled stabilization trajectory, showing dynamic feed rate attenuation ($D(t)$), VFA suppression, and methane recovery. |

---

## 2. Real-World Sensor & Laboratory Time-Series

| Filename | Description & Scientific Significance |
|---|---|
| [`ts_pilot_d1_d2_comprehensive.png`](file:///c:/C++/anaerobic-digester-anomaly-detection/reports/figures/ts_pilot_d1_d2_comprehensive.png) | **Pilot D1 vs. D2 309-Day Operational History**: 6-panel aligned time series: daily biogas ($m^3/d$), pH (masking the 2020-01-14 probe fault), VFA ($mg/L$), Alkalinity (masking suspect D1 baseline <500 mg/L), recomputed VA/Alk ratio with the 0.30 threshold, and CCR / temperature (°C). Explicitly highlights the May–June 2020 real souring event. |
| [`ts_full_scale_industrial_monitoring.png`](file:///c:/C++/anaerobic-digester-anomaly-detection/reports/figures/ts_full_scale_industrial_monitoring.png) | **Full-Scale Industrial Digester 326-Day Operations**: Biogas generation showing operational regime shifts (mean ~5,600 $m^3/d$), operating temperature (°C), CCR sensors, and Hydraulic Detention Time (HRT). |
| [`ts_stability_indicators.png`](file:///c:/C++/anaerobic-digester-anomaly-detection/reports/figures/ts_stability_indicators.png) | **Combined System Stability Indicators**: Overlaid trajectories of pH, VFA, Alkalinity, VA/Alk, and Biogas across all reactors. |
| [`ts_full_biogas.png`](file:///c:/C++/anaerobic-digester-anomaly-detection/reports/figures/ts_full_biogas.png) | **Full-Scale Industrial Biogas Time Series**: Highlighting the level shifts and operating intervals. |

---

## 3. Data Audit & Missing-Value Heatmaps

| Filename | Description & Scientific Significance |
|---|---|
| [`missing_values_comprehensive_heatmap.png`](file:///c:/C++/anaerobic-digester-anomaly-detection/reports/figures/missing_values_comprehensive_heatmap.png) | **Comparative Chronological Missingness Matrix**: Side-by-side heatmaps of Pilot vs. Full-Scale Digester datasets, illustrating the contrast between uninterrupted online sensors (green) and intermittent lab assays (orange). |
| [`missing_values_sparsity_ranking.png`](file:///c:/C++/anaerobic-digester-anomaly-detection/reports/figures/missing_values_sparsity_ranking.png) | **Measurement Sparsity Audit**: Horizontal bar chart ranking percentage missingness by variable. Clearly shows continuous sensors (0–4% missing) vs. off-line laboratory titrations (35–94% missing). |
| [`missing_pilot.png`](file:///c:/C++/anaerobic-digester-anomaly-detection/reports/figures/missing_pilot.png) | **Pilot Campaign Missing Data Pattern**: Complete column-by-column missing value heatmap for `sensor_ad_pilot_merged.csv`. |
| [`missing_full_digester.png`](file:///c:/C++/anaerobic-digester-anomaly-detection/reports/figures/missing_full_digester.png) | **Full-Scale Digester Missing Data Pattern**: Column-by-column missingness in `sensor_ad_full_scale_digester_ccr.csv`. |
| [`missing_full_wwc.png`](file:///c:/C++/anaerobic-digester-anomaly-detection/reports/figures/missing_full_wwc.png) | **Full-Scale WWC Feed Stream Missingness**: Missingness in `sensor_ad_full_scale_wwc_ccr.csv`. |

---

## 4. Biogas Prediction & Regression Benchmarks

| Filename | Description & Scientific Significance |
|---|---|
| [`biogas_regression_benchmark_comparison.png`](file:///c:/C++/anaerobic-digester-anomaly-detection/reports/figures/biogas_regression_benchmark_comparison.png) | **Model Evaluation Benchmark**: Grouped bar charts comparing MAE across Persistence Baseline, Mean Baseline, Linear Regression, Random Forest, Gradient Boosting, and HistGB for Pilot D1, Pilot D2, and Full-Scale systems. |
| [`biogas_regression_process_vs_ar_impact.png`](file:///c:/C++/anaerobic-digester-anomaly-detection/reports/figures/biogas_regression_process_vs_ar_impact.png) | **Autoregressive Feedback Effect**: Side-by-side comparison of MAE and $R^2$ showing the dramatic performance improvement when yesterday's biogas observation ($y[t-1]$) is added to process features. |
| [`biogas_rolling_origin_cv_analysis.png`](file:///c:/C++/anaerobic-digester-anomaly-detection/reports/figures/biogas_rolling_origin_cv_analysis.png) | **5-Fold Expanding Window Cross-Validation**: Visualizes why persistence remains the most resilient predictor across operational level shifts and regime drifts. |
| [`pred_biogas_pilot_D1.png`](file:///c:/C++/anaerobic-digester-anomaly-detection/reports/figures/pred_biogas_pilot_D1.png) | **Pilot D1 Observed vs. Predicted Biogas**: Chronological test-block overlay of actual vs. Random Forest predictions. |
| [`pred_biogas_pilot_D2.png`](file:///c:/C++/anaerobic-digester-anomaly-detection/reports/figures/pred_biogas_pilot_D2.png) | **Pilot D2 Observed vs. Predicted Biogas**: Chronological test-block overlay of actual vs. Random Forest predictions. |
| [`pred_biogas_full_scale.png`](file:///c:/C++/anaerobic-digester-anomaly-detection/reports/figures/pred_biogas_full_scale.png) | **Full-Scale Observed vs. Predicted Biogas**: Chronological test-block overlay of actual vs. HistGB predictions. |
| [`fi_biogas_pilot_D1.png`](file:///c:/C++/anaerobic-digester-anomaly-detection/reports/figures/fi_biogas_pilot_D1.png) | **Pilot D1 Random Forest Feature Importance**: Impurity-based predictor rankings (Alkalinity, temp, CCR). |
| [`fi_biogas_pilot_D2.png`](file:///c:/C++/anaerobic-digester-anomaly-detection/reports/figures/fi_biogas_pilot_D2.png) | **Pilot D2 Random Forest Feature Importance**: Impurity-based predictor rankings (CCR, temperature, pH). |
| [`fi_biogas_full_scale.png`](file:///c:/C++/anaerobic-digester-anomaly-detection/reports/figures/fi_biogas_full_scale.png) | **Full-Scale Random Forest Feature Importance**: Impurity-based predictor rankings (CCR rolling averages, temp). |

---

## 5. Anomaly Detection Results

| Filename | Description & Scientific Significance |
|---|---|
| [`anomaly_detection_timeline_overlay.png`](file:///c:/C++/anaerobic-digester-anomaly-detection/reports/figures/anomaly_detection_timeline_overlay.png) | **Detector Signal vs. Measured Instability**: Dual-reactor timeline showing daily anomaly score signals from Isolation Forest, Local Outlier Factor (LOF), and One-Class SVM plotted directly against VA/Alk ratio and VFA surges. Demonstrates early warning detection during the May–June 2020 souring episode. |
| [`anomaly_detection_roc_pr_benchmark.png`](file:///c:/C++/anaerobic-digester-anomaly-detection/reports/figures/anomaly_detection_roc_pr_benchmark.png) | **ROC and Precision-Recall Curves**: Quantitative evaluation of Isolation Forest, LOF, and One-Class SVM against the chemical ground-truth proxy on Pilot D2 (AUCs up to 1.000). |
| [`anomaly_pilot_scores.png`](file:///c:/C++/anaerobic-digester-anomaly-detection/reports/figures/anomaly_pilot_scores.png) | **Pilot Score Distributions**: Raw anomaly score distributions across detectors. |

---

## 6. Supervised Classification & Transfer Experiment

| Filename | Description & Scientific Significance |
|---|---|
| [`classifier_performance_comparison.png`](file:///c:/C++/anaerobic-digester-anomaly-detection/reports/figures/classifier_performance_comparison.png) | **Class-Level Classification Benchmark**: F1-scores comparing Random Forest vs. Gradient Boosting across operating classes on the AM2 synthetic test set (highlighting F1 = 1.00 for Early Acidification). |
| [`classifier_transfer_pilot_timeline.png`](file:///c:/C++/anaerobic-digester-anomaly-detection/reports/figures/classifier_transfer_pilot_timeline.png) | **Synthetic-to-Real Transfer Experiment**: Synthetic-trained classifier applied to real Pilot plant data over time, comparing predicted operating states with measured VA/Alk and biogas generation. |

---

## 7. SHAP Explainability Suite (`reports/shap_importance/`)

27 plots and 1 CSV analyzing the internal decision mechanics of the Random Forest Classifier:
- `shap_bar_global.png`: Global mean |SHAP| feature ranking across all classes.
- `shap_beeswarm_global.png`: Beeswarm summary plot displaying impact and directional effect.
- `shap_heatmap.png`: Matrix heatmap of SHAP values across samples.
- `shap_bar_class_0_Normal.png` to `shap_bar_class_5_Recovery.png`: Per-class bar rankings.
- `shap_beeswarm_class_0_Normal.png` to `shap_beeswarm_class_5_Recovery.png`: Per-class beeswarm plots.
- `shap_dependence_*.png`: Top-5 feature dependence plots (`alkalinity_mgl`, `pH`, `X1`, `q_CH4`, `S2`).
- `shap_waterfall_severe_souring.png`: Individual instance explanation for a severe souring observation.
- `shap_decision_class_*.png`: Multi-sample decision paths per operating class.

