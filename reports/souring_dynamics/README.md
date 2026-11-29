# Anaerobic Digester Souring & Recovery Dynamics: Core Stability Graphs
**Folder:** `reports/souring_dynamics/`  
**Kinetic Engine:** Two-Step Acidogenesis-Methanogenesis (AM2) Model (Bernard et al., 2001)

This folder contains high-resolution scientific graphs depicting the biochemical transitions of an anaerobic digester experiencing organic overloading, severe acidification, reactor souring, and subsequent corrective recovery.

---

## Operating Phases Defined in the Graphs

All graphs are simulated over a continuous 140-day operational horizon divided into four distinct operational regimes:
* **Phase I: Normal Stable Operation (Days 0–25)**: Balanced acidogenesis and methanogenesis at nominal organic loading ($S_{1,in} = 10\text{ g COD/L}, D = 0.40\text{ d}^{-1}$).
* **Phase II: Organic Overloading (Days 25–60)**: Sudden influent COD step-up ($S_{1,in} = 28\text{ g COD/L}, D = 0.50\text{ d}^{-1}$). Acidogenesis outpaces methanogenesis, causing exponential volatile fatty acid (VFA) accumulation.
* **Phase III: Severe Souring Crisis (Days 60–85)**: Bicarbonate buffering capacity is depleted. The pH crashes below 6.0, triggering severe Haldane substrate inhibition of methanogenic archaea ($X_2$) and gas collapse.
* **Phase IV: Corrective Action & Recovery (Days 85–140)**: Emergency intervention via dilution reduction ($D \to 0.25\text{ d}^{-1}$), influent loading attenuation ($S_{1,in} \to 10\text{ g/L}$), and simulated alkalinity dosing ($\text{Alk}_{in} \to 32\text{ mmol/L}$). Buffer recovers, pH returns to neutral (7.2), VFAs are consumed, and methanogenesis fully re-establishes.

---

## Graph Descriptions

### 1. VFA vs. Time
* **File:** [`1_vfa_vs_time.png`](file:///c:/C++/anaerobic-digester-anomaly-detection/reports/souring_dynamics/1_vfa_vs_time.png) (205 KB)
* **X-Axis:** Time (days)
* **Y-Axis:** VFA Concentration ($\text{mg/L}$ as acetic acid equivalent)
* **Key Observations:**
  * Baseline VFA remains below the normal operating threshold ($<500\text{ mg/L}$).
  * Overloading triggers exponential acid accumulation, surpassing the early warning threshold ($1,000\text{ mg/L}$) and peaking at over $3,300\text{ mg/L}$.
  * Following corrective feed attenuation and pH buffering, methanogens consume the accumulated VFAs, stabilizing back down to baseline levels ($<150\text{ mg/L}$).

### 2. pH vs. Time
* **File:** [`2_ph_vs_time.png`](file:///c:/C++/anaerobic-digester-anomaly-detection/reports/souring_dynamics/2_ph_vs_time.png) (166 KB)
* **X-Axis:** Time (days)
* **Y-Axis:** pH (-)
* **Key Observations:**
  * Initial healthy neutral pH ($\sim 7.1$).
  * Progressive acid accumulation overcomes buffering capacity, causing pH to slip below the stability limit ($6.8$), enter the warning zone ($<6.5$), and plummet to an acidic trough ($<5.2$).
  * Alkaline dosing neutralizes free acids, driving pH back into the optimal methanogenic growth range ($7.0\text{--}7.3$).

### 3. Alkalinity vs. Time
* **File:** [`3_alkalinity_vs_time.png`](file:///c:/C++/anaerobic-digester-anomaly-detection/reports/souring_dynamics/3_alkalinity_vs_time.png) (194 KB)
* **X-Axis:** Time (days)
* **Y-Axis:** Total Alkalinity ($\text{mg/L}$ as $\text{CaCO}_3$)
* **Key Observations:**
  * Illustrates the depletion of buffering capacity as accumulated fatty acids react with bicarbonate ions ($1:1$ stoichiometric consumption).
  * Buffering drops from an initial $\sim 1,150\text{ mg/L}$ down to near exhaustion ($<100\text{ mg/L}$), rendering the digester completely vulnerable to rapid pH collapse.
  * Corrective dosing restores buffering capacity to robust protective levels ($>1,400\text{ mg/L}$).

### 4. Methane Production vs. Time
* **File:** [`4_methane_production_vs_time.png`](file:///c:/C++/anaerobic-digester-anomaly-detection/reports/souring_dynamics/4_methane_production_vs_time.png) (198 KB)
* **X-Axis:** Time (days)
* **Y-Axis:** Volumetric Methane Production Rate ($q_{\text{CH}_4}$, $L_{\text{CH}_4} / (L_{\text{reactor}} \cdot \text{day})$)
* **Key Observations:**
  * Shows an initial surge in gas production as acidogens produce substrate, followed by a precipitous collapse ($q_{\text{CH}_4} \to 0.10\text{ L/L/d}$) as methanogen biomass ($X_2$) is inhibited and washed out.
  * Following chemical stabilization, the surviving methanogenic population recovers and gas generation rebounds back to design capacity ($>0.70\text{ L/L/d}$).

---

## 5. Synchronized 4-in-1 Dashboard
* **File:** [`0_combined_souring_dynamics_dashboard.png`](file:///c:/C++/anaerobic-digester-anomaly-detection/reports/souring_dynamics/0_combined_souring_dynamics_dashboard.png) (281 KB)
* Combines all four graphs into a single synchronized panel sharing the identical time axis, illustrating the exact biochemical coupling between acid accumulation, buffer exhaustion, pH crash, and biogas collapse.

## Data Source
* Raw numerical values for these curves are stored in [`souring_dynamics_simulation.csv`](file:///c:/C++/anaerobic-digester-anomaly-detection/reports/souring_dynamics/souring_dynamics_simulation.csv).

