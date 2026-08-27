# AgriSense: Maharashtra Agricultural Early Warning & Decision Support System

AgriSense is an explainable, multi-hazard agricultural intelligence platform built for SIH. It combines **real Copernicus Sentinel-2 multispectral satellite time series**, **real Open-Meteo agro-meteorology**, **real ERA5-Land multi-layer root-zone soil moisture**, **real PlantVillage visual leaf diagnostics**, and **scientific ICAR epidemiological models** into actionable early warnings for **Farmers**, **Extension Officers**, and **Agricultural Experts**.

---

## 🌟 Core System Highlights

- **100% Real Public Data:** Zero simulated data, zero fabricated metrics. Uses open scientific repositories and government APIs requiring no private credentials or paid subscriptions.
- **Multi-Hazard Disaggregation:** Explicitly distinguishes between **Crop Stress**, **Disease Risk**, **Pest Risk**, and **Water Deficit**.
- **Genuine Temporal Risk:** Tracks multi-pass satellite canopy trajectories ($\Delta\text{NDVI}$ and slope) over 90–120 days to detect stress velocity (`STABLE`, `WATCH`, `RISING`, `HIGH`).
- **📷 Quick Crop Check (Vision AI & Context Fusion):** Farmers can photograph leaves to screen for early symptoms; the system cross-corroborates visual lesions with live field microclimate and satellite trends.
- **Explainable Decision Support:** Strict 3-part explainability standard: **WHAT IS HAPPENING**, **WHY DO WE THINK THIS (Evidence Trail)**, and **WHAT SHOULD BE DONE (Action Plans)**.
- **Role-Based Portals:** Specialized workspaces for **👨‍🌾 Farmers** (11 views), **🧑‍💼 Extension Officers** (7 views), and **🔬 Agricultural Experts** (8 views).

---

## 🗺️ Maharashtra Agricultural Study Hubs

The system includes preconfigured real-world agricultural study areas across Maharashtra's distinct agro-climatic zones:
1. **Niphad, Nashik District:** Grapes (*Thompson Seedless*) — Vulnerability: Downy Mildew (*Plasmopara viticola*), Powdery Mildew, Thrips.
2. **Raver, Jalgaon District:** Banana (*Grand Naine G9*) — Vulnerability: Sigatoka Leaf Spot, extreme heat stress ($>40^\circ\text{C}$), soil moisture deficit.
3. **Pandharpur, Solapur District:** Pomegranate (*Bhagwa*) — Vulnerability: Bacterial Blight (*Telya*), drought stress.
4. **Achalpur, Amravati District:** Soybean & Cotton (*JS-335 / Bt Cotton*) — Vulnerability: Kharif dry spells, Pink Bollworm.
5. **Karveer, Kolhapur District:** Sugarcane (*Co 86032*) — Vulnerability: Waterlogging, Red Rot.
6. **Maddur, Mandya District (Karnataka):** Retained as legacy fallback.

---

## 🛠️ Project Structure

```text
AgriSense/
├── config/
│   ├── study_areas.json              # Catalog of 5 Maharashtra agro-climatic locations + legacy
│   └── study_area.json               # Active study area pointer (default: Nashik)
├── dashboard/
│   └── dashboard_app.py              # 3-role Streamlit portal (26 dedicated views)
├── python_simulation/
│   ├── real_pipeline.py              # Automated real-data ingestion orchestrator (CLI)
│   ├── real_satellite.py             # Sentinel-2 L2A STAC search & COG pixel stream via rasterio
│   ├── open_meteo.py                 # Open-Meteo weather & multi-depth soil moisture/VPD
│   ├── disease_engine.py             # ICAR-NRCG epidemiological microclimate risk engine
│   ├── pest_engine.py                # Agro-meteorological insect suitability model
│   ├── water_stress_engine.py        # Physical Crop Water Stress Index (CWSI) calculator
│   ├── early_warning.py              # Multi-hazard explainable decision synthesizer
│   ├── real_ml.py                    # Spectral Random Forest trained on Zenodo CC-BY dataset
│   ├── vision_engine.py              # PlantVillage visual leaf symptom classifier
│   ├── vision_fusion.py              # Multi-modal visual + satellite + weather context fusion
│   └── ndvi.py                       # NDVI calculation and vegetation health classification
├── data/
│   └── real/
│       ├── latest_assessment.json    # Live enriched assessment payload
│       ├── plantvillage_subset/      # Real PlantVillage leaf image training samples
│       ├── sample_leaves/            # Curated real leaf test images (black_rot, esca, blight, healthy)
│       ├── satellite/observations.csv# Sentinel-2 time series cache
│       └── weather/latest.json       # Open-Meteo weather cache
├── outputs/
│   ├── crop_stress_model.pkl         # Trained spectral Random Forest model
│   ├── crop_stress_model_metadata.json # Held-out metrics & feature importances
│   ├── vision_leaf_model.pkl         # Trained visual leaf screening model
│   └── vision_leaf_metadata.json     # Vision classifier metadata
├── docs/
│   ├── architecture.md               # Complete system and data flow architecture
│   ├── phase-2-satellite.md          # Multispectral NDVI principles
│   └── phase-3-sensor-satellite-fusion.md # Multi-source fusion rules
└── requirements.txt                  # Python dependencies
```

---

## 🚀 Installation & Quick Start

### 1. Setup Environment
```bash
# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Train Real AI Models (One-Time Setup)
```bash
# Train spectral Random Forest on Zenodo CC-BY dataset
python python_simulation/real_ml.py

# Train visual leaf screening model on PlantVillage subset
python python_simulation/vision_engine.py
```

### 3. Run Real Ingestion Pipeline
```bash
# Ingest live data for Nashik Grapes
python python_simulation/real_pipeline.py --location nashik

# Other available Maharashtra locations:
# python python_simulation/real_pipeline.py --location jalgaon
# python python_simulation/real_pipeline.py --location solapur
# python python_simulation/real_pipeline.py --location amravati
# python python_simulation/real_pipeline.py --location kolhapur
```

### 4. Launch the Multi-Stakeholder Dashboard
```bash
streamlit run dashboard/dashboard_app.py
```
Open `http://localhost:8501` (or the local URL printed by Streamlit).

---

## 🧪 Testing & Demonstration Guide for SIH Judges

### Test 1: Quick Crop Check (Vision AI & Multi-Modal Fusion)
Run visual screening directly from the CLI or via the dashboard:
```bash
python python_simulation/vision_fusion.py --image data/real/sample_leaves/leaf_blight.jpg
```
*Expected Result:* Visual screening detects *Grape Leaf Blight* ($92\%$ confidence). Fusing with live Nashik weather (high humidity) and low NDVI produces a **SEVERE** corroborated early warning with targeted chemical and cultural treatments.

### Test 2: Explore Farmer Portal
- **Overview:** Review the active early warning banner and 4-hazard health dials.
- **Satellite:** View the 10m True-Color window with field crosshairs, Plotly NDVI heatmap, and multi-date trajectory plot.
- **Soil & Sensors:** Inspect surface vs. root-zone moisture meters and the Crop Water Stress Index ($\text{CWSI}$).

### Test 3: Explore Extension Officer Portal
- Switch role to **🧑‍💼 Extension Officer Portal** in the sidebar.
- Open **Risk Map** to view the interactive PyDeck map plotting Maharashtra study clusters.
- Open **Priority Farms** to see the triage ranking.
- Open **Field Inspections** to log a simulated on-ground inspection report.

### Test 4: Explore Agricultural Expert Portal
- Switch role to **🔬 Agricultural Expert Portal** in the sidebar.
- Open **AI Evidence** to inspect:
  - Live Model Execution Flowchart (`INPUT -> PREPROCESSING -> RANDOM FOREST -> PREDICT_PROBA() -> STRESS RISK`).
  - Actual Random Forest `feature_importances_` bar chart.
  - Held-out test metrics from the real Zenodo dataset.
- Open **Advisories** to test broadcasting an official regional advisory.

---

## 📜 Data Sources & Attribution

1. **Copernicus Sentinel-2 L2A:** European Space Agency (ESA) via Microsoft Planetary Computer STAC (CC BY-SA 3.0 IGO).
2. **Open-Meteo Weather & Soil:** ECMWF IFS & ERA5-Land Reanalysis (CC BY 4.0).
3. **PlantVillage Dataset:** Penn State University / David Hughes & Marcel Salathé (CC BY-SA 4.0).
4. **UAV Maize Multispectral Dataset:** Zenodo Record 19108517 (CC BY 4.0).
5. **Epidemiological Models:** ICAR-NRCG Pune / Nashik & ICAR-CICR Nagpur published research.
