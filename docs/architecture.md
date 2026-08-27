# AgriSense: System Architecture

## Maharashtra Agricultural Early Warning & Multi-Stakeholder Decision Support System

```text
                                      🌾 REAL FARM / FIELD
                                                │
       ┌────────────────────────────────────────┼────────────────────────────────────────┐
       │                                        │                                        │
       ▼                                        ▼                                        ▼
 🛰️ SENTINEL-2 L2A                      🌦️ OPEN-METEO WEATHER                    💧 SOIL / ROOT ZONE
 (10m Multispectral COG)               (Hourly & Daily Reanalysis)             (ERA5-Land + Soil Profile)
  • B02, B03, B04, B05, B08             • Temperature & Relative Humidity       • Layer 1: 0–7 cm Moisture
  • NDVI & NDRE Indices                 • Rainfall & Evapotranspiration (ET₀)   • Layer 2: 7–28 cm Moisture
  • Multi-Date NDVI Trajectory          • Vapor Pressure Deficit (VPD)          • Soil Temperature (0–6 cm)
  • Vegetation Velocity (ΔNDVI)         • Consecutive Dry/Wet Spells            • pH & NPK (Lab/Regional Base)
       │                                        │                                        │
       └────────────────────────────────────────┼────────────────────────────────────────┘
                                                │
                                                ▼
                                    📋 UNIFIED FIELD PROFILE
                          (Spatial, Temporal, Crop Phenology, & Soil Data)
                                                │
                                                ▼
                                    🧠 CORE AI / ML ENGINES
       ┌────────────────────────────────────────┼────────────────────────────────────────┐
       ▼                                        ▼                                        ▼
 CROP STRESS ENGINE                       DISEASE RISK ENGINE                       PEST RISK ENGINE
 • Spectral Baseline RF (200 trees)       • ICAR-NRCG Epidemiological Models       • Pest Degree-Day Model
 • Canopy Chlorophyll Loss                • Microclimate Favourability (RH+Temp)   • Heat/Humidity Stress Index
 • Crop Water Stress Index (CWSI)         • Fungal Spore Germination Windows       • Canopy Decay Acceleration
       │                                        │                                        │
       └────────────────────────────────────────┼────────────────────────────────────────┘
                                                │
                                                ▼
                                    ⏳ TEMPORAL ANALYSIS ENGINE
                           (7 to 90-Day Trend & Rate-of-Change Analysis)
                                                │
                                                ▼
                                    📈 RISK TRAJECTORY MODEL
                             (STABLE / WATCH / RISING / HIGH)
                                                │
                                                ▼
                                   🚨 EARLY WARNING SYSTEM (EWS)
                         (Explainable: WHAT, WHY, and ACTION PLANS)
                                                │
       ┌────────────────────────────────────────┼────────────────────────────────────────┐
       │                                        │                                        │
       ▼                                        ▼                                        ▼
 👨‍🌾 FARMER                              🧑‍💼 EXTENSION OFFICER                     🔬 AGRICULTURAL EXPERT
 ─────────────────────────              ─────────────────────────                ─────────────────────────
 • Plain-language alert                 • Cluster hotspot triage                 • Spectral curve analytics
 • Actionable prevention                • Priority farm assignment               • Epidemiological verification
 • Quick Crop Check (Vision AI)         • On-ground inspection queue             • Policy & regional advisory
       │                                        │                                        │
       ▼                                        ▼                                        ▼
 PREVENTIVE ACTION                      FIELD VERIFICATION                       VALIDATION & ADVISORY
 (Drip, spray, canopy care)             (Ground-truth logging)                   (Broadcast to ecosystem)
```

---

## 📷 Quick Crop Check Subsystem (On-Ground Diagnostics)

```text
Farmer Smartphone Photo
        ↓
Visual Feature Extraction (Color moments, HSV histograms, spatial edge gradients)
        ↓
Interpretable Classifier (Random Forest trained on PlantVillage CC BY-SA dataset)
        ↓
Visual Symptom Probability (e.g. Grape Leaf Blight: 92%)
        ↓
Multi-Modal Context Fusing (Live Sentinel-2 NDVI + ICAR Microclimate Risk + Root-Zone Moisture)
        ↓
Fused Assessment: "Visual symptom corroborated by high microclimate disease favourability"
        ↓
Targeted Treatment Protocol (Chemical dosage, biological agents, and cultural hygiene)
```

---

## Multi-Stakeholder Dashboard Structure

1. **👨‍🌾 Farmer Portal (11 Views):**
   - `Overview`: Composite health index, active early warnings, action checklist.
   - `Crop Health`: Canopy vigor gauge, chlorophyll state, healthy vs. stressed breakdown.
   - `Satellite`: 10m True-Color RGB window, B04/B08/B05 reflectance, NDVI heatmap, multi-date trajectory.
   - `Weather`: 6 weather parameters, 14-day history dual-axis chart, spray window guidance.
   - `Soil & Sensors`: Surface & root-zone moisture meters, CWSI water deficit scale.
   - `Quick Crop Check`: Photo upload / sample leaf selector, visual AI diagnosis, context fusion.
   - `Pest & Disease`: ICAR Downy Mildew / Powdery Mildew models, insect suitability index.
   - `Early Warnings`: Structured 3-part explainable alerts (WHAT, WHY, ACTIONS).
   - `Recommendations`: Action items with chemical, biological, and cultural protocols.
   - `My Field`: Field metadata and PyDeck geofence boundary map.
   - `History`: 90-day multi-date observation logs.

2. **🧑‍💼 Extension Officer Portal (7 Views):**
   - `Regional Overview`: District summary, total monitored acreage, high-risk farm count.
   - `Risk Map`: Interactive PyDeck geospatial map across Maharashtra study clusters.
   - `Hotspots`: Cluster detection of localized disease and drought spread.
   - `Priority Farms`: Ranked triage table sorted by risk score and NDVI drop rate.
   - `Field Inspections`: Ground inspection logger with GPS and field notes.
   - `Cases`: Farmer-submitted Quick Crop Check cases awaiting officer review.
   - `Escalations`: Workflow to escalate severe outbreaks to university scientists.

3. **🔬 Agricultural Expert Portal (8 Views):**
   - `Expert Dashboard`: State-level overview and review queue.
   - `High-Risk Cases`: Filtered view of severe multi-source risk alignments.
   - `Uncertain Cases`: Borderline visual scan or spectral divergence review.
   - `Emerging Hotspots`: Multi-district predictive disease trajectory.
   - `AI Evidence`: Live model execution flowchart, feature importances bar chart, held-out confusion matrix.
   - `Officer Reports`: Verification logs submitted by field officers.
   - `Expert Validation`: Tool to confirm, adjust, or override AI diagnoses.
   - `Advisories`: Regional agro-advisory broadcast tool (SMS / App push).
