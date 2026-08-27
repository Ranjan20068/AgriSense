"""Unified Multi-Hazard Early Warning & Decision Support Synthesizer for AgriSense."""


def synthesize_early_warning(study_area, weather, satellite, satellite_trajectory,
                             crop_stress_ml, disease_risk, pest_risk, water_stress):
    """Synthesize 4 hazard dimensions + temporal satellite trajectory into explainable advisories."""
    crop_name = study_area.get("crop_label") or study_area.get("crop_name") or "Crop"
    location_name = study_area.get("name") or "Study Area"

    # 1. Extract Scores
    d_score = float(disease_risk.get("disease_risk_score", 0.0))
    w_score = float(water_stress.get("water_stress_score", 0.0))
    p_score = float(pest_risk.get("pest_risk_score", 0.0))

    # Map ML stress class to numeric equivalent
    ml_pred = (crop_stress_ml.get("prediction") if crop_stress_ml else "healthy") or "healthy"
    if ml_pred == "high_stress":
        ml_score = 85.0
    elif ml_pred == "low_stress":
        ml_score = 45.0
    else:
        ml_score = 15.0

    # 2. Composite Risk Calculation (Weighted Multi-Hazard Index)
    composite_risk = round(
        (d_score * 0.30) + (w_score * 0.30) + (p_score * 0.20) + (ml_score * 0.20), 1
    )

    # 3. Determine Dominant Primary Hazard
    hazards = [
        ("Disease Favourability", d_score, disease_risk.get("primary_disease", "Foliar Disease")),
        ("Root-Zone Water Deficit", w_score, water_stress.get("soil_water_status", "Soil Moisture")),
        ("Pest Climate Suitability", p_score, pest_risk.get("primary_pest", "Insect Pests")),
        ("Vegetative Canopy Stress", ml_score, f"Spectral ML Class: {ml_pred.replace('_', ' ').title()}"),
    ]
    hazards_sorted = sorted(hazards, key=lambda x: x[1], reverse=True)
    primary_hazard_name, primary_hazard_score, primary_hazard_detail = hazards_sorted[0]

    # 4. Trajectory State Integration
    traj = satellite_trajectory or (satellite.get("trajectory") if satellite else None) or {}
    traj_state = traj.get("trajectory_state", "STABLE")
    delta_ndvi = traj.get("delta_ndvi", 0.0)
    pass_count = traj.get("pass_count", 1)
    days_elapsed = traj.get("days_elapsed", 1)

    # 5. Alert Severity Level
    if composite_risk >= 65.0 or (d_score >= 70.0 and traj_state in ("RISING", "HIGH")):
        alert_level = "Severe"
        alert_badge = "🔴 SEVERE RISK"
    elif composite_risk >= 45.0 or traj_state == "RISING" or d_score >= 50.0 or w_score >= 50.0:
        alert_level = "Elevated"
        alert_badge = "🟠 ELEVATED RISK"
    elif composite_risk >= 25.0 or traj_state == "WATCH":
        alert_level = "Guarded"
        alert_badge = "🟡 GUARDED (WATCH)"
    else:
        alert_level = "Low"
        alert_badge = "🟢 LOW RISK (STABLE)"

    # 6. Structured Explainability: WHAT IS HAPPENING?
    if alert_level in ("Severe", "Elevated"):
        what = (
            f"Active {alert_level.lower()} early warning for {crop_name} in {location_name}. "
            f"The primary driver is {primary_hazard_name} ({primary_hazard_detail}) with a risk index of {primary_hazard_score:.0f}%. "
            f"Temporal satellite analysis indicates a '{traj_state}' trajectory over the last {days_elapsed} days."
        )
    elif alert_level == "Guarded":
        what = (
            f"Guarded monitoring condition for {crop_name} in {location_name}. "
            f"Mild environmental fluctuations or slight canopy changes detected; overall risk index is {composite_risk:.0f}%."
        )
    else:
        what = (
            f"Favourable growing conditions for {crop_name} in {location_name}. "
            f"All four agro-climatic hazard pillars are within safe operational limits."
        )

    # 7. Structured Explainability: WHY DO WE THINK THIS? (Evidence Trail)
    evidence_trail = []

    # Satellite evidence
    if satellite and satellite.get("ndvi") is not None:
        obs_date = satellite.get("observation_date", "recent")
        ndvi_val = satellite.get("ndvi", 0.0)
        health = satellite.get("crop_health", "Normal")
        sat_line = f"🛰️ Satellite: Sentinel-2 L2A on {obs_date} recorded NDVI = {ndvi_val:.3f} ({health})."
        if pass_count > 1:
            sat_line += f" Multi-date trajectory: ΔNDVI = {delta_ndvi:+.3f} across {pass_count} cloud-free passes."
        evidence_trail.append(sat_line)

    # Weather & microclimate evidence
    if weather and weather.get("temperature_c") is not None:
        temp = weather.get("temperature_c")
        rh = weather.get("humidity_percent")
        vpd = weather.get("vpd_kpa")
        rain_24h = weather.get("daily_rainfall_mm") or weather.get("precipitation_mm") or 0.0
        weather_line = f"🌦️ Weather: Temperature {temp:.1f}°C, Relative Humidity {rh:.0f}%, VPD {vpd if vpd is not None else '-'} kPa, 24h Rain {rain_24h:.1f} mm."
        evidence_trail.append(weather_line)

    # Soil evidence
    if water_stress and water_stress.get("rootzone_moisture_m3_m3") is not None:
        sm_val = water_stress.get("rootzone_moisture_m3_m3")
        status = water_stress.get("soil_water_status")
        cwsi_val = water_stress.get("cwsi", 0.0)
        evidence_trail.append(f"💧 Soil: Root-zone moisture {sm_val:.3f} m³/m³ (CWSI: {cwsi_val:.2f}) — {status}.")

    # ML Spectral evidence
    if crop_stress_ml and crop_stress_ml.get("prediction"):
        pred = crop_stress_ml["prediction"].replace("_", " ").title()
        conf = crop_stress_ml.get("confidence", 0.0)
        evidence_trail.append(f"🧠 Spectral AI: Random Forest baseline classified current bands as '{pred}' with {conf:.1%} confidence.")

    # Disease / Pest specific factors
    for factor in disease_risk.get("favourability_factors", [])[:2]:
        evidence_trail.append(f"🦠 Disease factor: {factor}.")
    for factor in pest_risk.get("conducive_factors", [])[:1]:
        evidence_trail.append(f"🐛 Pest factor: {factor}.")

    # 8. Structured Explainability: WHAT SHOULD BE DONE? (Role-Based Action Plans)
    farmer_actions = [
        disease_risk.get("advisory_tip"),
        water_stress.get("water_advisory"),
        pest_risk.get("pest_advisory"),
        "Perform visual scouting on 10 random plants across the plot, checking lower leaf surfaces and root crowns."
    ]
    # Filter out nulls
    farmer_actions = [a for a in farmer_actions if a and "unavailable" not in a.lower()]

    officer_actions = [
        f"Flag {study_area.get('taluka', 'district')} cluster on the Regional Risk Map as {alert_badge}.",
        f"Schedule a field verification visit for {study_area.get('name')} to confirm {primary_hazard_name}.",
        "Cross-reference microclimate station data with neighboring panchayat / KVK stations."
    ]

    expert_actions = [
        f"Review Sentinel-2 B04/B08/B05 reflectance curves for {study_area.get('name')} to check for spectral red-edge shifts.",
        f"Validate whether local microclimate triggers warrant an official ICAR / University Agro-Advisory broadcast.",
        "Inspect ground photos submitted via Quick Crop Check to verify pathogen identification."
    ]

    return {
        "composite_risk_score": composite_risk,
        "alert_level": alert_level,
        "alert_badge": alert_badge,
        "trajectory_state": traj_state,
        "primary_hazard": primary_hazard_name,
        "primary_hazard_score": primary_hazard_score,
        "what": what,
        "why": evidence_trail,
        "evidence_trail": evidence_trail,
        "farmer_actions": farmer_actions,
        "officer_actions": officer_actions,
        "expert_actions": expert_actions,
    }
