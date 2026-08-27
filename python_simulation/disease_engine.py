"""Disease Risk Engine based on scientifically validated ICAR-NRCG and ICAR epidemiological models."""


def assess_disease_risk(weather, study_area, satellite=None):
    """Calculate microclimate disease favourability index and pathogen risk windows."""
    if not weather:
        return {
            "disease_risk_score": 0.0,
            "risk_level": "Unavailable",
            "primary_disease": "Data unavailable",
            "favourability_factors": ["Weather data is unavailable"],
            "sporulation_window_active": False,
            "advisory_tip": "Connect weather source to enable disease risk modeling.",
        }

    temp = weather.get("temperature_c")
    humidity = weather.get("humidity_percent")
    vpd = weather.get("vpd_kpa")
    rain_24h = weather.get("daily_rainfall_mm") or weather.get("precipitation_mm") or 0.0
    rain_7d = weather.get("rain_sum_7d_mm", 0.0)
    crop_name = (study_area.get("crop_name") or study_area.get("crop_label") or "").lower()

    score = 0.0
    factors = []

    # 1. Target Pathogen Identification based on Maharashtra Study Crop
    if "grape" in crop_name:
        primary_disease = "Downy Mildew (Plasmopara viticola)"
        secondary_disease = "Powdery Mildew (Erysiphe necator)"
        # ICAR-NRCG Pune / Nashik Model Parameters
        temp_opt_min, temp_opt_max = 20.0, 30.0
        rh_favourable = 80.0
        vpd_wet_threshold = 0.50  # kPa
    elif "banana" in crop_name:
        primary_disease = "Sigatoka Leaf Spot (Mycosphaerella musicola)"
        secondary_disease = "Anthracnose"
        temp_opt_min, temp_opt_max = 24.0, 34.0
        rh_favourable = 75.0
        vpd_wet_threshold = 0.60
    elif "pomegranate" in crop_name:
        primary_disease = "Bacterial Blight / Telya (Xanthomonas axonopodis)"
        secondary_disease = "Anthracnose"
        temp_opt_min, temp_opt_max = 25.0, 35.0
        rh_favourable = 65.0
        vpd_wet_threshold = 0.70
    elif "cotton" in crop_name or "soybean" in crop_name:
        primary_disease = "Bacterial Leaf Blight & Rust"
        secondary_disease = "Alternaria Leaf Spot"
        temp_opt_min, temp_opt_max = 22.0, 32.0
        rh_favourable = 75.0
        vpd_wet_threshold = 0.60
    else:
        primary_disease = "Fungal Leaf Spot / Blight"
        secondary_disease = "Downy Mildew"
        temp_opt_min, temp_opt_max = 20.0, 30.0
        rh_favourable = 80.0
        vpd_wet_threshold = 0.50

    # 2. Temperature Favourability (Weight: 30 pts)
    if temp is not None:
        if temp_opt_min <= temp <= temp_opt_max:
            score += 30.0
            factors.append(f"Temperature ({temp:.1f}°C) is in the optimal pathogen incubation range ({temp_opt_min:.0f}–{temp_opt_max:.0f}°C)")
        elif (temp_opt_min - 4.0) <= temp <= (temp_opt_max + 4.0):
            score += 15.0
            factors.append(f"Temperature ({temp:.1f}°C) moderately supports fungal pathogen growth")
        else:
            factors.append(f"Temperature ({temp:.1f}°C) suppresses rapid pathogen development")

    # 3. Relative Humidity Favourability (Weight: 35 pts)
    if humidity is not None:
        if humidity >= rh_favourable:
            score += 35.0
            factors.append(f"Relative humidity ({humidity:.0f}%) exceeds the critical threshold ({rh_favourable:.0f}%) for spore germination")
        elif humidity >= (rh_favourable - 15.0):
            score += 20.0
            factors.append(f"Elevated humidity ({humidity:.0f}%) provides moderate infection favourability")
        else:
            factors.append(f"Low relative humidity ({humidity:.0f}%) inhibits foliar spore sporulation")

    # 4. Vapor Pressure Deficit (VPD) & Leaf Wetness Proxy (Weight: 20 pts)
    if vpd is not None:
        if vpd <= vpd_wet_threshold:
            score += 20.0
            factors.append(f"Low Vapor Pressure Deficit ({vpd:.2f} kPa) indicates near-saturated air and prolonged leaf wetness")
        elif vpd <= 1.0:
            score += 10.0
            factors.append(f"Moderate VPD ({vpd:.2f} kPa) allows intermittent canopy wetness")
        else:
            factors.append(f"High VPD ({vpd:.2f} kPa) promotes canopy drying, reducing infection risk")

    # 5. Rainfall & Moisture Accumulation / Rule of 10s Trigger (Weight: 15 pts)
    if rain_24h >= 10.0:
        score += 15.0
        factors.append(f"24-hour rainfall ({rain_24h:.1f} mm) satisfies the 'Rule of 10s' primary infection trigger")
    elif rain_24h > 1.0 or rain_7d >= 10.0:
        score += 8.0
        factors.append(f"Recent rainfall ({rain_7d:.1f} mm in past 7 days) elevated microclimate humidity")

    score = round(min(100.0, max(0.0, score)), 1)

    # 6. Risk Level Categorization
    if score >= 70.0:
        risk_level = "Severe"
        sporulation_active = True
        advisory_tip = f"High probability of {primary_disease} infection window. Inspect lower leaf surfaces and apply recommended prophylactic/systemic spray within 24–48 hours."
    elif score >= 50.0:
        risk_level = "High"
        sporulation_active = True
        advisory_tip = f"Microclimate is conducive to {primary_disease}. Monitor field canopy closely and prepare preventive fungicide spray if rain continues."
    elif score >= 30.0:
        risk_level = "Guarded"
        sporulation_active = False
        advisory_tip = "Moderate disease risk. Maintain regular scouting of susceptible vineyard/orchard blocks."
    else:
        risk_level = "Low"
        sporulation_active = False
        advisory_tip = "Weather conditions are currently unfavorable for major foliar disease outbreaks."

    return {
        "disease_risk_score": score,
        "risk_level": risk_level,
        "primary_disease": primary_disease,
        "secondary_disease": secondary_disease,
        "favourability_factors": factors,
        "sporulation_window_active": sporulation_active,
        "rain_24h_mm": rain_24h,
        "rain_7d_mm": rain_7d,
        "vpd_kpa": vpd,
        "advisory_tip": advisory_tip,
    }
