"""Pest Risk Engine based on agro-meteorological insect suitability and canopy stress dynamics."""


def assess_pest_risk(weather, study_area, satellite=None, satellite_trajectory=None):
    """Calculate agro-meteorological pest suitability index and risk window."""
    if not weather:
        return {
            "pest_risk_score": 0.0,
            "risk_level": "Unavailable",
            "primary_pest": "Data unavailable",
            "conducive_factors": ["Weather data unavailable"],
            "pest_advisory": "Connect meteorological source to enable pest suitability modeling.",
        }

    temp = weather.get("temperature_c")
    humidity = weather.get("humidity_percent")
    rain_24h = weather.get("daily_rainfall_mm") or weather.get("precipitation_mm") or 0.0
    crop_name = (study_area.get("crop_name") or study_area.get("crop_label") or "").lower()

    score = 0.0
    factors = []

    # 1. Target Pest Identification for Maharashtra Crop Zones
    if "grape" in crop_name:
        primary_pest = "Thrips (Scirtothrips dorsalis) & Mealybugs"
        secondary_pest = "Flea Beetles & Mites"
    elif "cotton" in crop_name or "soybean" in crop_name:
        primary_pest = "Pink Bollworm (Pectinophora gossypiella) & Whitefly"
        secondary_pest = "Spodoptera / Tobacco Caterpillar"
    elif "banana" in crop_name:
        primary_pest = "Banana Aphid (Pentalonia nigronervosa) & Thrips"
        secondary_pest = "Rhizome Weevil"
    elif "pomegranate" in crop_name:
        primary_pest = "Pomegranate Butterfly / Fruit Borer & Thrips"
        secondary_pest = "Shot Hole Borer"
    else:
        primary_pest = "Sucking Pests (Thrips & Aphids)"
        secondary_pest = "Caterpillars / Borers"

    # 2. Thermal Suitability (Weight: 35 pts)
    # Insects are poikilotherms; metabolic and reproduction rate peaks between 24°C and 33°C
    if temp is not None:
        if 24.0 <= temp <= 33.0:
            score += 35.0
            factors.append(f"Temperature ({temp:.1f}°C) is in the optimal insect metabolic and reproductive range (24–33°C)")
        elif 20.0 <= temp < 24.0 or 33.0 < temp <= 37.0:
            score += 20.0
            factors.append(f"Temperature ({temp:.1f}°C) moderately supports insect foraging and nymph development")
        elif temp > 37.0:
            score += 15.0
            factors.append(f"High temperature ({temp:.1f}°C) suppresses soft-bodied caterpillars but can trigger Spider Mite flares")
        else:
            factors.append(f"Cool temperature ({temp:.1f}°C) slows pest life-cycle progression")

    # 3. Humidity Conduciveness (Weight: 30 pts)
    if humidity is not None:
        if 55.0 <= humidity <= 80.0:
            score += 30.0
            factors.append(f"Relative humidity ({humidity:.0f}%) is ideal for sucking pest survival and egg hatching")
        elif humidity > 80.0:
            score += 20.0
            factors.append(f"High humidity ({humidity:.0f}%) supports caterpillar population growth")
        elif 35.0 <= humidity < 55.0:
            score += 15.0
            factors.append(f"Moderate dry air ({humidity:.0f}%) creates favorable conditions for Thrips and Mites")
        else:
            factors.append(f"Extremely dry air ({humidity:.0f}%) reduces pest survival")

    # 4. Canopy Vulnerability & Temporal Stress (Weight: 20 pts)
    # Stressed, chlorotic, or declining crop canopy is significantly more vulnerable
    traj = satellite_trajectory or (satellite.get("trajectory") if satellite else None)
    if traj:
        delta_ndvi = traj.get("delta_ndvi", 0.0)
        state = traj.get("trajectory_state", "STABLE")
        if delta_ndvi <= -0.05 or state in ("RISING", "HIGH"):
            score += 20.0
            factors.append(f"Declining NDVI trend (ΔNDVI: {delta_ndvi:+.3f}) indicates compromised crop vigor, lowering natural pest tolerance")
        elif delta_ndvi <= -0.02:
            score += 10.0
            factors.append("Slight canopy decline observed across recent satellite passes")

    # 5. Precipitation Washing Effect / Suppression (Weight: 15 pts)
    if rain_24h > 15.0:
        # Heavy rain dislodges sucking pests and washes foliage
        score = max(0.0, score - 15.0)
        factors.append(f"Heavy rainfall ({rain_24h:.1f} mm) acts as a physical washing agent, dislodging foliar pests")
    elif rain_24h < 2.0:
        score += 15.0
        factors.append("Dry canopy conditions with no washing rainfall permit uninterrupted pest feeding")

    score = round(min(100.0, max(0.0, score)), 1)

    # 6. Categorize Level
    if score >= 70.0:
        risk_level = "Severe"
        pest_advisory = f"High climate suitability for {primary_pest}. Install yellow/blue sticky traps and inspect shoot tips/foliage for nymphs."
    elif score >= 50.0:
        risk_level = "High"
        pest_advisory = f"Elevated suitability for {primary_pest}. Check economic threshold levels (ETL) and prepare biological or neem-based spray."
    elif score >= 30.0:
        risk_level = "Guarded"
        pest_advisory = "Moderate pest pressure. Maintain weekly scouting in field corners and outer rows."
    else:
        risk_level = "Low"
        pest_advisory = "Pest climate suitability is currently low. Continue routine field monitoring."

    return {
        "pest_risk_score": score,
        "risk_level": risk_level,
        "primary_pest": primary_pest,
        "secondary_pest": secondary_pest,
        "conducive_factors": factors,
        "pest_advisory": pest_advisory,
    }
