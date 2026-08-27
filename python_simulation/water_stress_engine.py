"""Water Stress and Soil Moisture Deficit Engine implementing the Crop Water Stress Index (CWSI)."""


def assess_water_stress(weather, study_area, satellite=None):
    """Calculate root-zone moisture depletion, CWSI, and irrigation urgency."""
    if not weather:
        return {
            "water_stress_score": 0.0,
            "cwsi": 0.0,
            "soil_water_status": "Unavailable",
            "available_water_percent": 0.0,
            "rootzone_moisture_m3_m3": None,
            "surface_moisture_m3_m3": None,
            "water_advisory": "Connect soil moisture data source to evaluate water deficit.",
            "stress_evidence": "Soil moisture data is currently unavailable.",
        }

    sm_root = weather.get("soil_moisture_rootzone_m3_m3") or weather.get("soil_moisture_3_to_9cm")
    sm_surf = weather.get("soil_moisture_surface_m3_m3") or weather.get("soil_moisture_0_to_1cm")

    # If root zone is missing, use surface moisture as proxy
    actual_sm = sm_root if sm_root is not None else sm_surf

    if actual_sm is None:
        return {
            "water_stress_score": 0.0,
            "cwsi": 0.0,
            "soil_water_status": "Unavailable",
            "available_water_percent": 0.0,
            "rootzone_moisture_m3_m3": None,
            "surface_moisture_m3_m3": None,
            "water_advisory": "Soil moisture estimate is unavailable.",
            "stress_evidence": "Reanalysis soil moisture data could not be parsed.",
        }

    # Maharashtra Vertisol / Inceptisol Soil Hydrological Constants
    theta_sat = 0.44  # Saturation limit (m3/m3)
    theta_fc = 0.32   # Field Capacity (m3/m3)
    theta_mad = 0.21  # Management Allowed Depletion threshold (m3/m3)
    theta_wp = 0.14   # Permanent Wilting Point (m3/m3)

    et0_daily = weather.get("evapotranspiration_mm") or 3.5
    rain_24h = weather.get("daily_rainfall_mm") or weather.get("precipitation_mm") or 0.0

    # 1. Relative Available Water (RAW) Calculation
    if actual_sm >= theta_fc:
        raw = 1.0
        if actual_sm >= theta_sat:
            status = "Saturated / Waterlogged"
            cwsi = 0.0
            stress_score = 45.0  # Excessive moisture / root hypoxia stress
            advisory = "Soil is near saturation. Halt drip irrigation and ensure adequate surface drainage."
            evidence = f"Root-zone soil moisture ({actual_sm:.3f} m³/m³) exceeds saturation limit ({theta_sat:.2f} m³/m³)."
        else:
            status = "Optimal / Field Capacity"
            cwsi = 0.0
            stress_score = 0.0
            advisory = "Soil root-zone moisture is at optimal field capacity. Maintain regular drip schedule."
            evidence = f"Root-zone moisture ({actual_sm:.3f} m³/m³) is within the optimal growth band ({theta_mad:.2f}–{theta_fc:.2f} m³/m³)."
    elif actual_sm <= theta_wp:
        raw = 0.0
        cwsi = 1.0
        stress_score = 95.0
        status = "Severe Water Deficit (Critical)"
        advisory = "Critical root-zone moisture depletion below permanent wilting point. Immediate irrigation required."
        evidence = f"Root-zone moisture ({actual_sm:.3f} m³/m³) has fallen below the permanent wilting point ({theta_wp:.2f} m³/m³)."
    else:
        # Interpolate between Wilting Point and Field Capacity
        raw = (actual_sm - theta_wp) / (theta_fc - theta_wp)
        cwsi = round(1.0 - raw, 3)

        if actual_sm < theta_mad:
            stress_score = round(50.0 + (1.0 - (actual_sm - theta_wp) / (theta_mad - theta_wp)) * 40.0, 1)
            status = "Moderate Deficit (Action Required)"
            advisory = "Soil moisture has dropped past the management threshold. Schedule next irrigation cycle."
            evidence = f"Root-zone moisture ({actual_sm:.3f} m³/m³) is below the management depletion threshold ({theta_mad:.2f} m³/m³)."
        else:
            stress_score = round(cwsi * 35.0, 1)
            status = "Adequate Moisture Reserve"
            advisory = "Adequate moisture reserve in the root zone. Continue standard irrigation monitoring."
            evidence = f"Root-zone moisture ({actual_sm:.3f} m³/m³) is safely above the depletion threshold."

    available_water_pct = round(raw * 100.0, 1)

    # 2. Atmospheric Demand Boost (High ET0 and Zero Rain)
    if et0_daily > 5.0 and rain_24h == 0.0 and stress_score > 30.0:
        stress_score = min(100.0, stress_score + 10.0)
        evidence += f" High atmospheric evapotranspiration ({et0_daily:.1f} mm/day) accelerates depletion."

    return {
        "water_stress_score": stress_score,
        "cwsi": cwsi,
        "soil_water_status": status,
        "available_water_percent": available_water_pct,
        "rootzone_moisture_m3_m3": round(sm_root, 4) if sm_root is not None else None,
        "surface_moisture_m3_m3": round(sm_surf, 4) if sm_surf is not None else None,
        "water_advisory": advisory,
        "stress_evidence": evidence,
        "field_capacity_m3_m3": theta_fc,
        "wilting_point_m3_m3": theta_wp,
    }
