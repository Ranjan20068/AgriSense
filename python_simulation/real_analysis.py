"""Explainable analysis that accepts only validated real observations."""


MODELLED_SOIL_MOISTURE_LOW = 0.15


def analyse_real_observations(weather, satellite):
    """Return an assessment only when required real inputs are present."""
    if not weather or not satellite:
        return None
    soil_moisture = weather.get("soil_moisture_m3_m3")
    temperature = weather.get("temperature_c")
    ndvi = satellite.get("ndvi")
    if None in (soil_moisture, temperature, ndvi):
        return None

    low_soil = soil_moisture < MODELLED_SOIL_MOISTURE_LOW
    weak_vegetation = ndvi < 0.60
    high_temperature = temperature > 35
    if low_soil and weak_vegetation:
        return {"risk": "High", "cause": "Possible water-related crop stress", "evidence": "Low modelled soil moisture estimate and low NDVI", "recommendation": "Verify field soil moisture and consider irrigation according to crop requirements."}
    if weak_vegetation:
        return {"risk": "Medium", "cause": "Vegetation stress requires inspection", "evidence": "NDVI is below the configured healthy threshold", "recommendation": "Inspect the study area for crop stress and compare with field observations."}
    if low_soil or high_temperature:
        return {"risk": "Medium", "cause": "Environmental attention required", "evidence": "Modelled soil moisture is low or air temperature is elevated", "recommendation": "Monitor the field and verify local soil conditions before acting."}
    return {"risk": "Low", "cause": "No clear stress pattern", "evidence": "Available vegetation and environmental observations are within configured thresholds", "recommendation": "Continue monitoring future satellite and weather observations."}
