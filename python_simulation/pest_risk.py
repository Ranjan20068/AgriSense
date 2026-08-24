"""Phase 4: an explainable pest-risk estimate from available farm signals.

It does not invent rainfall, crop-stage, or pest-history data that the prototype
does not yet collect.  Instead, it makes the contribution of every available
signal visible to the user.
"""


def assess_pest_risk(reading, stress_result):
    """Return a 0-100 pest-risk estimate and the factors behind it."""
    score = 0
    factors = []
    temperature = reading["temperature"]
    humidity = reading["humidity"]
    ndvi_trend = stress_result["ndvi_trend"]

    if 22 <= temperature <= 32:
        score += 25
        factors.append("temperature is within a favourable pest range")
    elif temperature > 35:
        score += 10
        factors.append("high temperature can increase field stress")

    if humidity >= 70:
        score += 30
        factors.append("high humidity can support pest and disease conditions")
    elif humidity >= 55:
        score += 15
        factors.append("moderate humidity requires observation")

    if ndvi_trend <= -0.08:
        score += 20
        factors.append("vegetation health is declining")
    if stress_result["crop_stress"] == "High":
        score += 15
        factors.append("crop is already under high stress")

    score = min(score, 100)
    if score >= 60:
        level = "High"
    elif score >= 30:
        level = "Medium"
    else:
        level = "Low"

    return {
        "pest_risk": score,
        "pest_risk_level": level,
        "pest_factors": "; ".join(factors) if factors else "No strong pest-conducive condition detected",
    }
