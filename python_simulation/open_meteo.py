"""Retrieve and cache real weather and soil observations from Open-Meteo."""

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen


WEATHER_URL = "https://api.open-meteo.com/v1/forecast"


def calculate_vpd(temperature_c, humidity_percent):
    """Calculate Vapor Pressure Deficit (VPD in kPa).
    
    Low VPD (<0.4 kPa) indicates saturated air / prolonged leaf wetness (fungal risk).
    High VPD (>2.0 kPa) indicates high atmospheric water demand / plant transpiration stress.
    """
    if temperature_c is None or humidity_percent is None:
        return None
    # Tetens formula for saturation vapor pressure es in kPa
    es = 0.61078 * math.exp((17.27 * temperature_c) / (temperature_c + 237.3))
    ea = es * (humidity_percent / 100.0)
    return round(max(0.0, es - ea), 3)


def fetch_weather(latitude, longitude):
    """Fetch current real/modelled weather and multi-layer soil values for one coordinate."""
    current_vars = [
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "wind_speed_10m",
        "soil_temperature_0cm",
        "soil_temperature_6cm",
        "soil_moisture_0_to_1cm",
        "soil_moisture_1_to_3cm",
        "soil_moisture_3_to_9cm",
        "soil_moisture_9_to_27cm",
    ]
    daily_vars = [
        "temperature_2m_mean",
        "temperature_2m_max",
        "temperature_2m_min",
        "precipitation_sum",
        "et0_fao_evapotranspiration",
    ]
    query = urlencode({
        "latitude": latitude,
        "longitude": longitude,
        "current": ",".join(current_vars),
        "daily": ",".join(daily_vars),
        "past_days": 14,
        "forecast_days": 3,
        "timezone": "Asia/Kolkata",
    })
    request = Request(
        f"{WEATHER_URL}?{query}",
        headers={"User-Agent": "AgriSense-Maharashtra/1.0"},
    )
    with urlopen(request, timeout=20) as response:
        payload = json.load(response)

    current = payload.get("current", {})
    daily = payload.get("daily", {})

    temp = current.get("temperature_2m")
    humidity = current.get("relative_humidity_2m")
    vpd = calculate_vpd(temp, humidity)

    # Multi-depth volumetric soil moisture (m3/m3)
    sm_0_1 = current.get("soil_moisture_0_to_1cm")
    sm_1_3 = current.get("soil_moisture_1_to_3cm")
    sm_3_9 = current.get("soil_moisture_3_to_9cm")
    sm_9_27 = current.get("soil_moisture_9_to_27cm")

    # Surface (0-3cm) and Root Zone (3-27cm) layer aggregates
    surface_moisture = (
        round((sm_0_1 + sm_1_3) / 2.0, 4)
        if sm_0_1 is not None and sm_1_3 is not None
        else sm_0_1
    )
    rootzone_moisture = (
        round((sm_3_9 + sm_9_27) / 2.0, 4)
        if sm_3_9 is not None and sm_9_27 is not None
        else sm_3_9
    )

    daily_dates = daily.get("time", [])
    daily_temps = daily.get("temperature_2m_mean", [])
    daily_tmax = daily.get("temperature_2m_max", [])
    daily_tmin = daily.get("temperature_2m_min", [])
    daily_rain = daily.get("precipitation_sum", [])
    daily_et0 = daily.get("et0_fao_evapotranspiration", [])

    daily_history = [
        {
            "date": day,
            "temperature_c": t_mean,
            "temp_max_c": t_max,
            "temp_min_c": t_min,
            "rainfall_mm": rain,
            "et0_mm": et0,
        }
        for day, t_mean, t_max, t_min, rain, et0 in zip(
            daily_dates, daily_temps, daily_tmax, daily_tmin, daily_rain, daily_et0
        )
    ]

    # Calculate 7-day cumulative rainfall and ET0 deficit
    recent_past = [d for d in daily_history if d.get("rainfall_mm") is not None][-7:]
    rain_sum_7d = round(sum(d["rainfall_mm"] for d in recent_past if d.get("rainfall_mm")), 2) if recent_past else 0.0
    et0_sum_7d = round(sum(d["et0_mm"] for d in recent_past if d.get("et0_mm")), 2) if recent_past else 0.0

    return {
        "source": "Open-Meteo (ECMWF IFS / ERA5-Land Reanalysis)",
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "observation_time": current.get("time"),
        "latitude": payload.get("latitude"),
        "longitude": payload.get("longitude"),
        "temperature_c": temp,
        "humidity_percent": humidity,
        "precipitation_mm": current.get("precipitation"),
        "wind_speed_kmh": current.get("wind_speed_10m"),
        "vpd_kpa": vpd,
        "soil_temperature_c": current.get("soil_temperature_0cm"),
        "soil_temperature_surface_c": current.get("soil_temperature_0cm"),
        "soil_temperature_deep_c": current.get("soil_temperature_6cm"),
        "soil_moisture_m3_m3": sm_0_1,
        "soil_moisture_0_to_1cm": sm_0_1,
        "soil_moisture_1_to_3cm": sm_1_3,
        "soil_moisture_3_to_9cm": sm_3_9,
        "soil_moisture_9_to_27cm": sm_9_27,
        "soil_moisture_surface_m3_m3": surface_moisture,
        "soil_moisture_rootzone_m3_m3": rootzone_moisture,
        "daily_rainfall_mm": daily_rain[0] if daily_rain else None,
        "evapotranspiration_mm": daily_et0[0] if daily_et0 else None,
        "rain_sum_7d_mm": rain_sum_7d,
        "et0_sum_7d_mm": et0_sum_7d,
        "daily_history": daily_history,
    }


def save_weather(observation, filepath):
    """Persist the last successful real observation for offline/API-failure fallback."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(observation, indent=2))
