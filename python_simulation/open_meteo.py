"""Retrieve and cache real weather observations from Open-Meteo."""

import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen


WEATHER_URL = "https://api.open-meteo.com/v1/forecast"


def fetch_weather(latitude, longitude):
    """Fetch current real/modelled weather values for one coordinate."""
    query = urlencode({
        "latitude": latitude,
        "longitude": longitude,
        "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,soil_temperature_0cm,soil_moisture_0_to_1cm",
        "daily": "temperature_2m_mean,precipitation_sum,et0_fao_evapotranspiration",
        "past_days": 7,
        "forecast_days": 1,
        "timezone": "Asia/Kolkata",
    })
    with urlopen(f"{WEATHER_URL}?{query}", timeout=20) as response:
        payload = json.load(response)

    current = payload["current"]
    daily = payload["daily"]
    return {
        "source": "Open-Meteo",
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "observation_time": current["time"],
        "latitude": payload["latitude"],
        "longitude": payload["longitude"],
        "temperature_c": current.get("temperature_2m"),
        "humidity_percent": current.get("relative_humidity_2m"),
        "precipitation_mm": current.get("precipitation"),
        "wind_speed_kmh": current.get("wind_speed_10m"),
        "soil_temperature_c": current.get("soil_temperature_0cm"),
        "soil_moisture_m3_m3": current.get("soil_moisture_0_to_1cm"),
        "daily_rainfall_mm": daily.get("precipitation_sum", [None])[0],
        "evapotranspiration_mm": daily.get("et0_fao_evapotranspiration", [None])[0],
        "daily_history": [
            {"date": day, "temperature_c": temperature, "rainfall_mm": rainfall}
            for day, temperature, rainfall in zip(
                daily.get("time", []), daily.get("temperature_2m_mean", []),
                daily.get("precipitation_sum", []),
            )
        ],
    }


def save_weather(observation, filepath):
    """Persist the last successful real observation for offline/API-failure fallback."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(observation, indent=2))
