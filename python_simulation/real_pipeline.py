"""CLI entry point for the real-data dashboard pipeline."""

import json
from pathlib import Path

from open_meteo import fetch_weather, save_weather
from real_analysis import analyse_real_observations
from real_satellite import fetch_latest_satellite_observation, load_latest_satellite_observation


ROOT = Path(__file__).resolve().parent.parent
STUDY_AREA_PATH = ROOT / "config" / "study_area.json"
WEATHER_PATH = ROOT / "data" / "real" / "weather" / "latest.json"
SATELLITE_PATH = ROOT / "data" / "real" / "satellite" / "observations.csv"
ASSESSMENT_PATH = ROOT / "data" / "real" / "latest_assessment.json"


def main():
    study_area = json.loads(STUDY_AREA_PATH.read_text())
    try:
        weather = fetch_weather(study_area["latitude"], study_area["longitude"])
        save_weather(weather, WEATHER_PATH)
        weather_status = "live"
    except OSError:
        weather = json.loads(WEATHER_PATH.read_text()) if WEATHER_PATH.exists() else None
        weather_status = "last available" if weather else "unavailable"

    try:
        satellite = fetch_latest_satellite_observation(
            study_area["latitude"], study_area["longitude"]
        )
        if satellite:
            SATELLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
            with SATELLITE_PATH.open("w", newline="") as file:
                fields = [
                    "observation_date", "red_reflectance", "nir_reflectance",
                    "product_id", "cloud_cover", "true_color_path",
                ]
                file.write(",".join(fields) + "\n")
                file.write(",".join(str(satellite.get(field, "")) for field in fields) + "\n")
    except (OSError, RuntimeError, KeyError, ValueError):
        satellite = load_latest_satellite_observation(SATELLITE_PATH)
    assessment = analyse_real_observations(weather, satellite)
    result = {"study_area": study_area, "weather": weather, "weather_status": weather_status, "satellite": satellite, "assessment": assessment}
    ASSESSMENT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ASSESSMENT_PATH.write_text(json.dumps(result, indent=2))
    print(f"Weather: {weather_status}")
    print("Satellite: available" if satellite else "Satellite: unavailable (add a real Copernicus B04/B08 export)")


if __name__ == "__main__":
    main()
