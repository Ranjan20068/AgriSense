"""CLI entry point for the real-data dashboard pipeline supporting Maharashtra study areas."""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python_simulation"))

from disease_engine import assess_disease_risk
from early_warning import synthesize_early_warning
from open_meteo import fetch_weather, save_weather
from pest_engine import assess_pest_risk
from real_analysis import analyse_real_observations
from real_ml import predict_current
from real_satellite import (
    fetch_satellite_time_series,
    load_latest_satellite_observation,
    save_satellite_observations,
)
from water_stress_engine import assess_water_stress

STUDY_AREAS_PATH = ROOT / "config" / "study_areas.json"
STUDY_AREA_PATH = ROOT / "config" / "study_area.json"
WEATHER_PATH = ROOT / "data" / "real" / "weather" / "latest.json"
SATELLITE_PATH = ROOT / "data" / "real" / "satellite" / "observations.csv"
ASSESSMENT_PATH = ROOT / "data" / "real" / "latest_assessment.json"


def load_study_area(location_id=None):
    """Load selected study area from study_areas.json catalog or fall back to study_area.json."""
    if STUDY_AREAS_PATH.exists():
        try:
            catalog = json.loads(STUDY_AREAS_PATH.read_text())
            if location_id and location_id in catalog:
                return catalog[location_id]
            if "nashik" in catalog:
                return catalog["nashik"]
            if catalog:
                return next(iter(catalog.values()))
        except Exception:
            pass

    if STUDY_AREA_PATH.exists():
        return json.loads(STUDY_AREA_PATH.read_text())

    return {
        "id": "nashik",
        "name": "Niphad Grape Agricultural Study Area",
        "taluka": "Niphad",
        "district": "Nashik",
        "state": "Maharashtra",
        "latitude": 20.0760,
        "longitude": 74.1080,
        "crop_label": "Vineyard: Grapes (Thompson Seedless)",
    }


def main():
    parser = argparse.ArgumentParser(description="AgriSense Real-Data Multi-Hazard Ingestion Pipeline")
    parser.add_argument(
        "--location",
        choices=["nashik", "jalgaon", "solapur", "amravati", "kolhapur", "maddur"],
        default="nashik",
        help="Maharashtra agricultural study area (default: nashik)",
    )
    parser.add_argument(
        "--max-cloud",
        type=int,
        default=35,
        help="Maximum cloud cover percentage for Sentinel-2 filtering (default: 35)",
    )
    parser.add_argument(
        "--passes",
        type=int,
        default=4,
        help="Number of historical Sentinel-2 passes to retrieve (default: 4)",
    )
    args = parser.parse_args()

    print("=" * 70)
    print(" 🌾 AgriSense: Real Agricultural Multi-Hazard Early Warning Pipeline")
    print(f" Target Location: {args.location.upper()}")
    print("=" * 70)

    study_area = load_study_area(args.location)
    lat = study_area["latitude"]
    lon = study_area["longitude"]

    # Save active study area for downstream consistency
    STUDY_AREA_PATH.write_text(json.dumps(study_area, indent=2))

    # [1/4] Fetch Weather & Multi-Layer Soil
    print(f"\n[1/4] Fetching Open-Meteo weather & multi-depth soil for ({lat:.4f}, {lon:.4f})...")
    try:
        weather = fetch_weather(lat, lon)
        save_weather(weather, WEATHER_PATH)
        weather_status = "live"
        print(f"  ✓ Weather retrieved: {weather.get('temperature_c')}°C, "
              f"RH: {weather.get('humidity_percent')}%, "
              f"Surface Moisture: {weather.get('soil_moisture_surface_m3_m3')} m³/m³, "
              f"Root-zone Moisture: {weather.get('soil_moisture_rootzone_m3_m3')} m³/m³, "
              f"VPD: {weather.get('vpd_kpa')} kPa")
    except Exception as err:
        print(f"  ⚠ Live weather fetch failed ({err}). Loading cached weather...")
        weather = json.loads(WEATHER_PATH.read_text()) if WEATHER_PATH.exists() else None
        weather_status = "cached" if weather else "unavailable"

    # [2/4] Fetch Multi-Pass Sentinel-2 Satellite Series
    print(f"\n[2/4] Fetching Sentinel-2 L2A time-series from Planetary Computer STAC...")
    try:
        sat_result = fetch_satellite_time_series(lat, lon, max_cloud_cover=args.max_cloud, limit=args.passes)
        if sat_result and sat_result.get("history"):
            satellite = sat_result["latest"]
            satellite_history = sat_result["history"]
            trajectory = sat_result["trajectory"]
            save_satellite_observations(satellite_history, SATELLITE_PATH)
            sat_status = "live"
            print(f"  ✓ Retrieved {len(satellite_history)} cloud-filtered Sentinel-2 passes:")
            for obs in satellite_history:
                print(f"    • {obs['observation_date']}: NDVI = {obs['ndvi']:.3f} "
                      f"(Red: {obs['red_reflectance']:.3f}, NIR: {obs['nir_reflectance']:.3f}, Cloud: {obs.get('cloud_cover', 0):.1f}%)")
            print(f"  ✓ Trajectory State: {trajectory['trajectory_state']} "
                  f"(ΔNDVI: {trajectory['delta_ndvi']:+.3f} over {trajectory['days_elapsed']} days)")
        else:
            raise RuntimeError("No cloud-filtered passes found.")
    except Exception as err:
        print(f"  ⚠ Live satellite streaming failed ({err}). Loading cached observation...")
        cached_sat = load_latest_satellite_observation(SATELLITE_PATH)
        satellite = cached_sat
        satellite_history = [cached_sat] if cached_sat else []
        trajectory = {
            "trajectory_state": "STABLE",
            "delta_ndvi": 0.0,
            "days_elapsed": 1,
            "pass_count": len(satellite_history),
            "trajectory_summary": "Single observation loaded from cache.",
        }
        sat_status = "cached" if cached_sat else "unavailable"

    # [3/4] Evaluate Multi-Hazard Engines
    print(f"\n[3/4] Evaluating 4 distinct hazard engines...")

    # A. Crop Stress ML Engine
    try:
        crop_stress_ml = predict_current(satellite)
        if crop_stress_ml:
            print(f"  • Spectral ML Stress: {crop_stress_ml['prediction'].replace('_', ' ').title()} "
                  f"({crop_stress_ml.get('confidence', 0):.1%} confidence)")
    except Exception as e:
        print(f"  ⚠ Spectral ML model evaluation skipped ({e}). Run real_ml.py to train.")
        crop_stress_ml = None

    # B. ICAR Disease Engine
    disease_risk = assess_disease_risk(weather, study_area, satellite)
    print(f"  • Disease Risk: {disease_risk['risk_level'].upper()} ({disease_risk['disease_risk_score']}%) — {disease_risk['primary_disease']}")

    # C. Pest Engine
    pest_risk = assess_pest_risk(weather, study_area, satellite, trajectory)
    print(f"  • Pest Suitability: {pest_risk['risk_level'].upper()} ({pest_risk['pest_risk_score']}%) — {pest_risk['primary_pest']}")

    # D. Water Stress CWSI Engine
    water_stress = assess_water_stress(weather, study_area, satellite)
    print(f"  • Water Deficit: {water_stress['soil_water_status']} (CWSI: {water_stress['cwsi']:.2f}, Score: {water_stress['water_stress_score']}%)")

    # Legacy assessment for backward compatibility
    legacy_assessment = analyse_real_observations(weather, satellite)

    # [4/4] Multi-Hazard Early Warning Synthesis
    print(f"\n[4/4] Synthesizing explainable Early Warning & Decision Support...")
    early_warning = synthesize_early_warning(
        study_area=study_area,
        weather=weather,
        satellite=satellite,
        satellite_trajectory=trajectory,
        crop_stress_ml=crop_stress_ml,
        disease_risk=disease_risk,
        pest_risk=pest_risk,
        water_stress=water_stress,
    )

    result = {
        "study_area": study_area,
        "weather": weather,
        "weather_status": weather_status,
        "satellite": satellite,
        "satellite_history": satellite_history,
        "satellite_trajectory": trajectory,
        "satellite_status": sat_status,
        "assessment": legacy_assessment,
        "crop_stress_ml": crop_stress_ml,
        "disease_risk": disease_risk,
        "pest_risk": pest_risk,
        "water_stress": water_stress,
        "early_warning": early_warning,
    }

    ASSESSMENT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ASSESSMENT_PATH.write_text(json.dumps(result, indent=2))

    print(f"\nComprehensive assessment successfully saved to: {ASSESSMENT_PATH}")
    print("=" * 70)
    print(f" 🚨 {early_warning['alert_badge']} | Trajectory: {early_warning['trajectory_state']}")
    print(f" 📌 WHAT: {early_warning['what']}")
    print(f" 🔍 WHY:")
    for line in early_warning["why"][:3]:
        print(f"    {line}")
    print(f" 💡 PRIMARY FARMER ACTION: {early_warning['farmer_actions'][0] if early_warning['farmer_actions'] else 'Maintain monitoring'}")
    print("=" * 70)


if __name__ == "__main__":
    main()
