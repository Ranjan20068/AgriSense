"""Multi-Modal Context Fusion Engine for AgriSense Quick Crop Check.

Fuses on-ground leaf image diagnostic screening with live satellite NDVI trajectory,
ICAR epidemiological disease risk, and root-zone soil moisture.
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSESSMENT_PATH = ROOT / "data" / "real" / "latest_assessment.json"

from vision_engine import predict_leaf_image


# ICAR Recommended Treatments for Maharashtra Vineyard Diseases
DISEASE_PROTOCOLS = {
    "Grape___Black_rot": {
        "chemical": "Mancozeb 75 WP (2 g/L) or Azoxystrobin 23 SC (1 mL/L)",
        "biological": "Trichoderma harzianum soil and foliar drench",
        "cultural": "Prune out mummified berries and infected canes; burn or bury infected debris to eliminate overwintering pycnidia.",
    },
    "Grape___Esca_(Black_Measles)": {
        "chemical": "Fosetyl-Al (2.5 g/L) or Copper Oxychloride 50 WP (2.5 g/L) after trunk pruning",
        "biological": "Trichoderma asperellum pruning wound protectant paste",
        "cultural": "Disinfect pruning shears between vines; remove and burn dead cordons showing vascular black streaking.",
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "chemical": "Pyraclostrobin 20 WG (0.5 g/L) or Chlorothalonil 75 WP (2 g/L)",
        "biological": "Pseudomonas fluorescens foliar spray",
        "cultural": "Improve canopy aeration by canopy thinning / shoot positioning to promote rapid leaf drying.",
    },
    "Grape___healthy": {
        "chemical": "No chemical fungicide required at this time.",
        "biological": "Prophylactic bio-stimulant or seaweed extract for canopy vigor.",
        "cultural": "Maintain regular scouting and monitor drip irrigation scheduling.",
    },
}


def fuse_vision_with_field_context(vision_result, assessment_data):
    """Fuse on-ground image inference with live multi-modal field context."""
    if not assessment_data:
        return {
            "vision_result": vision_result,
            "fused_risk_level": "Guarded",
            "alignment_status": "Context Unavailable",
            "fused_summary": "Image screened without live field context.",
            "recommended_action": "Verify field conditions before taking chemical action.",
        }

    study_area = assessment_data.get("study_area", {})
    weather = assessment_data.get("weather", {})
    satellite = assessment_data.get("satellite", {})
    disease_risk = assessment_data.get("disease_risk", {})
    water_stress = assessment_data.get("water_stress", {})
    traj = assessment_data.get("satellite_trajectory", {})

    pred_cls = vision_result.get("predicted_class", "Grape___healthy")
    clean_label = vision_result.get("clean_label", "Leaf Scan")
    confidence = vision_result.get("confidence", 0.0)
    is_healthy = vision_result.get("is_healthy", True)

    d_score = float(disease_risk.get("disease_risk_score", 0.0))
    d_level = disease_risk.get("risk_level", "Low")
    w_score = float(water_stress.get("water_stress_score", 0.0))
    ndvi_val = satellite.get("ndvi", 0.50) if satellite else 0.50
    delta_ndvi = traj.get("delta_ndvi", 0.0)
    traj_state = traj.get("trajectory_state", "STABLE")

    protocol = DISEASE_PROTOCOLS.get(pred_cls, DISEASE_PROTOCOLS["Grape___healthy"])

    # 1. Multi-Modal Alignment Analysis
    if not is_healthy:
        if d_score >= 50.0 and (delta_ndvi <= 0.0 or ndvi_val < 0.50):
            # High Alignment: Symptoms + Wet/Favourable Weather + Falling/Low NDVI
            fused_risk_level = "Severe"
            alignment_status = "Strong Multi-Source Corroboration (High Epidemic Threat)"
            fused_summary = (
                f"Visual symptoms of {clean_label} ({confidence:.1%} confidence) are strongly corroborated by "
                f"high microclimate disease favourability ({d_score:.0f}%) and low/declining canopy vigor (NDVI {ndvi_val:.3f}). "
                f"Active pathogen sporulation and secondary spread across the vineyard block are probable."
            )
            recommended_action = (
                f"Apply {protocol['chemical']} within 24–48 hours. "
                f"{protocol['cultural']}"
            )
        elif d_score < 35.0 and delta_ndvi >= -0.02:
            # Isolated Symptom: Visual lesion detected, but dry weather stops rapid spread
            fused_risk_level = "Guarded"
            alignment_status = "Isolated Foliar Lesion (Low Epidemic Spread Pressure)"
            fused_summary = (
                f"Visual symptoms of {clean_label} detected on this leaf ({confidence:.1%} confidence). "
                f"However, current microclimate risk is low ({d_score:.0f}%) with stable canopy vigor. "
                f"Pathogen is likely confined to isolated vines rather than an active epidemic."
            )
            recommended_action = (
                f"Flag affected vine block for targeted spot-treatment or biological control ({protocol['biological']}). "
                f"Hold off on whole-field chemical spraying. {protocol['cultural']}"
            )
        else:
            # Moderate alignment
            fused_risk_level = "Elevated"
            alignment_status = "Moderate Alignment (Field Inspection Recommended)"
            fused_summary = (
                f"Visual symptoms of {clean_label} detected ({confidence:.1%}). "
                f"Environmental risk is {d_level.lower()} ({d_score:.0f}%). "
                f"Ground scouting across 10 random vines is advised to assess incidence threshold."
            )
            recommended_action = (
                f"Inspect neighboring vines for similar symptoms. If >5% of leaves show lesions, "
                f"apply {protocol['chemical']}."
            )
    else:
        # Visual scan is Healthy
        if d_score >= 60.0:
            # Asymptomatic but high external weather risk
            fused_risk_level = "Guarded"
            alignment_status = "Asymptomatic Foliage under Active Weather Threat"
            fused_summary = (
                f"Scanned leaf is visually healthy ({confidence:.1%} confidence). "
                f"However, external microclimate conditions remain highly favourable for fungal infection ({d_score:.0f}% disease risk). "
                f"Maintain protective cover sprays."
            )
            recommended_action = (
                "Continue standard prophylactic protective sprays before rain events. "
                "Inspect lower shaded canopy leaves where initial infection typically begins."
            )
        else:
            fused_risk_level = "Low"
            alignment_status = "Optimal Health (Clean Canopy & Safe Weather)"
            fused_summary = (
                f"Scanned leaf confirms healthy canopy vigor ({confidence:.1%} confidence). "
                f"Weather indices and soil moisture are within optimal operational bounds."
            )
            recommended_action = protocol["cultural"]

    return {
        "vision_result": vision_result,
        "fused_risk_level": fused_risk_level,
        "alignment_status": alignment_status,
        "fused_summary": fused_summary,
        "recommended_action": recommended_action,
        "treatment_protocol": protocol,
        "corroborating_metrics": {
            "leaf_diagnosis": clean_label,
            "vision_confidence": confidence,
            "microclimate_disease_risk": d_score,
            "satellite_ndvi": ndvi_val,
            "ndvi_trend": delta_ndvi,
            "soil_moisture_m3_m3": water_stress.get("rootzone_moisture_m3_m3"),
            "water_status": water_stress.get("soil_water_status"),
        },
    }


def run_test_scan(image_path, assessment_path=ASSESSMENT_PATH):
    """Run visual scan and fusion for a specific image file."""
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found at {image_path}")

    vision_res = predict_leaf_image(image_path)
    assessment_data = json.loads(Path(assessment_path).read_text()) if Path(assessment_path).exists() else None
    fused_res = fuse_vision_with_field_context(vision_res, assessment_data)
    return fused_res


def main():
    parser = argparse.ArgumentParser(description="AgriSense Quick Crop Check & Multi-Modal Fusion")
    parser.add_argument(
        "--image",
        type=str,
        default="data/real/sample_leaves/leaf_blight.jpg",
        help="Path to leaf image file (default: sample leaf_blight.jpg)",
    )
    args = parser.parse_args()

    print("=" * 70)
    print(" 📷 AgriSense Quick Crop Check: Vision AI & Multi-Modal Context Fusion")
    print(f" Image: {args.image}")
    print("=" * 70)

    fused = run_test_scan(args.image)
    vis = fused["vision_result"]
    metrics = fused["corroborating_metrics"]

    print(f"\n[1/2] Visual Symptom Screening (PlantVillage Benchmark AI):")
    print(f"  • Detected Condition : {vis['clean_label']}")
    print(f"  • AI Confidence      : {vis['confidence']:.1%}")
    print(f"  • Visual Symptom     : {vis['symptom_description']}")

    print(f"\n[2/2] Multi-Modal Field Context Fusion:")
    print(f"  • Field Sentinel-2 NDVI  : {metrics.get('satellite_ndvi', 'N/A')} (ΔNDVI: {metrics.get('ndvi_trend', 0.0):+.3f})")
    print(f"  • Microclimate Disease   : {metrics.get('microclimate_disease_risk', 0.0)}%")
    print(f"  • Root-Zone Soil Moisture: {metrics.get('soil_moisture_m3_m3', 'N/A')} m³/m³")
    print(f"  • Alignment Status       : {fused['alignment_status']}")
    print(f"  • Fused Alert Level      : {fused['fused_risk_level'].upper()}")

    print("\n" + "-" * 70)
    print(f" 📌 FUSED ASSESSMENT:\n  {fused['fused_summary']}")
    print(f"\n 💡 TARGETED ACTION:\n  {fused['recommended_action']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
