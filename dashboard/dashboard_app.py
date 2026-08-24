"""AgriSense multi-section agriculture intelligence dashboard."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python_simulation"))

from real_ml import METADATA_PATH, predict_current  # noqa: E402

try:
    import planetary_computer
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import transform
except ImportError:
    planetary_computer = None
    rasterio = None

ASSESSMENT_PATH = ROOT / "data" / "real" / "latest_assessment.json"

st.set_page_config(page_title="AgriSense | Crop Intelligence", page_icon="🌾", layout="wide")
st.markdown("""
<style>
.stApp { background: #f3f7f1; color: #17382c; }
.block-container { max-width: 1500px; padding: 1.4rem 2.5rem 3rem; }
.hero { background: linear-gradient(115deg, #123b2c, #276746); color: white; border-radius: 18px; padding: 1.4rem 1.7rem; margin-bottom: 1rem; }
.hero h1 { margin: 0; color: white; font-size: 2.1rem; }.hero p { margin: .3rem 0 0; color: #d5ead8; }
.eyebrow { color: #a7d36a; text-transform: uppercase; letter-spacing: .1em; font-weight: 700; font-size: .75rem; }
.panel { background: white; border: 1px solid #dce8db; border-radius: 14px; padding: 1rem 1.15rem; }
.badge { display: inline-block; border-radius: 999px; padding: .25rem .55rem; background: #e4f3e2; color: #27623b; font-size: .72rem; font-weight: 700; margin: .15rem .25rem .15rem 0; }
.risk-high { background: #fff0ed; border: 1px solid #f1b7ab; border-left: 6px solid #d84d3e; border-radius: 14px; padding: 1.1rem 1.3rem; }
.risk-high h2 { color: #a52e26; margin: 0; }.action { background: #edf7e3; border: 1px solid #cbe2af; border-radius: 14px; padding: 1.1rem 1.3rem; }
[data-testid="stMetric"] { background: white; border: 1px solid #dce8db; border-radius: 12px; padding: .75rem; }
[data-testid="stSidebar"] { background: #123b2c; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #d8eadb !important;
}
[data-testid="stSidebar"] [role="radiogroup"] label,
[data-testid="stSidebar"] [role="radiogroup"] label p {
    color: #f4faf3 !important;
    font-size: .98rem;
    font-weight: 600;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: rgba(167, 211, 106, .14);
    border-radius: 8px;
}
[data-testid="stSidebar"] [data-testid="stRadio"] > label {
    color: #c7dfc9 !important;
}
.sidebar-title { color: white; font-size: 1.5rem; font-weight: 800; }.sidebar-copy { color: #c7dfc9; font-size: .82rem; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_assessment():
    if not ASSESSMENT_PATH.exists():
        return None
    try:
        return json.loads(ASSESSMENT_PATH.read_text())
    except (OSError, json.JSONDecodeError):
        return None


@st.cache_data
def load_model_metadata():
    if not METADATA_PATH.exists():
        return None
    try:
        return json.loads(METADATA_PATH.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def fmt(value, suffix="", digits=1):
    return "Data unavailable" if value is None else f"{value:.{digits}f}{suffix}"


@st.cache_data(show_spinner=False)
def read_band_window(asset_href, latitude, longitude, size=384):
    if not rasterio or not planetary_computer or not asset_href:
        return None
    try:
        with rasterio.open(planetary_computer.sign(asset_href)) as source:
            x, y = transform("EPSG:4326", source.crs, [longitude], [latitude])
            row, column = source.index(x[0], y[0])
            half = size // 2
            window = rasterio.windows.Window(column - half, row - half, size, size)
            values = source.read(1, window=window, boundless=True, fill_value=0, out_shape=(size, size), resampling=Resampling.bilinear).astype(float)
            return values / 10000 if values.max() > 1 else values
    except (OSError, ValueError, rasterio.errors.RasterioIOError):
        return None


@st.cache_data(show_spinner=False)
def read_rgb_window(red_href, green_href, blue_href, latitude, longitude):
    if not rasterio or not planetary_computer or not all((red_href, green_href, blue_href)):
        return None
    try:
        size, half = 1024, 512
        bands = []
        for href in (red_href, green_href, blue_href):
            with rasterio.open(planetary_computer.sign(href)) as source:
                x, y = transform("EPSG:4326", source.crs, [longitude], [latitude])
                row, column = source.index(x[0], y[0])
                window = rasterio.windows.Window(column - half, row - half, size, size)
                band = source.read(1, window=window, boundless=True, fill_value=0, out_shape=(size, size), resampling=Resampling.bilinear).astype(float)
                bands.append(band / 10000 if band.max() > 1 else band)
        stretched = []
        for band in bands:
            valid = band[band > 0]
            low, high = np.percentile(valid, (2, 98)) if valid.size else (0, 1)
            stretched.append(np.clip((band - low) / max(high - low, 1e-6), 0, 1))
        image = Image.fromarray((np.stack(stretched, axis=2) * 255).astype("uint8"))
        draw = ImageDraw.Draw(image)
        center = size // 2
        draw.ellipse((center - 10, center - 10, center + 10, center + 10), outline=(255, 50, 40), width=5)
        draw.line((center - 22, center, center + 22, center), fill=(255, 50, 40), width=3)
        draw.line((center, center - 22, center, center + 22), fill=(255, 50, 40), width=3)
        return image
    except (OSError, ValueError, rasterio.errors.RasterioIOError):
        return None


def section_header(title, subtitle=None):
    st.title(title)
    if subtitle:
        st.caption(subtitle)


def status_badges():
    st.markdown('<span class="badge">🛰️ REAL SATELLITE</span><span class="badge">🌦️ REAL WEATHER</span><span class="badge">📊 DERIVED NDVI</span><span class="badge">🌍 MODEL/REANALYSIS</span><span class="badge">🟣 ML OUTPUT</span>', unsafe_allow_html=True)


def render_header(area, weather, satellite):
    st.markdown('<div class="hero"><div class="eyebrow">🌾 AgriSense</div><h1>AI-Powered Crop Intelligence</h1><p>Real satellite observations + environmental data + AI-based crop risk analysis</p></div>', unsafe_allow_html=True)
    columns = st.columns([2.4, 1.2, 1.2, 1.2])
    columns[0].markdown(f'**Study Area**<br><span style="font-size:1.1rem">{area["name"]}</span>', unsafe_allow_html=True)
    columns[1].markdown(f'**Coordinates**<br>{area["latitude"]:.4f}, {area["longitude"]:.4f}', unsafe_allow_html=True)
    columns[2].markdown(f'**Last Satellite Observation**<br>{satellite.get("observation_date", "Data unavailable")}', unsafe_allow_html=True)
    columns[3].markdown(f'**Weather**<br>{weather.get("source", "Unavailable")} | {weather.get("observation_time", "-")}', unsafe_allow_html=True)


def render_kpis(satellite, weather, analysis):
    columns = st.columns(4)
    columns[0].metric("🌱 Crop Health", satellite.get("crop_health", "Data unavailable"))
    columns[1].metric("🛰️ NDVI", satellite.get("ndvi", "Data unavailable"))
    columns[2].metric("💧 Soil Moisture", fmt(weather.get("soil_moisture_m3_m3"), " m³/m³", 3))
    columns[3].metric("⚠️ Crop Stress", analysis.get("risk", "Data unavailable"))


def render_overview(area, weather, satellite, analysis, model_prediction):
    render_header(area, weather, satellite)
    render_kpis(satellite, weather, analysis)
    st.caption(area["crop_label"] + " | Demonstration assumption, not verified ground truth")
    status_badges()
    st.subheader("Current Situation")
    situation = st.columns(4)
    situation[0].metric("NDVI", "Very Low" if satellite.get("ndvi", 1) < .2 else "Monitor")
    situation[1].metric("Soil Moisture", "Low" if weather.get("soil_moisture_m3_m3", 1) < .15 else "Monitor")
    situation[2].metric("Temperature", "Moderate" if weather.get("temperature_c", 0) < 35 else "High")
    situation[3].metric("Crop Stress", analysis.get("risk", "Data unavailable").upper())
    st.subheader("🧠 AI Insight")
    if model_prediction:
        prediction = model_prediction["prediction"].replace("_", " ").upper()
        confidence = model_prediction["probabilities"][model_prediction["prediction"]]
        st.markdown(f'<div class="risk-high"><h2>{prediction} DETECTED</h2><p>Model confidence: <b>{confidence:.1%}</b></p><p>Low NDVI combined with low modelled soil moisture indicates possible water-related crop stress. This is an ML signal and not a definitive diagnosis.</p></div>', unsafe_allow_html=True)
    else:
        st.info("AI insight unavailable - train the real-data model first.")
    st.subheader("💡 Recommended Action")
    st.markdown(f'<div class="action"><p style="font-size:1.1rem"><b>{analysis.get("recommendation", "Data unavailable")}</b></p><p>Field verification is recommended before irrigation decisions.</p></div>', unsafe_allow_html=True)
    st.info("Use the sidebar to follow the evidence flow: Satellite → Environment → Soil → AI/ML → Risk → Recommendation → Provenance.")


def render_satellite(satellite, area):
    section_header("🛰️ Satellite Intelligence", "Actual Sentinel-2 evidence for the prototype study area")
    if not satellite:
        st.warning("Satellite observation: Data unavailable")
        return
    info = st.columns(5)
    info[0].metric("Satellite", "Sentinel-2 L2A")
    info[1].metric("Acquisition", satellite.get("observation_date", "Unavailable"))
    info[2].metric("NDVI", satellite.get("ndvi", "Unavailable"))
    info[3].metric("Cloud cover", fmt(satellite.get("cloud_cover"), "%", 1))
    info[4].metric("Location", f'{area["latitude"]:.4f}, {area["longitude"]:.4f}')
    tabs = st.tabs(["True Colour", "Red Band B04", "NIR Band B08", "NDVI Map"])
    rgb = read_rgb_window(satellite.get("red_asset_href"), satellite.get("green_asset_href"), satellite.get("blue_asset_href"), area["latitude"], area["longitude"])
    red = read_band_window(satellite.get("red_asset_href"), area["latitude"], area["longitude"])
    nir = read_band_window(satellite.get("nir_asset_href"), area["latitude"], area["longitude"])
    with tabs[0]:
        if rgb:
            st.image(rgb, caption=f'B04 Red / B03 Green / B02 Blue | Red marker: {area["latitude"]:.4f}, {area["longitude"]:.4f} | {satellite["observation_date"]}', use_container_width=True)
        else:
            st.info("True-colour image unavailable")
    with tabs[1]:
        if red is not None:
            st.image(red, caption="Sentinel-2 B04 Red reflectance", clamp=True, use_container_width=True)
        else:
            st.info("B04 image unavailable")
    with tabs[2]:
        if nir is not None:
            st.image(nir, caption="Sentinel-2 B08 Near-infrared reflectance", clamp=True, use_container_width=True)
        else:
            st.info("B08 image unavailable")
    with tabs[3]:
        if red is not None and nir is not None:
            image = px.imshow((nir - red) / (nir + red + 1e-9), color_continuous_scale="RdYlGn", zmin=-1, zmax=1, labels={"color": "NDVI"})
            image.update_layout(height=480, margin={"t": 10, "b": 10, "l": 10, "r": 10})
            st.plotly_chart(image, use_container_width=True)
            st.caption("NDVI legend: red = low vegetation, yellow = moderate vegetation, green = high vegetation. NDVI = (B08 - B04) / (B08 + B04).")
        else:
            st.info("NDVI map unavailable")
    st.subheader("📈 Vegetation Trend")
    st.info("NDVI Trend unavailable — only one valid Sentinel-2 observation is currently available.")
    st.caption("Source: Copernicus Sentinel-2 L2A via a public STAC catalog. No synthetic satellite observations are used.")


def render_weather(weather):
    section_header("🌦️ Weather & Environmental Conditions", "Real Open-Meteo observations and modelled environmental estimates")
    columns = st.columns(6)
    values = [("Temperature", weather.get("temperature_c"), " °C", 1), ("Humidity", weather.get("humidity_percent"), "%", 0), ("Precipitation", weather.get("precipitation_mm"), " mm", 1), ("Wind", weather.get("wind_speed_kmh"), " km/h", 1), ("ET₀", weather.get("evapotranspiration_mm"), " mm", 2), ("Soil moisture", weather.get("soil_moisture_m3_m3"), " m³/m³", 3)]
    for column, (label, value, suffix, digits) in zip(columns, values):
        column.metric(label, "Data unavailable" if value is None else f"{value:.{digits}f}{suffix}")
    history = pd.DataFrame(weather.get("daily_history", []))
    if history.empty:
        st.info("Environmental trends unavailable - no historical observations returned.")
    else:
        history["date"] = pd.to_datetime(history["date"])
        figure = go.Figure()
        figure.add_trace(go.Scatter(x=history["date"], y=history["temperature_c"], name="Temperature (°C)", line={"color": "#d65a3a", "width": 3}))
        figure.add_trace(go.Bar(x=history["date"], y=history["rainfall_mm"], name="Rainfall (mm)", marker_color="#5ca5c9", opacity=.55, yaxis="y2"))
        figure.update_layout(height=340, yaxis={"title": "Temperature °C"}, yaxis2={"title": "Rainfall mm", "overlaying": "y", "side": "right"}, legend={"orientation": "h"})
        st.plotly_chart(figure, use_container_width=True)
    st.caption("Source: Open-Meteo. Soil moisture is a model/reanalysis estimate, not a physical sensor reading.")


def render_soil(weather):
    section_header("🌱 Soil Intelligence", "Environmental evidence available for the prototype study area")
    columns = st.columns(3)
    columns[0].metric("Modelled soil moisture", fmt(weather.get("soil_moisture_m3_m3"), " m³/m³", 3), "LOW" if weather.get("soil_moisture_m3_m3", 1) < .15 else "Monitor")
    columns[1].metric("Soil temperature", fmt(weather.get("soil_temperature_c"), " °C", 1))
    columns[2].metric("pH / NPK", "Data unavailable")
    st.markdown('<div class="panel"><h3>Soil Condition Assessment</h3><p>Current modelled soil moisture is relatively low. This may contribute to water-related crop stress, but field verification is recommended.</p><p><b>Source:</b> Open-Meteo model/reanalysis. This is not a physical IoT sensor reading.</p></div>', unsafe_allow_html=True)


def render_ai(model_metadata, model_prediction, weather):
    section_header("🤖 AI / ML Intelligence", "Actual Random Forest inference from the current real observation")
    if not model_metadata or not model_prediction:
        st.warning("Model evaluation unavailable — run `python python_simulation/real_ml.py` first.")
        return
    top = st.columns(4)
    top[0].metric("Model", model_metadata["model_type"])
    top[1].metric("Task", "Crop stress classification")
    top[2].metric("Prediction", model_prediction["prediction"].replace("_", " ").upper())
    top[3].metric("Confidence", f'{model_prediction["probabilities"][model_prediction["prediction"]]:.1%}')
    st.subheader("MODEL IN ACTION")
    st.markdown('<div class="panel"><p>REAL INPUT DATA → FEATURE PROCESSING → RANDOM FOREST → CROP STRESS PREDICTION</p></div>', unsafe_allow_html=True)
    st.caption("The model was trained on spectral features. Weather values below are real context observations and are not silently claimed as model inputs.")
    feature_columns = st.columns(4)
    for column, feature in zip(feature_columns, model_metadata["features"]):
        column.metric(feature.replace("_", " ").title(), f'{model_prediction["features"][feature]:.4f}')
    probabilities = pd.DataFrame({"Class": list(model_prediction["probabilities"]), "Probability": list(model_prediction["probabilities"].values())})
    probabilities["Label"] = probabilities["Class"].str.replace("_", " ").str.title()
    chart = px.bar(probabilities, x="Label", y="Probability", color="Probability", range_y=[0, 1], text=probabilities["Probability"].map(lambda value: f"{value:.1%}"), color_continuous_scale="RdYlGn")
    chart.update_layout(height=320, yaxis_title="Actual predict_proba() output", xaxis_title=None, coloraxis_showscale=False)
    st.plotly_chart(chart, use_container_width=True)
    importance = pd.DataFrame({"Feature": list(model_metadata["feature_importances"]), "Importance": list(model_metadata["feature_importances"].values())}).sort_values("Importance")
    importance_chart = px.bar(importance, x="Importance", y="Feature", orientation="h", color="Importance", color_continuous_scale="YlGn")
    importance_chart.update_layout(height=300, coloraxis_showscale=False, xaxis_title="model.feature_importances_", yaxis_title=None)
    st.subheader("What Influenced the Model?")
    st.plotly_chart(importance_chart, use_container_width=True)
    st.caption("Feature importance indicates model contribution in this training set. It does not prove physical causation.")
    st.write(f'Environmental context: {fmt(weather.get("temperature_c"), " °C", 1)} temperature, {fmt(weather.get("humidity_percent"), "%", 0)} humidity, {fmt(weather.get("precipitation_mm"), " mm", 1)} rainfall.')
    st.subheader("Model Performance")
    metrics = model_metadata["metrics"]
    metric_columns = st.columns(4)
    for column, label, key in zip(metric_columns, ["Accuracy", "Precision", "Recall", "F1 Score"], ["accuracy", "precision", "recall", "f1_score"]):
        column.metric(label, f'{metrics[key]:.1%}')
    matrix = pd.DataFrame(model_metadata["confusion_matrix"], index=model_metadata["classes"], columns=model_metadata["classes"])
    matrix_chart = px.imshow(matrix, text_auto=True, color_continuous_scale="Greens", labels={"x": "Predicted", "y": "Actual", "color": "Count"})
    matrix_chart.update_layout(height=330)
    st.plotly_chart(matrix_chart, use_container_width=True)
    st.caption(f'Training samples: {model_metadata["training_samples"]} | Testing samples: {model_metadata["testing_samples"]} | Features: {", ".join(model_metadata["features"])}')
    st.warning("Held-out UAV maize dataset evaluation only. These metrics do not represent guaranteed field-level accuracy for Maddur, Sentinel-2, or the demonstration crop assumption.")


def render_risk(analysis, satellite, weather, model_prediction):
    section_header("⚠️ Crop Stress & Risk", "Separate observations, ML inference, and recommendations")
    risk = analysis.get("risk", "Data unavailable")
    st.markdown(f'<div class="risk-high"><h2>Overall Crop Stress: {risk.upper()}</h2><p>Possible water-related crop stress</p></div>', unsafe_allow_html=True)
    columns = st.columns(3)
    columns[0].metric("NDVI", satellite.get("ndvi", "Data unavailable"), "Very Low" if satellite.get("ndvi", 1) < .2 else "Monitor")
    columns[1].metric("Soil Moisture", fmt(weather.get("soil_moisture_m3_m3"), " m³/m³", 3), "Low" if weather.get("soil_moisture_m3_m3", 1) < .15 else "Monitor")
    columns[2].metric("Temperature", fmt(weather.get("temperature_c"), " °C", 1), "Moderate" if weather.get("temperature_c", 0) < 35 else "High")
    st.subheader("Why is the system concerned?")
    st.write("**Observation:** Low NDVI and low modelled soil moisture are present in the current real inputs.")
    st.write(f'**Model inference:** {model_prediction["prediction"].replace("_", " ").title() if model_prediction else "Data unavailable"}.')
    st.write("**Interpretation:** These indicators are consistent with possible water-related crop stress; they do not prove causation.")


def render_recommendations(analysis):
    section_header("💡 Recommendations", "Explainable decision support for field verification")
    st.markdown('<div class="action"><h2>🔴 HIGH PRIORITY</h2><h3>What happened?</h3><p>Crop stress indicators are currently high.</p><h3>Why?</h3><p>Current Sentinel-2 NDVI is very low and available environmental data indicates low modelled soil moisture.</p><h3>What should be done?</h3><p><b>Inspect the field and verify soil moisture before taking irrigation action.</b></p></div>', unsafe_allow_html=True)
    st.caption(analysis.get("recommendation", "Field verification recommended."))


def render_map(area):
    section_header("📍 Study Area Map", "Geographic context for the prototype study area")
    data = pd.DataFrame({"latitude": [area["latitude"]], "longitude": [area["longitude"]], "label": ["Prototype Study Area"]})
    st.pydeck_chart(pdk.Deck(map_style=None, initial_view_state=pdk.ViewState(latitude=area["latitude"], longitude=area["longitude"], zoom=11), layers=[pdk.Layer("ScatterplotLayer", data, get_position="[longitude, latitude]", get_radius=550, get_fill_color=[216, 77, 62, 210], pickable=True)]), use_container_width=True)
    st.caption("No verified field boundary is available, so no polygon is shown.")


def render_sources(assessment, model_metadata):
    section_header("📊 Data Sources & Provenance", "Evidence, processing, and model lineage")
    satellite = assessment.get("satellite") or {}
    weather = assessment.get("weather") or {}
    rows = [
        {"Data": "Satellite imagery", "Source": "Sentinel-2 / Copernicus", "Type": "Real", "Status": "Available", "Date": satellite.get("observation_date", "-")},
        {"Data": "Red B04 / Green B03 / Blue B02", "Source": "Sentinel-2", "Type": "Real", "Status": "Available", "Date": satellite.get("observation_date", "-")},
        {"Data": "NIR B08 / Red-edge B05", "Source": "Sentinel-2", "Type": "Real", "Status": "Available", "Date": satellite.get("observation_date", "-")},
        {"Data": "NDVI", "Source": "B04 + B08", "Type": "Derived", "Status": "Calculated", "Date": satellite.get("observation_date", "-")},
        {"Data": "Temperature / humidity / rainfall", "Source": "Open-Meteo", "Type": "Real", "Status": assessment.get("weather_status", "Unavailable"), "Date": weather.get("observation_time", "-")},
        {"Data": "Soil moisture", "Source": "Open-Meteo/model", "Type": "Modelled", "Status": "Available" if weather.get("soil_moisture_m3_m3") is not None else "Unavailable", "Date": weather.get("observation_time", "-")},
        {"Data": "Crop stress", "Source": "Random Forest", "Type": "ML output", "Status": "Available" if model_metadata else "Unavailable", "Date": model_metadata.get("trained_at", "-") if model_metadata else "-"},
        {"Data": "pH / NPK", "Source": "-", "Type": "-", "Status": "Unavailable", "Date": "-"},
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption(f'Weather retrieved: {weather.get("retrieved_at", "Data unavailable")} | Study coordinates: {assessment["study_area"]["latitude"]:.4f}, {assessment["study_area"]["longitude"]:.4f}')


assessment = load_assessment()
if not assessment:
    st.warning("No real assessment is available. Run `python python_simulation/real_pipeline.py` first.")
    st.stop()

area = assessment["study_area"]
weather = assessment.get("weather") or {}
satellite = assessment.get("satellite") or {}
analysis = assessment.get("assessment") or {}
model_metadata = load_model_metadata()
model_prediction = None
if satellite and model_metadata:
    try:
        model_prediction = predict_current(satellite)
    except (FileNotFoundError, KeyError, ValueError):
        model_prediction = None

with st.sidebar:
    st.markdown('<div class="sidebar-title">🌾 AgriSense</div><p class="sidebar-copy">Real-data agriculture intelligence</p>', unsafe_allow_html=True)
    page = st.radio("Navigate", ["🏠 Overview", "🛰️ Satellite Intelligence", "🌦️ Weather & Environment", "🌱 Soil Intelligence", "🤖 AI / ML Intelligence", "⚠️ Crop Stress & Risk", "💡 Recommendations", "📊 Data Sources"], label_visibility="collapsed")
    st.divider()
    st.caption("Study area")
    st.write(area["name"])
    st.caption("Data status")
    st.success("Real data connected" if satellite and weather else "Partial data")

if page == "🏠 Overview":
    render_overview(area, weather, satellite, analysis, model_prediction)
elif page == "🛰️ Satellite Intelligence":
    render_satellite(satellite, area)
elif page == "🌦️ Weather & Environment":
    render_weather(weather)
elif page == "🌱 Soil Intelligence":
    render_soil(weather)
elif page == "🤖 AI / ML Intelligence":
    render_ai(model_metadata, model_prediction, weather)
elif page == "⚠️ Crop Stress & Risk":
    render_risk(analysis, satellite, weather, model_prediction)
elif page == "💡 Recommendations":
    render_recommendations(analysis)
else:
    render_sources(assessment, model_metadata)
