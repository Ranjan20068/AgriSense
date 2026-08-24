# IoT-Enabled Smart Agriculture Monitoring System

This project is an explainable smart-agriculture prototype for SIH. It uses one
real agricultural study area in Maddur, Mandya district, Karnataka, and
combines a real Sentinel-2 observation with real Open-Meteo weather data. The
dashboard calculates NDVI from Sentinel-2 Red and NIR pixels and produces
explainable crop-stress decision support.

## What the Project Does

The system reads or calculates:

- Model/reanalysis soil moisture estimate
- Temperature
- Humidity
- Light intensity
- Evapotranspiration
- Sentinel-2 Band 4 (Red) and Band 8 (NIR) reflectance

The decision engine uses the measurements to:

- Calculate NDVI from actual satellite observations
- Classify vegetation health from the calculated NDVI
- Combine NDVI and environmental observations into a transparent stress analysis
- Show provenance, acquisition time, location, and unavailable fields honestly

The project has two decision modes:

- **Real-data mode:** Uses public Sentinel-2 and Open-Meteo data without API
	credentials.
- **Legacy rules/ML mode:** The original sensor simulator and classifier remain
	available for Phase 1 experimentation, but they are not used by the real-data
	dashboard.

## Project Structure

```text
main.py                         Legacy Python simulation entry point
requirements.txt                Python dependencies
python_simulation/              Real ingestion, NDVI, analysis, and legacy modules
dashboard/dashboard_app.py     Real-data Streamlit monitoring dashboard
data/                           Sensor logs and training data
outputs/                        Trained model and model metadata
arduino_code/                   ESP32 and MQTT implementation
circuit_diagram/                Wokwi circuit configuration
docs/architecture.md            System architecture and data flow
docs/phase-2-satellite.md       Sentinel-2 / Red-NIR / NDVI explanation
```

## Requirements

- Python 3.9 or newer
- `pip`
- macOS, Linux, or Windows

Real hardware and private API credentials are not required for the prototype.

## Setup

From the project root, create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the Real-Data Pipeline

The selected prototype study area is **Maddur Agricultural Study Area** in
Mandya district, Karnataka (`12.5794, 77.0422`). Its crop is labeled
`Demonstration crop assumption: paddy`; this is not claimed ground truth for a
specific farmer or field.

Run the ingestion pipeline from the project root:

```bash
python python_simulation/real_pipeline.py
```

The pipeline:

1. Retrieves current weather and environmental values from Open-Meteo.
2. Searches the public Sentinel-2 L2A STAC catalog for the latest suitable
	observation near the study area.
3. Reads the actual B04 (Red) and B08 (NIR) cloud-optimized GeoTIFF pixels.
4. Calculates `NDVI = (NIR - Red) / (NIR + Red)`.
5. Stores the assessment and provenance in `data/real/latest_assessment.json`.

Train the visible AI baseline after the real-data pipeline:

```bash
python python_simulation/real_ml.py
```

The model uses the public **UAV-Based Multispectral Maize Dataset for Water
Stress and Rust Detection (Subset)** from Zenodo record
[19108517](https://doi.org/10.5281/zenodo.19108517). It is real UAV field
imagery, licensed **CC BY 4.0**, and provides labeled `healthy`, `low_stress`,
`high_stress`, `rust`, and `bare_soil` patch classes. The prototype trains only
on the first three crop-condition classes and extracts mean spectral features:
NDVI, Red, NIR, and red-edge reflectance.

This dataset is not a perfect match for Maddur: it is UAV maize imagery, while
the current study area uses Sentinel-2 and a clearly labeled demonstration crop
assumption. The dashboard therefore labels the Random Forest as a transfer
baseline and reports held-out dataset metrics as non-field-validated. Current
prediction probabilities come directly from `predict_proba()`; no confidence or
metrics are hardcoded.

No random or synthetic fallback is used. If a source fails, the dashboard
shows the last available real observation or `Data unavailable`.

## Start the Dashboard

Run the pipeline first, then start Streamlit:

```bash
python python_simulation/real_pipeline.py
python python_simulation/real_ml.py
streamlit run dashboard/dashboard_app.py
```

Open the local URL shown by Streamlit, usually `http://localhost:8501`.
The dashboard uses a persistent sidebar to navigate between Overview, Satellite
Intelligence, Weather & Environment, Soil Intelligence, AI / ML Intelligence,
Crop Stress & Risk, Recommendations, and Data Sources. With one satellite
observation, it correctly displays that an NDVI trend is unavailable.

The AI / ML page runs the saved Random Forest against the current real
Sentinel-2 spectral features and displays the actual prediction probabilities,
feature importances, held-out metrics, and confusion matrix. Weather values are
shown as environmental context because the licensed training dataset does not
provide matching weather fields; they are not silently claimed as model inputs.

## Legacy Simulation

The original Phase 1 simulator is retained for development experiments. It
uses synthetic values and must not be presented as real farm evidence:

```bash
python main.py
```

Useful examples:

```bash
# Simulate dry soil for 20 cycles, with half a second between readings
python main.py --scenario dry_soil --cycles 20 --interval 0.5

# Test other scenarios: normal, hot_day, low_water, or night
python main.py --scenario hot_day --cycles 10

# Run the legacy simulation with the trained ML model
python main.py --mode ml --cycles 20 --interval 0.5
```

Available options:

```text
--scenario   normal | dry_soil | hot_day | low_water | night
--cycles     Number of readings to generate (default: 10)
--interval   Seconds between readings (default: 1.0)
--mode       rules | ml (default: rules)
```

## Legacy ML Model

The training script creates a fresh synthetic dataset of 1,200 records, trains
Decision Tree and Logistic Regression classifiers, evaluates both models, and
saves the Decision Tree used by the application:

```bash
python python_simulation/train_model.py
```

Generated files:

- `data/training_data.csv`
- `outputs/irrigation_model.pkl`
- `outputs/model_metadata.json`

Run training before using `--mode ml`. If the model is unavailable, `main.py`
falls back to rules mode for that cycle.

## Satellite / Multispectral Component

The real-data pipeline implements the NDVI flow:

```text
Band 4 (Red) + Band 8 (NIR) -> NDVI -> Vegetation health -> Dashboard
```

Sentinel-2 B04/B08 values are sampled from a public cloud-hosted product. See
[docs/phase-2-satellite.md](docs/phase-2-satellite.md) for the formula and
interpretation. A time series is intentionally not shown when only one real
observation is available.

## Explainable Stress Analysis

The analysis combines NDVI with Open-Meteo temperature and modelled soil
moisture to identify an explainable **possible crop-stress pattern**. It does
not claim causality or replace field verification. See
[docs/phase-3-sensor-satellite-fusion.md](docs/phase-3-sensor-satellite-fusion.md).

## Optional ESP32 Version

The Arduino sketch in `arduino_code/smart_agriculture_esp32.ino` reads a DHT22,
soil-moisture sensor, and LDR, controls a relay-based pump, and publishes JSON
sensor data over MQTT. It is also intended to work in the Wokwi simulator.

To use it:

1. Open the sketch in Arduino IDE or create an ESP32 project in Wokwi.
2. Install the ESP32 board package and the `DHT sensor library` and
	 `PubSubClient` libraries.
3. Connect the sensors and relay using the pin definitions in the sketch.
4. Upload the sketch or start the Wokwi simulation.
5. Open the Serial Monitor at `115200` baud.

The sketch uses the public MQTT broker `broker.hivemq.com` and publishes to
the topic `farm/node1/data`. Use a private broker for production deployments.

## Data Flow

```text
Sensors or simulator
				-> threshold or ML decision engine
				-> pump state and alerts
				-> CSV logger
				-> Streamlit dashboard
```

For the detailed architecture, see [docs/architecture.md](docs/architecture.md).

## Troubleshooting

**`ModuleNotFoundError`**

Activate `.venv` and install the requirements again:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Dashboard says no data is available**

Run `python main.py --cycles 20` and refresh the dashboard.

**ML mode says the model is missing**

Run `python python_simulation/train_model.py` first.
