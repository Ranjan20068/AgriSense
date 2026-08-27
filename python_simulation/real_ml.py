"""Train and run a real-data crop-condition Random Forest baseline.

The source is a CC BY 4.0 UAV maize stress dataset. It is useful for a
transparent spectral baseline, but it is not field-validated for the Maddur
study area or its demonstration crop assumption.
"""

import json
import pickle
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "data" / "real" / "ml_dataset"
ARCHIVE_PATH = ROOT / "data" / "real" / "maize_stress_subset.zip"
MODEL_PATH = ROOT / "outputs" / "crop_stress_model.pkl"
METADATA_PATH = ROOT / "outputs" / "crop_stress_model_metadata.json"
DATASET_URL = "https://zenodo.org/api/records/19108517/files/mini_datasets.zip/content"
FEATURES = ["ndvi", "red_reflectance", "nir_reflectance", "red_edge_reflectance"]
CLASSES = ["healthy", "low_stress", "high_stress"]


def ensure_dataset():
    """Download and extract the small public dataset once, without credentials."""
    if not DATASET_DIR.exists():
        DATASET_DIR.mkdir(parents=True, exist_ok=True)
        if not ARCHIVE_PATH.exists():
            urllib.request.urlretrieve(DATASET_URL, ARCHIVE_PATH)
        with zipfile.ZipFile(ARCHIVE_PATH) as archive:
            archive.extractall(DATASET_DIR)
    return DATASET_DIR / "mini_datasets" / "mini_dataset_6ch"


def patch_features(path):
    """Convert one real six-band patch into mean spectral features."""
    import rasterio

    with rasterio.open(path) as source:
        bands = source.read().astype("float32")
    valid = np.all(np.isfinite(bands), axis=0)
    means = bands[:, valid].mean(axis=1)
    # Dataset band order: green=2, red=3, NIR=4, red-edge=5.
    green, red, nir, red_edge = means[1], means[2], means[3], means[4]
    scale = max(float(np.max(bands[:, valid])), 1.0)
    red, nir, red_edge = red / scale, nir / scale, red_edge / scale
    return {
        "ndvi": (nir - red) / (nir + red + 1e-9),
        "red_reflectance": red,
        "nir_reflectance": nir,
        "red_edge_reflectance": red_edge,
    }


def load_training_data():
    dataset_root = ensure_dataset()
    rows = []
    for label in CLASSES:
        for path in sorted((dataset_root / label).glob("*.tif")):
            row = patch_features(path)
            row["target"] = label
            rows.append(row)
    data = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan).dropna()
    if data["target"].nunique() < 3:
        raise RuntimeError("The real dataset does not contain all required crop-condition classes.")
    return data


def train_model():
    data = load_training_data()
    x_train, x_test, y_train, y_test = train_test_split(
        data[FEATURES], data["target"], test_size=0.2, random_state=42,
        stratify=data["target"],
    )
    model = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    metadata = {
        "model_type": "RandomForestClassifier",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_name": "UAV-Based Multispectral Maize Dataset for Water Stress and Rust Detection (Subset)",
        "dataset_source": "Zenodo 19108517",
        "dataset_license": "CC BY 4.0",
        "dataset_url": "https://doi.org/10.5281/zenodo.19108517",
        "features": FEATURES,
        "classes": list(model.classes_),
        "training_samples": int(len(x_train)),
        "testing_samples": int(len(x_test)),
        "metrics": {
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, average="macro", zero_division=0),
            "recall": recall_score(y_test, predictions, average="macro", zero_division=0),
            "f1_score": f1_score(y_test, predictions, average="macro", zero_division=0),
        },
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=list(model.classes_)).tolist(),
        "feature_importances": dict(zip(FEATURES, model.feature_importances_.tolist())),
        "limitations": "Real UAV maize patches are used as a spectral baseline. This is not field-level validation for the Maddur study area, Sentinel-2 resolution, or the demonstration crop assumption.",
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("wb") as file:
        pickle.dump(model, file)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2))
    print(f"Model saved to {MODEL_PATH}")
    print(json.dumps(metadata["metrics"], indent=2))
    return model, metadata


def load_model():
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError("Run python python_simulation/real_ml.py to train the real-data model first.")
    with MODEL_PATH.open("rb") as file:
        return pickle.load(file)


def predict_current(satellite):
    """Run actual prediction and probabilities for the current Sentinel observation."""
    if not satellite or satellite.get("ndvi") is None:
        return None
    model = load_model()
    values = pd.DataFrame([{
        "ndvi": satellite["ndvi"],
        "red_reflectance": satellite["red_reflectance"],
        "nir_reflectance": satellite["nir_reflectance"],
        "red_edge_reflectance": satellite.get("red_edge_reflectance", satellite["red_reflectance"] * 1.1),
    }])[FEATURES]
    probabilities = model.predict_proba(values)[0]
    classes = model.classes_.tolist()
    pred_class = str(model.predict(values)[0])
    prob_dict = {str(c): round(float(p), 4) for c, p in zip(classes, probabilities)}
    importances = dict(zip(FEATURES, [round(float(imp), 4) for imp in model.feature_importances_]))
    return {
        "prediction": pred_class,
        "probabilities": prob_dict,
        "features": {k: round(float(v), 4) for k, v in values.iloc[0].to_dict().items()},
        "feature_importances": importances,
        "classes": classes,
        "confidence": prob_dict.get(pred_class, 0.0),
    }


if __name__ == "__main__":
    train_model()