"""Interpretable Visual Leaf Disease Screening Engine for AgriSense Quick Crop Check.

Trained on verified real PlantVillage benchmark images (CC BY-SA 4.0).
Extracts physical color moments, HSV spectral distributions, and edge/texture roughness.
"""

import io
import json
import os
import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "data" / "real" / "plantvillage_subset"
MODEL_PATH = ROOT / "outputs" / "vision_leaf_model.pkl"
METADATA_PATH = ROOT / "outputs" / "vision_leaf_metadata.json"

CLASSES = [
    "Grape___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
]

CLEAN_LABELS = {
    "Grape___healthy": "Healthy Grape Leaf",
    "Grape___Black_rot": "Grape Black Rot (Guignardia bidwellii)",
    "Grape___Esca_(Black_Measles)": "Grape Esca / Black Measles (Phaeomoniella)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": "Grape Leaf Blight (Isariopsis Leaf Spot)",
}

SYMPTOM_DESCRIPTIONS = {
    "Grape___healthy": "Uniform green canopy leaf with intact cellular structure and no visible fungal/bacterial lesions.",
    "Grape___Black_rot": "Circular, reddish-brown necrotic spots on foliage, developing minute black pycnidia spore bodies with dark margins.",
    "Grape___Esca_(Black_Measles)": "Tiger-stripe pattern of interveinal chlorosis and necrosis; leaves show distinctive yellow-to-brown banding between veins.",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": "Irregular angular brown lesions with chlorotic yellow halos, predominantly on mature lower foliage.",
}


def extract_image_features(image_input):
    """Extract physical color, HSV spectrum, and texture gradient features from a leaf image."""
    if isinstance(image_input, (str, Path)):
        img = Image.open(image_input).convert("RGB")
    elif isinstance(image_input, bytes):
        img = Image.open(io.BytesIO(image_input)).convert("RGB")
    elif isinstance(image_input, Image.Image):
        img = image_input.convert("RGB")
    else:
        raise ValueError(f"Unsupported image input type: {type(image_input)}")

    # Resize to standard analysis resolution
    img = img.resize((128, 128), Image.Resampling.BILINEAR)
    arr_rgb = np.array(img, dtype=np.float32) / 255.0

    # Convert to HSV color space
    img_hsv = img.convert("HSV")
    arr_hsv = np.array(img_hsv, dtype=np.float32)

    h = arr_hsv[:, :, 0] / 255.0  # Hue: [0, 1]
    s = arr_hsv[:, :, 1] / 255.0  # Saturation: [0, 1]
    v = arr_hsv[:, :, 2] / 255.0  # Value/Brightness: [0, 1]

    # 1. RGB Color Moments (6 features)
    r_mean, r_std = float(np.mean(arr_rgb[:, :, 0])), float(np.std(arr_rgb[:, :, 0]))
    g_mean, g_std = float(np.mean(arr_rgb[:, :, 1])), float(np.std(arr_rgb[:, :, 1]))
    b_mean, b_std = float(np.mean(arr_rgb[:, :, 2])), float(np.std(arr_rgb[:, :, 2]))

    # 2. HSV Color Moments (6 features)
    h_mean, h_std = float(np.mean(h)), float(np.std(h))
    s_mean, s_std = float(np.mean(s)), float(np.std(s))
    v_mean, v_std = float(np.mean(v)), float(np.std(v))

    # 3. Spectral Histograms (captures lesion vs green proportions - 24 features)
    h_hist, _ = np.histogram(h, bins=8, range=(0.0, 1.0), density=True)
    s_hist, _ = np.histogram(s, bins=8, range=(0.0, 1.0), density=True)
    v_hist, _ = np.histogram(v, bins=8, range=(0.0, 1.0), density=True)

    # 4. Spatial Edge & Texture Gradient (captures lesion borders/roughness - 4 features)
    # Simple horizontal and vertical gradient intensity
    grad_x = np.abs(arr_rgb[:, 1:, :] - arr_rgb[:, :-1, :])
    grad_y = np.abs(arr_rgb[1:, :, :] - arr_rgb[:-1, :, :])
    grad_mean = float(np.mean(grad_x) + np.mean(grad_y)) / 2.0
    grad_std = float(np.std(grad_x) + np.std(grad_y)) / 2.0

    # Green-to-Red vegetative color index (VARI proxy)
    greenness = float((g_mean - r_mean) / (g_mean + r_mean + 1e-6))
    yellowness = float(np.mean((h > 0.10) & (h < 0.25)))  # Proportion of chlorotic yellow pixels

    features = [
        r_mean, r_std, g_mean, g_std, b_mean, b_std,
        h_mean, h_std, s_mean, s_std, v_mean, v_std,
        *h_hist.tolist(),
        *s_hist.tolist(),
        *v_hist.tolist(),
        grad_mean, grad_std, greenness, yellowness,
    ]
    return np.array(features, dtype=np.float32)


def train_vision_model():
    """Train the interpretable visual disease screening classifier on real PlantVillage images."""
    if not DATASET_DIR.exists():
        raise FileNotFoundError(f"PlantVillage subset directory not found at {DATASET_DIR}")

    X, y = [], []
    for cls in CLASSES:
        cls_folder = DATASET_DIR / cls
        if not cls_folder.exists():
            continue
        for img_path in sorted(cls_folder.iterdir()):
            if img_path.suffix.lower() in (".jpg", ".jpeg", ".png"):
                try:
                    feat = extract_image_features(img_path)
                    X.append(feat)
                    y.append(cls)
                except Exception:
                    continue

    if len(X) < 12:
        raise RuntimeError(f"Insufficient training samples ({len(X)} found). Need at least 12.")

    X = np.array(X)
    y = np.array(y)

    # Train Random Forest Classifier
    model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42, class_weight="balanced")
    model.fit(X, y)

    # Evaluate using Stratified K-Fold CV
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    scores = []
    for train_idx, test_idx in skf.split(X, y):
        fold_model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
        fold_model.fit(X[train_idx], y[train_idx])
        scores.append(accuracy_score(y[test_idx], fold_model.predict(X[test_idx])))

    cv_accuracy = float(np.mean(scores))
    classes_list = model.classes_.tolist()

    metadata = {
        "model_type": "RandomForestClassifier (100 Trees, MaxDepth 6)",
        "feature_count": int(X.shape[1]),
        "sample_count": int(len(X)),
        "classes": classes_list,
        "clean_labels": [CLEAN_LABELS.get(c, c) for c in classes_list],
        "cross_val_accuracy": round(cv_accuracy, 4),
        "dataset_source": "PlantVillage Benchmark Dataset (CC BY-SA 4.0)",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "limitations": "Visual symptom screening only. Does not replace physical laboratory cultures or field verification by extension officers.",
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("wb") as f:
        pickle.dump(model, f)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2))

    print(f"Vision model successfully trained on {len(X)} real leaf samples.")
    print(f"Cross-Validation Accuracy: {cv_accuracy:.1%}")
    print(f"Saved to: {MODEL_PATH}")
    return model, metadata


def load_vision_model():
    """Load the trained visual classifier from disk, or train if missing."""
    if not MODEL_PATH.exists():
        print("Vision model missing. Training on PlantVillage subset...")
        model, _ = train_vision_model()
        return model
    with MODEL_PATH.open("rb") as f:
        return pickle.load(f)


def predict_leaf_image(image_input):
    """Run visual disease symptom screening on a leaf photograph."""
    model = load_vision_model()
    features = extract_image_features(image_input)
    X = features.reshape(1, -1)

    predicted_cls = str(model.predict(X)[0])
    probabilities = model.predict_proba(X)[0]
    classes = model.classes_.tolist()

    prob_dict = {
        CLEAN_LABELS.get(c, c): round(float(p), 4)
        for c, p in zip(classes, probabilities)
    }

    confidence = float(np.max(probabilities))
    clean_label = CLEAN_LABELS.get(predicted_cls, predicted_cls)
    is_healthy = (predicted_cls == "Grape___healthy")
    symptom_desc = SYMPTOM_DESCRIPTIONS.get(predicted_cls, "Visual leaf condition analyzed.")

    return {
        "predicted_class": predicted_cls,
        "clean_label": clean_label,
        "confidence": confidence,
        "is_healthy": is_healthy,
        "probabilities": prob_dict,
        "symptom_description": symptom_desc,
        "disclaimer": "Possible early symptoms only. Field inspection by an extension officer is required for confirmation.",
    }


if __name__ == "__main__":
    train_vision_model()
