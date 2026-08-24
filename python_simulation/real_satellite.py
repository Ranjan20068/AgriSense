"""Retrieve real Sentinel-2 observations and calculate NDVI from B04/B08."""

import csv
import json
from datetime import date, timedelta
from pathlib import Path
from urllib.request import Request, urlopen

from ndvi import calculate_ndvi, classify_ndvi

STAC_SEARCH_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"


def _search_latest_item(latitude, longitude, max_cloud_cover=40):
    end = date.today()
    payload = {
        "collections": ["sentinel-2-l2a"],
        "intersects": {"type": "Point", "coordinates": [longitude, latitude]},
        "datetime": f"{end - timedelta(days=730)}/{end.isoformat()}",
        "limit": 1,
        "sortby": [{"field": "datetime", "direction": "desc"}],
        "query": {"eo:cloud_cover": {"lt": max_cloud_cover}},
    }
    request = Request(
        STAC_SEARCH_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=30) as response:
        features = json.load(response).get("features", [])
    return features[0] if features else None


def fetch_latest_satellite_observation(latitude, longitude, max_cloud_cover=40):
    """Fetch and sample real Sentinel-2 B04 and B08 assets at one location.

    The public Planetary Computer STAC catalog supplies the item metadata and
    cloud-hosted COG assets. No Copernicus credentials are required.
    """
    item = _search_latest_item(latitude, longitude, max_cloud_cover)
    if not item:
        return None

    try:
        import rasterio
        import planetary_computer
        from rasterio.warp import transform
    except ImportError as error:
        raise RuntimeError("Install dependencies to read Sentinel-2 bands: pip install -r requirements.txt") from error

    red_asset = item["assets"].get("B04")
    green_asset = item["assets"].get("B03")
    blue_asset = item["assets"].get("B02")
    nir_asset = item["assets"].get("B08")
    red_edge_asset = item["assets"].get("B05")
    if not red_asset or not green_asset or not blue_asset or not nir_asset or not red_edge_asset:
        return None

    red_href = planetary_computer.sign(red_asset["href"])
    nir_href = planetary_computer.sign(nir_asset["href"])
    red_edge_href = planetary_computer.sign(red_edge_asset["href"])
    with rasterio.open(red_href) as red_source, rasterio.open(nir_href) as nir_source, rasterio.open(red_edge_href) as red_edge_source:
        x, y = transform("EPSG:4326", red_source.crs, [longitude], [latitude])
        row, column = red_source.index(x[0], y[0])
        red = float(red_source.read(1, window=((row, row + 1), (column, column + 1)))[0, 0])
        nir = float(nir_source.read(1, window=((row, row + 1), (column, column + 1)))[0, 0])
        edge_x, edge_y = transform("EPSG:4326", red_edge_source.crs, [longitude], [latitude])
        edge_row, edge_column = red_edge_source.index(edge_x[0], edge_y[0])
        red_edge = float(red_edge_source.read(1, window=((edge_row, edge_row + 1), (edge_column, edge_column + 1)))[0, 0])

    # Sentinel-2 L2A reflectance is scaled by 10,000.
    red_reflectance = red / 10000
    nir_reflectance = nir / 10000
    red_edge_reflectance = red_edge / 10000
    ndvi = calculate_ndvi(red_reflectance, nir_reflectance)
    health, detail = classify_ndvi(ndvi)
    properties = item.get("properties", {})
    return {
        "source": "Copernicus Sentinel-2 L2A via Microsoft Planetary Computer",
        "observation_date": properties.get("datetime", "")[:10],
        "red_reflectance": red_reflectance,
        "nir_reflectance": nir_reflectance,
        "red_edge_reflectance": red_edge_reflectance,
        "ndvi": ndvi,
        "crop_health": health,
        "health_detail": detail,
        "product_id": item.get("id", ""),
        "cloud_cover": properties.get("eo:cloud_cover"),
        "true_color_path": item.get("assets", {}).get("visual", {}).get("href", ""),
        "red_asset_href": red_asset["href"],
        "green_asset_href": green_asset["href"],
        "blue_asset_href": blue_asset["href"],
        "nir_asset_href": nir_asset["href"],
        "red_edge_asset_href": red_edge_asset["href"],
        "latitude": latitude,
        "longitude": longitude,
    }


def load_latest_satellite_observation(filepath):
    """Read a Copernicus Browser-exported Red/NIR observation, if present.

    The CSV intentionally starts empty. Values are never generated when a real
    B04/B08 export is unavailable.
    """
    path = Path(filepath)
    if not path.exists():
        return None
    with path.open(newline="") as file:
        rows = [row for row in csv.DictReader(file) if row.get("red_reflectance") and row.get("nir_reflectance")]
    if not rows:
        return None
    row = rows[-1]
    red, nir = float(row["red_reflectance"]), float(row["nir_reflectance"])
    ndvi = calculate_ndvi(red, nir)
    health, detail = classify_ndvi(ndvi)
    return {
        "source": "Copernicus Sentinel-2",
        "observation_date": row["observation_date"],
        "red_reflectance": red,
        "nir_reflectance": nir,
        "ndvi": ndvi,
        "crop_health": health,
        "health_detail": detail,
        "product_id": row.get("product_id", ""),
        "cloud_cover": row.get("cloud_cover", ""),
        "true_color_path": row.get("true_color_path", ""),
    }
