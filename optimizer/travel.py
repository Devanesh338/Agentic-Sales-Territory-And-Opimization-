import os
import json
import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict
from groq import Groq

# Use environment variable for the API key in production
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL = "llama-3.3-70b-versatile"

groq_client = None
if GROQ_API_KEY and not GROQ_API_KEY.startswith("YOUR_"):
    try:
        groq_client = Groq(api_key=GROQ_API_KEY)
    except Exception:
        groq_client = None

_REGION_SPEED_CACHE: Dict[str, dict] = {}

def get_dynamic_region_params(city: str, region: str, doc_coords: Optional[pd.DataFrame] = None) -> dict:
    cache_key = f"{city}::{region}"
    if cache_key in _REGION_SPEED_CACHE:
        return _REGION_SPEED_CACHE[cache_key]

    coord_context = ""
    if doc_coords is not None and not doc_coords.empty:
        c_lat, c_lon = doc_coords['Latitude'].mean(), doc_coords['Longitude'].mean()
        min_lat, max_lat = doc_coords['Latitude'].min(), doc_coords['Latitude'].max()
        min_lon, max_lon = doc_coords['Longitude'].min(), doc_coords['Longitude'].max()
        coord_context = f"Geographic Center: ({c_lat:.4f}, {c_lon:.4f}) | Bounding Box: [{min_lat:.4f}, {max_lat:.4f}], [{min_lon:.4f}, {max_lon:.4f}]"

    if groq_client:
        prompt = f"""
        You are a GIS transit and urban traffic specialist.
        Provide realistic field sales travel estimates for:
        - City: {city}
        - Sub-Region: {region}
        - {coord_context}

        Requirements:
        1. "average_speed_kmh": Average realistic driving speed in km/h (typically 15.0 - 24.0 for dense metro cores, 25.0 - 35.0 for outer corridors, 35.0 - 48.0 for semi-urban).
        2. "circuity_factor": Actual road distance multiplier over Haversine straight-line distance (typically 1.22 to 1.45).
        3. "reasoning": 1 concise sentence describing the urban density/road grid conditions.

        Return ONLY a JSON object:
        {{
            "average_speed_kmh": 20.0,
            "circuity_factor": 1.34,
            "reasoning": "High-density urban area with frequent traffic signals."
        }}
        """
        try:
            res = groq_client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {"role": "system", "content": "You are a GIS transportation expert. Output raw valid JSON only."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                response_format={"type": "json_object"}
            )
            data = json.loads(res.choices[0].message.content)
            params = {
                "speed_kmh": float(data.get("average_speed_kmh", 30.0)),
                "circuity": float(data.get("circuity_factor", 1.30)),
                "reasoning": data.get("reasoning", "Estimated via regional geographic profile.")
            }
            _REGION_SPEED_CACHE[cache_key] = params
            return params
        except Exception:
            pass

    default_params = {"speed_kmh": 30.0, "circuity": 1.30, "reasoning": "Standard baseline default speed applied."}
    _REGION_SPEED_CACHE[cache_key] = default_params
    return default_params

def calculate_travel_time(lat1: float, lon1: float, lat2: float, lon2: float, avg_speed_kmh: float = 30.0, circuity: float = 1.30) -> float:
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2.0) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    road_km = R * c * circuity
    return (road_km / avg_speed_kmh) * 60.0

def compute_vectorized_travel_matrix(docs: pd.DataFrame, reps: pd.DataFrame, avg_speed_kmh: float, circuity: float) -> Tuple[np.ndarray, np.ndarray]:
    d_lats = np.radians(docs["Latitude"].values)[:, np.newaxis]
    d_lons = np.radians(docs["Longitude"].values)[:, np.newaxis]
    r_lats = np.radians(reps["Latitude"].values)[np.newaxis, :]
    r_lons = np.radians(reps["Longitude"].values)[np.newaxis, :]

    dlat = r_lats - d_lats
    dlon = r_lons - d_lons

    R = 6371.0
    a = np.sin(dlat / 2.0) ** 2 + np.cos(d_lats) * np.cos(r_lats) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))

    road_dist_matrix = R * c * circuity
    travel_time_matrix = (road_dist_matrix / avg_speed_kmh) * 60.0
    return road_dist_matrix, travel_time_matrix
