"""Opt-in reverse geocoding and nearby places for the original GPS stream."""

import json
import math
import os
from functools import lru_cache
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

from ..utils.timestamps import sample_nearest

CATEGORIES = {
    "supermarket": "commercial.supermarket",
    "shopping_mall": "commercial.shopping_mall",
    "convenience": "commercial.convenience",
    "marketplace": "commercial.marketplace",
    "commercial": "commercial",
    "restaurant": "catering.restaurant",
    "bus_station": "public_transport",
    "subway_station": "public_transport.subway",
}


def place_name(properties):
    """Prefer an English address and fall back to the available address parts."""
    for key in ("formatted_en", "formatted", "name:en", "name_en", "name", "address_line1"):
        if properties.get(key):
            return properties[key]
    parts = ("housenumber", "street", "city", "state", "country")
    return ", ".join(str(properties[k]) for k in parts if properties.get(k)) or None


def _geoapify(endpoint, **params):
    key = os.environ.get("GEOAPIFY_API_KEY")
    if not key:
        raise ValueError("Set GEOAPIFY_API_KEY for --geocode or provide LocationName.csv")
    query = urlencode(dict(params, apiKey=key, limit=1, lang="en"))
    try:
        with urlopen(f"https://api.geoapify.com/{endpoint}?{query}", timeout=20) as response:
            data = json.load(response)
    except (OSError, ValueError):
        # The request URL contains both coordinates and a credential.
        raise RuntimeError("Geoapify request failed. Check connectivity and API quota.") from None
    if "features" not in data:
        raise ValueError("Expected a GeoJSON feature collection from Geoapify")
    features = data["features"]
    return features[0]["properties"] if features else {}


def lookup_places(latitude, longitude, *, radius=200, request=_geoapify):
    """Attach the nearest place of each category, including its distance in meters."""
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ValueError("Invalid GPS coordinates")
    address = request("v1/geocode/reverse", lat=latitude, lon=longitude)
    result = {"location_name": place_name(address)}
    position = f"{longitude},{latitude}"
    for key, category in CATEGORIES.items():
        props = request("v2/places", categories=category, filter=f"circle:{position},{radius}",
                        bias=f"proximity:{position}")
        name, distance = place_name(props), props.get("distance")
        if name and isinstance(distance, (int, float)) and math.isfinite(distance):
            name = f"{name} ({distance:.1f}m)"
        result[key] = name
    return result


def geocode_locations(frame, lookup=lookup_places):
    """Sample GPS once per minute. Do not emit coordinates or keep a disk cache."""
    if not {"latitude", "longitude"} <= set(frame):
        raise ValueError("Location.csv needs latitude and longitude")
    sampled = sample_nearest(frame, 60, from_first=True)
    cached = lru_cache(maxsize=4096)(lookup)
    locations = [cached(float(lat), float(lon))
                 for lat, lon in zip(sampled.latitude, sampled.longitude)]
    result = sampled.filter(items=["time", "speed"]).copy()
    return result.join(pd.DataFrame(locations, index=sampled.index))
