"""Parse and format geospatial telemetry for tower and drone inspection."""

from __future__ import annotations

import json
from io import StringIO
from typing import Any

import pandas as pd


def telemetry_from_dataframe(df: pd.DataFrame) -> str:
    """Convert telemetry DataFrame to a structured text summary for the LLM."""
    lines = [
        "## Geospatial Telemetry Summary",
        f"- Total records: {len(df)}",
        f"- Columns: {', '.join(df.columns.tolist())}",
        "",
        "### Sample Records (first 10)",
        df.head(10).to_string(index=False),
        "",
        "### Statistical Summary",
        df.describe(include="all").to_string(),
    ]
    return "\n".join(lines)


def telemetry_from_form(
    tower_lat: float,
    tower_lon: float,
    tower_alt_m: float,
    drone_records: list[dict[str, Any]],
) -> str:
    """Build telemetry text from Streamlit form inputs."""
    lines = [
        "## Tower Location",
        f"- Latitude: {tower_lat}",
        f"- Longitude: {tower_lon}",
        f"- Altitude (m): {tower_alt_m}",
        "",
        "## Drone Flight Telemetry",
        f"- Flight points recorded: {len(drone_records)}",
    ]

    if drone_records:
        df = pd.DataFrame(drone_records)
        lines.extend(
            [
                "",
                "### Flight Path Data",
                df.to_string(index=False),
            ]
        )

        if {"latitude", "longitude"}.issubset(df.columns):
            lines.extend(
                [
                    "",
                    "### Spatial Extents",
                    f"- Lat range: {df['latitude'].min():.6f} to {df['latitude'].max():.6f}",
                    f"- Lon range: {df['longitude'].min():.6f} to {df['longitude'].max():.6f}",
                ]
            )
        if "altitude_m" in df.columns:
            lines.append(
                f"- Altitude range (m): {df['altitude_m'].min():.1f} to {df['altitude_m'].max():.1f}"
            )

    return "\n".join(lines)


def parse_telemetry_file(file_bytes: bytes, filename: str) -> str:
    """Parse uploaded CSV or JSON telemetry file."""
    name = filename.lower()

    if name.endswith(".csv"):
        df = pd.read_csv(StringIO(file_bytes.decode("utf-8")))
        return telemetry_from_dataframe(df)

    if name.endswith(".json"):
        data = json.loads(file_bytes.decode("utf-8"))
        if isinstance(data, list):
            df = pd.DataFrame(data)
            return telemetry_from_dataframe(df)
        if isinstance(data, dict):
            return json.dumps(data, indent=2)
        raise ValueError("JSON telemetry must be a list of records or an object.")

    if name.endswith(".geojson"):
        data = json.loads(file_bytes.decode("utf-8"))
        features = data.get("features", [])
        records = []
        for feature in features:
            props = feature.get("properties", {})
            geom = feature.get("geometry", {})
            coords = geom.get("coordinates", [])
            record = dict(props)
            if geom.get("type") == "Point" and len(coords) >= 2:
                record.setdefault("longitude", coords[0])
                record.setdefault("latitude", coords[1])
                if len(coords) >= 3:
                    record.setdefault("altitude_m", coords[2])
            records.append(record)
        if records:
            return telemetry_from_dataframe(pd.DataFrame(records))
        return json.dumps(data, indent=2)

    raise ValueError("Unsupported telemetry format. Use CSV, JSON, or GeoJSON.")
