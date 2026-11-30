"""Read-only audit of the two original Excel sheets."""
from collections import Counter

import pandas as pd
from openpyxl import load_workbook

INSPECTIONS = "synthetic_listeria_lims_data"
WEATHER = "synthetic_weather_daily_101d"


def field_profile(frame, sheet):
    raw_types = [Counter() for _ in frame.columns]
    for row in sheet.iter_rows(min_row=2):
        for cell, counts in zip(row, raw_types, strict=True):
            if cell.value is not None:
                counts[cell.data_type] += 1
    return {
        col: {
            "excel_types": dict(types),
            "pandas_dtype": str(frame[col].dtype),
            "missing": int(frame[col].isna().sum()),
            "distinct": int(frame[col].nunique()),
        }
        for col, types in zip(frame.columns, raw_types, strict=True)
    }


def date_profile(series):
    dates = pd.to_datetime(series, format="%Y-%m-%d", errors="coerce")
    return dates, {
        "first": dates.min().date().isoformat(),
        "last": dates.max().date().isoformat(),
        "distinct": int(dates.nunique()),
        "invalid": int((dates.isna() & series.notna()).sum()),
    }


def audit_workbook(path):
    raw = load_workbook(path, read_only=True)
    try:
        with pd.ExcelFile(path, engine="openpyxl") as workbook:
            if set(workbook.sheet_names) != {INSPECTIONS, WEATHER}:
                raise ValueError(f"Unexpected worksheet list: {workbook.sheet_names}")
            inspections = workbook.parse(INSPECTIONS)
            weather = workbook.parse(WEATHER)
        report = {}
        for name, frame in [(INSPECTIONS, inspections), (WEATHER, weather)]:
            report[name] = {
                "rows": len(frame),
                "columns": len(frame.columns),
                "duplicate_rows": int(frame.duplicated().sum()),
                "fields": field_profile(frame, raw[name]),
                "coordinate_bounds": {
                    column: [float(frame[column].min()), float(frame[column].max())]
                    for column in ["lat", "lon"]
                },
                "coordinates_out_of_range": int(
                    ((~frame.lat.between(-90, 90) | ~frame.lon.between(-180, 180))
                     & frame[["lat", "lon"]].notna().all(axis=1)).sum()
                ),
            }
    finally:
        raw.close()

    lims = report[INSPECTIONS]
    lims["duplicate_keys"] = int(inspections.lims_data_key.dropna().duplicated().sum())
    lims["coordinate_pairs"] = len(inspections[["lat", "lon"]].drop_duplicates())
    lims["date_basis"] = inspections.date_basis.value_counts().to_dict()
    lims["address_sources"] = inspections.addr_source.value_counts().to_dict()
    _, lims["date"] = date_profile(inspections.mnfctur_de)
    lims["date_ranges_by_basis"] = {
        basis: date_profile(group.mnfctur_de)[1]
        for basis, group in inspections.groupby("date_basis")
    }

    obs = report[WEATHER]
    weather = weather.copy()
    weather["day"], obs["date"] = date_profile(weather.weather_date)
    dated = weather.dropna(subset=["day", "lat", "lon"])
    obs["duplicate_day_coordinate_keys"] = int(dated.duplicated(["day", "lat", "lon"]).sum())
    calendar = pd.date_range(dated.day.min(), dated.day.max(), freq="D")
    obs["calendar_days"] = len(calendar)
    obs["dates_missing_everywhere"] = len(calendar.difference(dated.day))
    obs["sites"] = []
    for (lat, lon), group in dated.groupby(["lat", "lon"]):
        present = pd.DatetimeIndex(group.day.unique())
        missing = calendar.difference(present)
        inside = missing[(missing >= present.min()) & (missing <= present.max())]
        obs["sites"].append({
            "lat": float(lat), "lon": float(lon), "days": len(present),
            "first": present.min().date().isoformat(), "last": present.max().date().isoformat(),
            "missing_calendar": len(missing), "missing_inside": len(inside),
            "first_missing": missing[0].date().isoformat() if len(missing) else None,
        })
    return report
