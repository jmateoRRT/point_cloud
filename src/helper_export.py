"""
helper_export.py
~~~~~~~~~~~~~~~~
Utilities for exporting weekly plate measurement results to a master Excel database
and for saving/loading area profiles for cross-week or cross-project comparison.

Typical end-of-notebook usage::

    from src.helper_export import export_week_to_db, export_area_profiles, load_area_profiles

    plates = {
        "RP_L":  {"ds": dsRP_L,    "plate_type": "resulting", "side": "left"},
        "RP_R":  {"ds": dsRP_R,    "plate_type": "resulting", "side": "right"},
        "WP_LB": {"ds": dsUPPER_L, "plate_type": "wear",      "side": "left"},
        "WP_LO": {"ds": dsDOWN_L,  "plate_type": "wear",      "side": "left"},
        "WP_RB": {"ds": dsUPPER_R, "plate_type": "wear",      "side": "right"},
        "WP_RO": {"ds": dsDOWN_R,  "plate_type": "wear",      "side": "right"},
    }
    export_week_to_db(week=51, year=2025, plates=plates, db_path="weekly_summary.xlsx")
    export_area_profiles([dsRP_L, dsRP_R], filename="week51_resulting", path="data/profiles")
    export_area_profiles([dsUPPER_L, dsDOWN_L, dsUPPER_R, dsDOWN_R], filename="week51_wear", path="data/profiles")
"""

import json
import os

import numpy as np
import pandas as pd


# ── Summary sheet ──────────────────────────────────────────────────────────────

_SUMMARY_COLS = [
    "week", "year", "plate_id", "plate_type", "side",
    "x_left_boundary", "x_right_boundary", "n_profiles_total",
    "area_z_min", "area_z_max", "mean_area", "std_area", "volume_total",
    "notes",
]


def _build_summary_row(week: int, year: int, plate_id: str, info: dict) -> dict:
    ds = info["ds"]
    plate_type = info["plate_type"]
    side = info["side"]

    if getattr(ds, "missing", False):
        return {
            "week":              week,
            "year":              year,
            "plate_id":          plate_id,
            "plate_type":        plate_type,
            "side":              side,
            "x_left_boundary":   None,
            "x_right_boundary":  None,
            "n_profiles_total":  None,
            "area_z_min":        None,
            "area_z_max":        None,
            "mean_area":         None,
            "std_area":          None,
            "volume_total":      None,
            "notes":             "FILE_NOT_FOUND",
        }

    params = ds.area_calculation_params or {}
    left_range = params.get("left_range")
    right_range = params.get("right_range")
    x_left = (left_range[0] + left_range[1]) / 2 if left_range else None
    x_right = (right_range[0] + right_range[1]) / 2 if right_range else None
    n_total = len(ds.area_results_df) if ds.area_results_df is not None else None

    row: dict = {
        "week":              week,
        "year":              year,
        "plate_id":          plate_id,
        "plate_type":        plate_type,
        "side":              side,
        "x_left_boundary":   x_left,
        "x_right_boundary":  x_right,
        "n_profiles_total":  n_total,
        "volume_total":      None,
    }

    if plate_type == "resulting":
        kpi = ds.area_kpi or {}
        z_range = kpi.get("z_range", (None, None))
        row.update({
            "area_z_min": z_range[0],
            "area_z_max": z_range[1],
            "mean_area":  kpi.get("mean"),
            "std_area":   kpi.get("std"),
        })
    else:  # wear
        df = ds.area_results_df
        vz = getattr(ds, "volume_z_range", None)
        if vz is not None:
            z_min_val, z_max_val = float(vz[0]), float(vz[1])
        elif df is not None and not df.empty:
            z_min_val, z_max_val = float(df["Z"].min()), float(df["Z"].max())
        else:
            z_min_val, z_max_val = None, None
        row.update({
            "area_z_min":   z_min_val,
            "area_z_max":   z_max_val,
            "mean_area":    float(df["Area below line"].mean()) if df is not None and not df.empty else None,
            "std_area":     float(df["Area below line"].std())  if df is not None and not df.empty else None,
            "volume_total": ds.volume,
        })

    row["notes"] = None
    return row


# ── Z-profile sheet ────────────────────────────────────────────────────────────

def _build_z_profile_row(week: int, year: int, plate_id: str, info: dict) -> dict | None:
    """Return a wide-format row {week, year, plate_id, Z_<n>: area, ...} or None."""
    ds = info["ds"]
    if info["plate_type"] != "wear":
        return None
    df = ds.area_results_df
    if df is None or df.empty:
        return None

    row: dict = {"week": week, "year": year, "plate_id": plate_id}
    for _, r in df.iterrows():
        z_int = int(round(r["Z"]))
        row[f"Z_{z_int}"] = round(r["Area below line"], 4)
    return row


def _merge_z_profiles(existing: pd.DataFrame, new_rows: list[dict]) -> pd.DataFrame:
    """Merge new Z-profile rows into the existing wide-format DataFrame."""
    df_new = pd.DataFrame(new_rows)
    if existing.empty:
        return df_new.sort_values(["year", "week", "plate_id"]).reset_index(drop=True)

    # Remove stale rows for the same week/year/plate
    key_cols = ["week", "year", "plate_id"]
    keep = ~(
        (existing["week"].isin(df_new["week"])) &
        (existing["year"].isin(df_new["year"])) &
        (existing["plate_id"].isin(df_new["plate_id"]))
    )
    combined = pd.concat([existing[keep], df_new], ignore_index=True, join="outer")
    # Sort columns: metadata first, then Z columns in numeric order
    z_cols = sorted(
        [c for c in combined.columns if c.startswith("Z_")],
        key=lambda s: int(s[2:])
    )
    combined = combined[key_cols + z_cols]
    return combined.sort_values(["year", "week", "plate_id"]).reset_index(drop=True)


# ── Public export function ─────────────────────────────────────────────────────

def export_week_to_db(week: int, year: int, plates: dict, db_path: str) -> pd.DataFrame:
    """Append (or overwrite) weekly plate results into the master Excel database.

    Creates two sheets:
    - **summary** : one row per plate with KPI stats / volume.
    - **z_profiles** : one row per *wear* plate with area values at each Z coordinate.

    Re-running is safe — rows for the same week/year/plate_id are replaced.

    Parameters
    ----------
    week : int
        ISO week number (e.g. 51).
    year : int
        Year (e.g. 2025).
    plates : dict
        ``{plate_id: {"ds": DataSetXYZ, "plate_type": str, "side": str}}``
        ``plate_type`` must be ``"resulting"`` or ``"wear"``.
    db_path : str
        Path to the Excel file. Created from scratch if it does not exist.

    Returns
    -------
    pd.DataFrame
        The full summary sheet after the update.
    """
    # ── Build new rows ─────────────────────────────────────────────────────────
    summary_rows = [_build_summary_row(week, year, pid, info) for pid, info in plates.items()]
    df_new_summary = pd.DataFrame(summary_rows, columns=_SUMMARY_COLS)

    z_profile_rows = [
        row for pid, info in plates.items()
        if (row := _build_z_profile_row(week, year, pid, info)) is not None
    ]

    # ── Load existing data ─────────────────────────────────────────────────────
    if os.path.exists(db_path):
        df_existing_summary = pd.read_excel(db_path, sheet_name="summary")
        try:
            df_existing_z = pd.read_excel(db_path, sheet_name="z_profiles")
        except Exception:
            df_existing_z = pd.DataFrame()
    else:
        df_existing_summary = pd.DataFrame(columns=_SUMMARY_COLS)
        df_existing_z = pd.DataFrame()

    # ── Merge summary ──────────────────────────────────────────────────────────
    keep = ~(
        (df_existing_summary.get("week", pd.Series(dtype=int)) == week) &
        (df_existing_summary.get("year", pd.Series(dtype=int)) == year) &
        (df_existing_summary.get("plate_id", pd.Series(dtype=str)).isin(df_new_summary["plate_id"]))
    )
    df_combined_summary = pd.concat(
        [df_existing_summary[keep], df_new_summary], ignore_index=True
    ).sort_values(["year", "week", "plate_id"]).reset_index(drop=True)

    # ── Merge Z profiles ───────────────────────────────────────────────────────
    df_combined_z = _merge_z_profiles(df_existing_z, z_profile_rows) if z_profile_rows else df_existing_z

    # ── Write to Excel ─────────────────────────────────────────────────────────
    with pd.ExcelWriter(db_path, engine="openpyxl") as writer:
        df_combined_summary.to_excel(writer, sheet_name="summary", index=False)
        if not df_combined_z.empty:
            df_combined_z.to_excel(writer, sheet_name="z_profiles", index=False)

    print(f"Exported week {week}/{year} → {db_path}  ({len(df_new_summary)} plates)")
    return df_combined_summary


# ── Profile archive (JSON) for cross-week / cross-project comparisons ──────────

def export_area_profiles(datasets: list, filename: str, path: str = None) -> None:
    """Save area profiles from a list of datasets to a JSON file.

    Generic — not tied to any specific workflow. Each dataset is identified by its
    ``name`` attribute. The resulting file can be loaded with :func:`load_area_profiles`
    and items passed directly to ``plot_areas_comparison``.

    Parameters
    ----------
    datasets : list of DataSetXYZ
        Datasets whose ``area_results_df`` should be saved.
        Datasets with no area calculated yet are silently skipped.
    filename : str
        Name for the JSON file, without extension (e.g. ``"week51_resulting"``).
    path : str, optional
        Directory where the file is written. Defaults to the current working directory.

    Examples
    --------
    ::

        export_area_profiles([dsRP_L, dsRP_R], "week51_resulting")
        export_area_profiles([dsWP_LB, dsWP_LO], "week51_wear_left", path="data/profiles")

        # Later, in any notebook:
        profiles = load_area_profiles("week51_resulting.json")
        plot_areas_comparison(dsRP_L, profiles["51 L A12"], title="Cross-week")
    """
    out_dir = path or os.getcwd()
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, filename if filename.endswith(".json") else filename + ".json")

    if os.path.exists(out_path):
        raise FileExistsError(f"File already exists: {out_path}. Rename or delete it first.")

    archive: dict = {}
    for ds in datasets:
        if getattr(ds, "missing", False):
            archive[ds.name] = {"missing": True}
            continue
        df = ds.area_results_df
        if df is None or df.empty:
            continue
        archive[ds.name] = {
            "Z":    df["Z"].tolist(),
            "area": df["Area below line"].tolist(),
        }

    with open(out_path, "w") as f:
        json.dump(archive, f, indent=2)
    print(f"Area profiles saved → {out_path}  ({len(archive)} datasets)")


def load_area_profiles(path: str) -> dict:
    """Load archived area profiles from a JSON file.

    Returns ``{name: (name, area_df)}`` tuples that can be passed directly
    to ``plot_areas_comparison``.

    Parameters
    ----------
    path : str
        Path to a JSON file created by :func:`export_area_profiles`.

    Examples
    --------
    ::

        profiles = load_area_profiles("week50_resulting.json")
        plot_areas_comparison(dsRP_L, profiles["50 L A12"], title="RP_L: week 51 vs 50")

        # Or unpack all profiles at once:
        plot_areas_comparison(*profiles.values(), title="All week 50 resulting plates")
    """
    with open(path) as f:
        archive = json.load(f)

    result = {}
    for name, data in archive.items():
        if data.get("missing"):
            print(f"WARNING: '{name}' — recorded as FILE_NOT_FOUND, skipping.")
            continue
        result[name] = (name, pd.DataFrame({"Z": data["Z"], "Area below line": data["area"]}))
    return result
