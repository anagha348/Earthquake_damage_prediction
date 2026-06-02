import pandas as pd
import numpy as np
from sklearn.preprocessing import OrdinalEncoder

CATEGORICAL_COLS = [
    "land_surface_condition",
    "foundation_type",
    "roof_type",
    "ground_floor_type",
    "other_floor_type",
    "position",
    "plan_configuration",
    "legal_ownership_status",
]

NUMERIC_COLS = [
    "count_floors_pre_eq",
    "age",
    "area_percentage",
    "height_percentage",
    "count_families",
]


def deal_with_missing_values(
    df: pd.DataFrame,
    numeric_fill: dict | None = None,
    categorical_fill: dict | None = None,
) -> tuple[pd.DataFrame, dict, dict]:
    """Fill missing values; returns filled df and fill-value dicts for reuse on test data."""
    df = df.copy()

    if numeric_fill is None:
        numeric_fill = {col: df[col].median() for col in NUMERIC_COLS if col in df.columns}
    if categorical_fill is None:
        categorical_fill = {col: df[col].mode()[0] for col in CATEGORICAL_COLS if col in df.columns}

    for col, val in numeric_fill.items():
        df[col] = df[col].fillna(val)
    for col, val in categorical_fill.items():
        df[col] = df[col].fillna(val)

    return df, numeric_fill, categorical_fill


def categorical_encoding(
    df: pd.DataFrame,
    encoder: OrdinalEncoder | None = None,
) -> tuple[pd.DataFrame, OrdinalEncoder]:
    """Ordinal-encode categorical columns; fit encoder if not provided."""
    df = df.copy()
    cols = [c for c in CATEGORICAL_COLS if c in df.columns]

    if encoder is None:
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        df[cols] = encoder.fit_transform(df[cols])
    else:
        df[cols] = encoder.transform(df[cols])

    return df, encoder
