import pandas as pd

SUPERSTRUCTURE_COLS = [
    "has_superstructure_adobe_mud",
    "has_superstructure_mud_mortar_stone",
    "has_superstructure_stone_flag",
    "has_superstructure_cement_mortar_stone",
    "has_superstructure_mud_mortar_brick",
    "has_superstructure_cement_mortar_brick",
    "has_superstructure_timber",
    "has_superstructure_bamboo",
    "has_superstructure_rc_non_engineered",
    "has_superstructure_rc_engineered",
    "has_superstructure_other",
]

SECONDARY_USE_COLS = [
    "has_secondary_use_agriculture",
    "has_secondary_use_hotel",
    "has_secondary_use_rental",
    "has_secondary_use_institution",
    "has_secondary_use_school",
    "has_secondary_use_industry",
    "has_secondary_use_health_post",
    "has_secondary_use_gov_office",
    "has_secondary_use_use_police",
    "has_secondary_use_other",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # count of construction materials used — mixed materials may indicate weaker structure
    df["superstructure_count"] = df[SUPERSTRUCTURE_COLS].sum(axis=1)

    # count of secondary uses — multi-use buildings may be structurally compromised
    df["secondary_use_count"] = df[SECONDARY_USE_COLS].sum(axis=1)

    # floor footprint — smaller area per floor means taller/narrower, more vulnerable
    df["area_per_floor"] = df["area_percentage"] / df["count_floors_pre_eq"].replace(0, 1)

    # average story height — taller stories amplify seismic sway
    df["height_per_floor"] = df["height_percentage"] / df["count_floors_pre_eq"].replace(0, 1)

    # old tall buildings carry compounded risk
    df["age_x_floors"] = df["age"] * df["count_floors_pre_eq"]

    # combined sub-region identifier — captures more granular geographic damage patterns
    df["geo_level_1_2"] = df["geo_level_1_id"].astype(str) + "_" + df["geo_level_2_id"].astype(str)
    df["geo_level_1_2"] = df["geo_level_1_2"].astype("category").cat.codes

    return df
