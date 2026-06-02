# Earthquake Damage Prediction

DrivenData competition — [Richter's Predictor: Modeling Earthquake Damage](https://www.drivendata.org/competitions/57/nepal-earthquake/)

## Goal

Predict the level of damage (`damage_grade`) sustained by buildings during the 2015 Gorkha earthquake in Nepal. This is a multi-class classification problem with three ordinal classes:

- `1` — Low damage
- `2` — Medium damage
- `3` — Almost complete destruction

The competition metric is **micro-averaged F1 score**.

---

## Data

The dataset contains **260,601 training buildings** and **86,868 test buildings**, each described by 38 features across four categories:

| Category | Features |
|---|---|
| Geographic | `geo_level_1_id`, `geo_level_2_id`, `geo_level_3_id` (hierarchical location IDs) |
| Structural | `count_floors_pre_eq`, `age`, `area_percentage`, `height_percentage`, `count_families` |
| Categorical | `land_surface_condition`, `foundation_type`, `roof_type`, `ground_floor_type`, `other_floor_type`, `position`, `plan_configuration`, `legal_ownership_status` |
| Binary flags | 11 superstructure material indicators + 11 secondary use indicators |

Categorical columns are encoded with obfuscated lowercase ASCII characters. The dataset has **no missing values**.

---

## Project Structure

```
├── main.py                  # Entry point — runs the full pipeline
├── data/
│   ├── train_values.csv
│   ├── train_labels.csv
│   ├── test_values.csv
│   └── submission_format.csv
└── src/
    ├── data_loader.py       # Loads train, labels, and test data
    ├── preprocessing.py     # Missing value imputation and categorical encoding
    └── model.py             # Model training and evaluation
```

---

## First Approach — Baseline

1. **Missing value handling** — median imputation for numeric columns, mode imputation for categorical columns (fit on train, applied to test to avoid leakage).
2. **Categorical encoding** — ordinal encoding of the 8 categorical columns using `sklearn`'s `OrdinalEncoder`, fitted on train and reused on test.
3. **Model** — `RandomForestClassifier` (100 trees, `max_depth=15`) as a quick, interpretable baseline.
4. **Evaluation** — 80/20 stratified train/validation split, scored with micro-averaged F1 to match the competition metric. Final model is retrained on the full training set before generating the submission.

## Second Approach — Feature Engineering

Built on top of the baseline by adding 6 new features before training:

| Feature | Reasoning |
|---|---|
| `superstructure_count` | Sum of all material flags — mixed construction may indicate weaker structure |
| `secondary_use_count` | Sum of secondary use flags — multi-use buildings are often structurally compromised |
| `area_per_floor` | `area_percentage / floors` — narrow footprint is more vulnerable to lateral forces |
| `height_per_floor` | `height_percentage / floors` — taller stories amplify seismic sway |
| `age_x_floors` | `age * floors` — old and tall is a compounded risk signal |
| `geo_level_1_2` | Combined level 1 + 2 ID — captures sub-region damage patterns |

---

## Results

| Experiment | Val F1 (micro) | Test F1 (micro) | Notes |
|---|---|---|---|
| Baseline | 0.6876 | 0.6847 | RandomForest, ordinal encoding, no feature engineering |
| + Feature engineering | 0.7065 | 0.6839 | Val improved but test dropped — features overfit |

---

## How to Run

```bash
python3 main.py
```

Output: `data/submission.csv` ready for upload to DrivenData.
