import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_data() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    train = pd.read_csv(DATA_DIR / "train_values.csv", index_col="building_id")
    labels = pd.read_csv(DATA_DIR / "train_labels.csv", index_col="building_id").squeeze()
    test = pd.read_csv(DATA_DIR / "test_values.csv", index_col="building_id")
    return train, labels, test
