import logging
import pandas as pd
from pathlib import Path

from src.data_loader import load_data
from src.preprocessing import deal_with_missing_values, categorical_encoding
from src.feature_engineering import add_features
from src.model import train_model, evaluate_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(message)s")
log = logging.getLogger(__name__)

SUBMISSION_PATH = Path("data/submission.csv")


def main():
    log.info("Loading data...")
    X_train, y_train, X_test = load_data()

    log.info("Adding engineered features...")
    X_train = add_features(X_train)
    X_test = add_features(X_test)

    log.info("Handling missing values...")
    X_train, numeric_fill, categorical_fill = deal_with_missing_values(X_train)
    X_test, _, _ = deal_with_missing_values(X_test, numeric_fill, categorical_fill)

    log.info("Encoding categorical features...")
    X_train, encoder = categorical_encoding(X_train)
    X_test, _ = categorical_encoding(X_test, encoder)

    log.info("Training and evaluating baseline model...")
    model, score = evaluate_model(X_train, y_train)
    log.info(f"Validation F1 (micro): {score:.4f}")

    log.info("Retraining on full training data...")
    model = train_model(X_train, y_train)

    log.info("Generating submission...")
    preds = model.predict(X_test)
    submission = pd.DataFrame({"building_id": X_test.index, "damage_grade": preds})
    submission.to_csv(SUBMISSION_PATH, index=False)
    log.info(f"Submission saved to {SUBMISSION_PATH}")


if __name__ == "__main__":
    main()
