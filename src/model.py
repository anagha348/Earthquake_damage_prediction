import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split


def train_model(X: pd.DataFrame, y: pd.Series) -> RandomForestClassifier:
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X, y)
    return model


def evaluate_model(X: pd.DataFrame, y: pd.Series) -> tuple[RandomForestClassifier, float]:
    """Train on 80% split, evaluate micro F1 on held-out 20%."""
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = train_model(X_tr, y_tr)
    preds = model.predict(X_val)
    score = f1_score(y_val, preds, average="micro")
    print(f"Validation F1 (micro): {score:.4f}")
    return model, score
