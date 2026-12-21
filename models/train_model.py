
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "movement_data_with_features.xlsx"
OUTPUT_DIR = ROOT / "models" / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Ground_Truth_Label"
GROUP = "Participant_ID"

FEATURES = [
    "Velocity",
    "Acceleration",
    "Movement_Intensity",
    "Movement_Duration",
    "Micro_Rest_Time",
    "Gesture_Frequency",
    "Car_Speed",
    "Steering_Intensity",
    "Movement_Smoothness",
    "Velocity_Mean",
    "Velocity_SD",
    "Acceleration_Mean",
    "Acceleration_SD",
    "Movement_Intensity_Mean",
    "Movement_Intensity_SD",
    "Movement_Duration_Mean",
    "Movement_Duration_SD",
    "Micro_Rest_Time_Mean",
    "Micro_Rest_Time_SD",
    "Gesture_Frequency_Mean",
    "Gesture_Frequency_SD"
]


def main():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_excel(DATA_PATH)

    required = FEATURES + [TARGET, GROUP]
    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df.dropna(subset=required).copy()

    X = df[FEATURES].replace(
        [np.inf, -np.inf], np.nan
    )

    valid = X.notna().all(axis=1)

    X = X.loc[valid]
    y = df.loc[valid, TARGET].astype(int)
    groups = df.loc[valid, GROUP]

    # Participant-independent 70:30 split
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.30,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups)
    )

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Training participants:", groups.iloc[train_idx].nunique())
    print("Testing participants:", groups.iloc[test_idx].nunique())

    models = {
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(
                kernel="rbf",
                class_weight="balanced"
            ))
        ]),

        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    }

    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(
            y_test, predictions
        )

        print(f"{name} Accuracy: {accuracy:.4f}")

        print("\nClassification Report:")
        print(classification_report(
            y_test,
            predictions,
            labels=[0, 1, 2],
            target_names=[
                "Safe",
                "Moderate",
                "Critical"
            ],
            zero_division=0
        ))

        print("Confusion Matrix:")
        print(confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1, 2]
        ))

        joblib.dump(
            model,
            OUTPUT_DIR / f"{name.lower()}_model.joblib"
        )

    print("\nTraining and evaluation completed.")


if __name__ == "__main__":
    main()
