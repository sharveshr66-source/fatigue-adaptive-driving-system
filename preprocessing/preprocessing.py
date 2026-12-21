
import pandas as pd
from pathlib import Path

# Dataset location
DATA_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "movement_data_with_features.xlsx"
)

# Expected dataset columns
EXPECTED_COLUMNS = [
    "Participant_ID",
    "Session_ID",
    "Timestamp",
    "Velocity",
    "Acceleration",
    "Movement_Intensity",
    "Movement_Duration",
    "Micro_Rest_Time",
    "Gesture_Frequency",
    "Car_Speed",
    "Steering_Intensity",
    "Movement_Smoothness",
    "Fatigue_Energy",
    "Ground_Truth_Label",
    "Ground_Truth_Reason",
    "Feedback_Event",
    "Feedback_ID",
    "Participant_Response",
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


def load_dataset():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_excel(DATA_PATH)

    missing = set(EXPECTED_COLUMNS) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    print("\nDATASET LOADED SUCCESSFULLY")
    print("-" * 40)

    print("Total records:", len(df))
    print("Total columns:", len(df.columns))

    print(
        "Participants:",
        df["Participant_ID"].nunique()
    )

    print(
        "Sessions:",
        df["Session_ID"].nunique()
    )

    print(
        "Feedback events:",
        int(df["Feedback_Event"].sum())
    )

    print("\nFATIGUE CLASS DISTRIBUTION")

    print(
        df["Ground_Truth_Label"]
        .value_counts()
        .sort_index()
    )

    print("\nMISSING VALUES")

    print(df.isnull().sum())

    return df


if __name__ == "__main__":
    dataset = load_dataset()
