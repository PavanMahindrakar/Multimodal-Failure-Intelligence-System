"""
Process NASA C-MAPSS FD001 dataset and persist cleaned splits.

Steps:
1. Load raw FD001 train, test, and RUL data from data/raw.
2. Drop constant sensors: sensor_1, sensor_5, sensor_10, sensor_16, sensor_18, sensor_19.
3. Compute RUL for train and test splits.
4. Create binary label using threshold = 30 cycles.
5. Save processed datasets to:
   - data/processed/train_fd001_processed.csv
   - data/processed/test_fd001_processed.csv
6. Print final dataset shapes and label distribution.
"""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_PATH = PROJECT_ROOT / "data" / "raw"
OUT_PATH = PROJECT_ROOT / "data" / "processed"

TRAIN_FILE = BASE_PATH / "train_FD001.txt"
TEST_FILE = BASE_PATH / "test_FD001.txt"
RUL_FILE = BASE_PATH / "RUL_FD001.txt"

RUL_THRESHOLD = 30

COLUMNS = (
    ["engine_id", "cycle", "operational_setting_1", "operational_setting_2", "operational_setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)

CONSTANT_SENSORS = ["sensor_1", "sensor_5", "sensor_10", "sensor_16", "sensor_18", "sensor_19"]


def load_fd001():
    """Load raw FD001 train, test, and RUL splits with correct columns."""
    train_df = pd.read_csv(TRAIN_FILE, sep=r"\s+", header=None, names=COLUMNS)
    test_df = pd.read_csv(TEST_FILE, sep=r"\s+", header=None, names=COLUMNS)
    rul_df = pd.read_csv(RUL_FILE, sep=r"\s+", header=None, names=["RUL"])
    return train_df, test_df, rul_df


def drop_constant_sensors(df: pd.DataFrame) -> pd.DataFrame:
    """Drop constant sensors from dataframe."""
    cols_to_drop = [c for c in CONSTANT_SENSORS if c in df.columns]
    return df.drop(columns=cols_to_drop)


def add_train_rul(train_df: pd.DataFrame) -> pd.DataFrame:
    """Compute RUL for train: max_cycle(engine) - cycle."""
    df = train_df.copy()
    max_cycle = df.groupby("engine_id")["cycle"].transform("max")
    df["RUL"] = max_cycle - df["cycle"]
    return df


def add_test_rul(test_df: pd.DataFrame, rul_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute RUL for test using RUL_FD001.txt.

    RUL_FD001.txt gives RUL at the final observed cycle for each engine.
    For earlier cycles:
      RUL(cycle) = RUL_at_last + (max_cycle(engine) - cycle)
    """
    df = test_df.copy()

    engine_ids = pd.Index(sorted(df["engine_id"].unique()))
    provided_rul = pd.Series(rul_df["RUL"].to_numpy(), index=engine_ids, name="RUL_at_last")

    max_cycle = df.groupby("engine_id")["cycle"].transform("max")
    df["RUL"] = df["engine_id"].map(provided_rul).astype(float) + (max_cycle - df["cycle"])
    return df


def add_binary_label(df: pd.DataFrame, threshold: int = RUL_THRESHOLD) -> pd.DataFrame:
    """Add binary label column: 1 if RUL <= threshold, else 0."""
    out = df.copy()
    out["label"] = (out["RUL"] <= threshold).astype(int)
    return out


def print_summary(name: str, df: pd.DataFrame) -> None:
    """Print shape and label distribution."""
    print(f"\n{name} shape: {df.shape}")
    if "label" in df.columns:
        print(f"{name} label distribution:")
        print(df["label"].value_counts(normalize=False).sort_index())
        print("Label proportions:")
        print(df["label"].value_counts(normalize=True).sort_index().round(4))


def main() -> None:
    OUT_PATH.mkdir(parents=True, exist_ok=True)

    train_df, test_df, rul_df = load_fd001()

    # Drop constant sensors
    train_df = drop_constant_sensors(train_df)
    test_df = drop_constant_sensors(test_df)

    # Compute RUL
    train_df = add_train_rul(train_df)
    test_df = add_test_rul(test_df, rul_df)

    # Add binary label
    train_df = add_binary_label(train_df, RUL_THRESHOLD)
    test_df = add_binary_label(test_df, RUL_THRESHOLD)

    # Save processed datasets
    train_out = OUT_PATH / "train_fd001_processed.csv"
    test_out = OUT_PATH / "test_fd001_processed.csv"
    train_df.to_csv(train_out, index=False)
    test_df.to_csv(test_out, index=False)

    # Print summary
    print_summary("Train FD001 processed", train_df)
    print_summary("Test FD001 processed", test_df)
    print("\nSaved processed datasets to:")
    print(f"- {train_out.as_posix()}")
    print(f"- {test_out.as_posix()}")


if __name__ == "__main__":
    main()

