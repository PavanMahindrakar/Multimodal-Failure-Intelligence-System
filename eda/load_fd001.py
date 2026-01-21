"""
Load NASA C-MAPSS FD001 splits and run basic integrity checks.

Outputs:
- shapes of train/test/RUL
- unique engines per split
- min/max cycle per engine (sampled head for brevity)
- missing-value counts
- constant sensors (no variation)
"""

from pathlib import Path
import pandas as pd


# Folder containing train_FD001.txt, test_FD001.txt, RUL_FD001.txt
# BASE_PATH = Path("data/raw")
BASE_PATH = Path(__file__).resolve().parents[1] / "data" / "raw"


# Column schema per NASA C-MAPSS docs
COLUMNS = (
    ["engine_id", "cycle", "operational_setting_1", "operational_setting_2", "operational_setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)


def load_fd001(base_path: Path = BASE_PATH):
    """Load FD001 train/test/RUL splits with correct column names."""
    train_path = base_path / "train_FD001.txt"
    test_path = base_path / "test_FD001.txt"
    rul_path = base_path / "RUL_FD001.txt"

    train_df = pd.read_csv(train_path, sep=r"\s+", header=None, names=COLUMNS)
    test_df = pd.read_csv(test_path, sep=r"\s+", header=None, names=COLUMNS)
    rul_df = pd.read_csv(rul_path, sep=r"\s+", header=None, names=["RUL"])  # Remaining Useful Life targets for test engines
    return train_df, test_df, rul_df


def describe_fd001(train_df: pd.DataFrame, test_df: pd.DataFrame, rul_df: pd.DataFrame) -> None:
    """Print requested diagnostics and basic integrity checks."""
    # Each row should represent one engine at one cycle
    train_dupes = train_df.duplicated(subset=["engine_id", "cycle"]).sum()
    test_dupes = test_df.duplicated(subset=["engine_id", "cycle"]).sum()
    assert train_dupes == 0, f"Train has {train_dupes} duplicate engine-cycle rows"
    assert test_dupes == 0, f"Test has {test_dupes} duplicate engine-cycle rows"

    print("Shapes -> train, test, RUL:", train_df.shape, test_df.shape, rul_df.shape)

    print("Unique engines -> train:", train_df["engine_id"].nunique(), "test:", test_df["engine_id"].nunique())

    train_cycle_stats = train_df.groupby("engine_id")["cycle"].agg(["min", "max"])
    test_cycle_stats = test_df.groupby("engine_id")["cycle"].agg(["min", "max"])
    print("\nTrain cycle ranges (per engine):")
    print(train_cycle_stats.head())  # sample
    print("...")
    print("\nTest cycle ranges (per engine):")
    print(test_cycle_stats.head())  # sample
    print("...")

    print("\nMissing values per column (train):")
    print(train_df.isna().sum())

    print("\nMissing values per column (test):")
    print(test_df.isna().sum())

    sensor_cols = [c for c in train_df.columns if c.startswith("sensor_")]
    const_train = [c for c in sensor_cols if train_df[c].nunique(dropna=False) <= 1]
    const_test = [c for c in sensor_cols if test_df[c].nunique(dropna=False) <= 1]
    print("\nConstant sensors in train:", const_train)
    print("Constant sensors in test:", const_test)


def main():
    train_df, test_df, rul_df = load_fd001(BASE_PATH)
    describe_fd001(train_df, test_df, rul_df)


if __name__ == "__main__":
    # Column group meanings:
    # engine_id: unique engine identifier
    # cycle: time index (flight/operational cycle count per engine)
    # operational_setting_1..3: control/operational conditions recorded each cycle
    # sensor_1..sensor_21: condition-monitoring sensor readings captured each cycle
    main()
