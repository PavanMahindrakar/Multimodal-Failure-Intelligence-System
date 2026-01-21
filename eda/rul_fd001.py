"""
Create Remaining Useful Life (RUL) targets for FD001 and visualize distributions.

Notes:
- Train RUL: max_cycle_per_engine - cycle.
- Test RUL: use provided RUL_FD001.txt (RUL at last observed cycle per engine),
  then add back elapsed cycles to get RUL for every earlier cycle.
- RUL prediction is framed as regression because the target is a continuous
  time-to-failure value (not a discrete class).
"""

from pathlib import Path
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from eda.load_fd001 import load_fd001

sns.set_theme(style="whitegrid")

BASE_PATH = Path("data/raw")


def add_train_rul(train_df: pd.DataFrame) -> pd.DataFrame:
    """Compute RUL for each training row: max_cycle - current_cycle."""
    df = train_df.copy()
    max_cycle = df.groupby("engine_id")["cycle"].transform("max")
    df["RUL"] = max_cycle - df["cycle"]
    return df


def add_test_rul(test_df: pd.DataFrame, rul_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute RUL for each test row using provided end-of-life RULs.
    Assumes rul_df rows align to engine_id 1..N in order.
    """
    df = test_df.copy()
    # Map engine_id -> provided RUL at last observed cycle
    engine_ids = sorted(df["engine_id"].unique())
    provided_rul = rul_df.iloc[:, 0].values
    id_to_rul = {eng_id: provided_rul[i] for i, eng_id in enumerate(engine_ids)}

    # For any earlier cycle: RUL = provided_rul_at_last_cycle + (max_cycle - cycle)
    max_cycle = df.groupby("engine_id")["cycle"].transform("max")
    df["RUL"] = df.apply(lambda row: id_to_rul[row["engine_id"]] + (max_cycle.loc[row.name] - row["cycle"]), axis=1)
    return df


def plot_rul_distribution(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """Plot RUL distributions for train and test splits."""
    plt.figure(figsize=(10, 4))
    sns.kdeplot(train_df["RUL"], label="Train RUL", fill=True)
    sns.kdeplot(test_df["RUL"], label="Test RUL", fill=True)
    plt.title("RUL Distribution (FD001)")
    plt.xlabel("RUL (cycles)")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.show()


def main():
    train_df, test_df, rul_df = load_fd001(BASE_PATH)

    train_with_rul = add_train_rul(train_df)
    test_with_rul = add_test_rul(test_df, rul_df)

    print("Train with RUL:", train_with_rul[["engine_id", "cycle", "RUL"]].head())
    print("Test with RUL:", test_with_rul[["engine_id", "cycle", "RUL"]].head())

    plot_rul_distribution(train_with_rul, test_with_rul)

    # Why regression? RUL is a continuous target (time-to-failure in cycles),
    # so models predict a real-valued output rather than a discrete class.


if __name__ == "__main__":
    main()
