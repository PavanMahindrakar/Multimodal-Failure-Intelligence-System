"""
Binary label from Remaining Useful Life (RUL) for FD001.

Definition:
- label = 1 if RUL <= 30 cycles (failure soon)
- label = 0 otherwise

Notes on imbalance:
- Typically, only a small fraction of rows are within the final 30 cycles,
  so label=1 can be the minority class.
- Implications: accuracy can be misleading; consider PR-AUC/F1, class weights,
  resampling, or threshold tuning for deployment.
"""

from pathlib import Path
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from eda.load_fd001 import load_fd001

sns.set_theme(style="whitegrid")

BASE_PATH = Path(__file__).resolve().parents[1] / "data" / "raw"
THRESHOLD = 30


def add_train_rul(train_df: pd.DataFrame) -> pd.DataFrame:
    """Train RUL per row: max_cycle(engine) - cycle."""
    df = train_df.copy()
    max_cycle = df.groupby("engine_id")["cycle"].transform("max")
    df["RUL"] = max_cycle - df["cycle"]
    return df


def add_test_rul(test_df: pd.DataFrame, rul_df: pd.DataFrame) -> pd.DataFrame:
    """
    Test RUL per row using provided RUL at the last observed cycle per engine.

    RUL_FD001.txt provides (for each test engine) the RUL at the engine's
    final observed cycle in the test split.
    For earlier cycles:
      RUL(cycle) = RUL_at_last_observed + (max_cycle(engine) - cycle)
    """
    df = test_df.copy()

    engine_ids = pd.Index(sorted(df["engine_id"].unique()))
    provided = pd.Series(rul_df["RUL"].to_numpy(), index=engine_ids, name="RUL_at_last")

    max_cycle = df.groupby("engine_id")["cycle"].transform("max")
    df["RUL"] = df["engine_id"].map(provided).astype(float) + (max_cycle - df["cycle"])
    return df


def add_binary_label(df: pd.DataFrame, threshold: int = THRESHOLD) -> pd.DataFrame:
    """Create label column from RUL threshold."""
    out = df.copy()
    out["label"] = (out["RUL"] <= threshold).astype(int)
    return out


def plot_class_distribution(df: pd.DataFrame, title: str):
    """Plot label distribution."""
    counts = df["label"].value_counts().sort_index()

    plt.figure(figsize=(6, 4))
    ax = sns.barplot(x=counts.index.astype(str), y=counts.values)
    ax.set_title(title)
    ax.set_xlabel("label (1 = failure soon, 0 = otherwise)")
    ax.set_ylabel("Row count")

    # annotate counts
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom")

    plt.tight_layout()
    plt.show()

    # Quick imbalance readout
    pos_rate = counts.get(1, 0) / counts.sum()
    print(f"{title}: positive rate = {pos_rate:.3%} (threshold={THRESHOLD})")


def main():
    train_df, test_df, rul_df = load_fd001(BASE_PATH)

    train_df = add_binary_label(add_train_rul(train_df), THRESHOLD)
    test_df = add_binary_label(add_test_rul(test_df, rul_df), THRESHOLD)

    plot_class_distribution(train_df, "Train label distribution (FD001)")
    plot_class_distribution(test_df, "Test label distribution (FD001)")


if __name__ == "__main__":
    main()

