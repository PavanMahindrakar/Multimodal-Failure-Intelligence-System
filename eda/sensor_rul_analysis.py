"""
Analyze sensor–RUL relationships using processed FD001 training data.

Steps:
1. Load data/processed/train_fd001_processed.csv.
2. Compute Pearson & Spearman correlations between each sensor and RUL.
3. Plot correlation bar charts.
4. Plot sensor trajectories vs RUL for top correlated sensors.
5. Identify sensors with strong monotonic degradation behavior.
6. Save plots to the eda/ directory.
"""

from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "train_fd001_processed.csv"
EDA_DIR = PROJECT_ROOT / "eda"


def load_processed_train() -> pd.DataFrame:
    """Load processed FD001 training data."""
    df = pd.read_csv(DATA_PATH)
    required = {"engine_id", "cycle", "RUL"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in processed train: {missing}")
    return df


def get_sensor_columns(df: pd.DataFrame) -> List[str]:
    """Return list of sensor columns (sensor_*)."""
    return [c for c in df.columns if c.startswith("sensor_")]


def compute_correlations(df: pd.DataFrame, sensors: List[str]) -> pd.DataFrame:
    """Compute Pearson and Spearman correlations between sensors and RUL."""
    corr_rows = []
    for s in sensors:
        pearson = df[[s, "RUL"]].corr(method="pearson").iloc[0, 1]
        # Spearman via scipy to avoid ties issues
        sp, _ = spearmanr(df[s], df["RUL"])
        corr_rows.append({"sensor": s, "pearson": pearson, "spearman": sp})
    corr_df = pd.DataFrame(corr_rows).set_index("sensor").sort_values("pearson")
    return corr_df


def plot_correlation_bars(corr_df: pd.DataFrame, out_path: Path) -> None:
    """Plot Pearson and Spearman correlation bar charts and save."""
    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    corr_df["pearson"].plot(kind="bar", ax=axes[0], color="tab:blue")
    axes[0].set_title("Pearson correlation (sensor vs RUL)")
    axes[0].set_ylabel("Pearson r")

    corr_df["spearman"].plot(kind="bar", ax=axes[1], color="tab:orange")
    axes[1].set_title("Spearman correlation (sensor vs RUL)")
    axes[1].set_ylabel("Spearman ρ")
    axes[1].set_xlabel("Sensor")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def pick_top_sensors(corr_df: pd.DataFrame, k: int = 5) -> List[str]:
    """Select sensors with strongest (absolute) Spearman correlation."""
    return corr_df["spearman"].abs().sort_values(ascending=False).head(k).index.tolist()


def plot_sensor_vs_rul(df: pd.DataFrame, sensors: List[str], out_path: Path) -> None:
    """
    Plot sensor trajectories vs RUL.

    For readability, sample a subset of engines.
    """
    sns.set_theme(style="whitegrid")

    # Sample a few engines with full trajectories
    engines = sorted(df["engine_id"].unique())[:6]
    subset = df[df["engine_id"].isin(engines)].copy()

    n_sensors = len(sensors)
    fig, axes = plt.subplots(n_sensors, 1, figsize=(10, 3 * n_sensors), sharex=True)
    if n_sensors == 1:
        axes = [axes]

    for ax, s in zip(axes, sensors):
        # RUL decreases as cycle increases; plot RUL on x-axis for degradation view
        sns.lineplot(
            data=subset,
            x="RUL",
            y=s,
            hue="engine_id",
            marker="o",
            linewidth=1.0,
            alpha=0.8,
            ax=ax,
        )
        ax.invert_xaxis()  # RUL high -> left, near-failure -> right
        ax.set_title(f"{s} vs RUL (sample engines)")
        ax.set_ylabel(s)

    axes[-1].set_xlabel("RUL (cycles)")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def identify_monotonic_sensors(df: pd.DataFrame, sensors: List[str], corr_df: pd.DataFrame) -> pd.DataFrame:
    """
    Identify sensors with strong monotonic degradation behavior.

    Heuristic:
    - |Spearman| >= 0.5 (strong monotonic relationship)
    - Direction: negative spearman implies sensor value tends to increase toward failure if RUL decreases.
    """
    strong = corr_df[corr_df["spearman"].abs() >= 0.5].copy()
    strong["direction"] = np.where(strong["spearman"] < 0, "sensor increases as RUL decreases", "sensor decreases as RUL decreases")
    return strong


def main() -> None:
    df = load_processed_train()
    sensors = get_sensor_columns(df)

    corr_df = compute_correlations(df, sensors)
    print("Top correlations (by Spearman):")
    print(corr_df.sort_values("spearman", key=lambda s: s.abs(), ascending=False).head(10))

    # 3. Plot correlation bar charts
    corr_plot_path = EDA_DIR / "sensor_rul_correlations.png"
    plot_correlation_bars(corr_df, corr_plot_path)

    # 4. Plot sensor trajectories vs RUL for top correlated sensors
    top_sensors = pick_top_sensors(corr_df, k=5)
    traj_plot_path = EDA_DIR / "sensor_rul_trajectories.png"
    plot_sensor_vs_rul(df, top_sensors, traj_plot_path)

    # 5. Identify sensors with strong monotonic degradation behavior
    strong_df = identify_monotonic_sensors(df, sensors, corr_df)
    print("\nSensors with strong monotonic degradation behavior (|Spearman| >= 0.5):")
    print(strong_df)

    print("\nSaved plots to:")
    print(f"- {corr_plot_path.as_posix()}")
    print(f"- {traj_plot_path.as_posix()}")


if __name__ == "__main__":
    main()

