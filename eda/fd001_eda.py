"""
Exploratory data analysis for NASA C-MAPSS FD001.
Creates basic plots to inspect sensor behavior and degradation trends.
"""

from pathlib import Path
from typing import Iterable, List
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from eda.load_fd001 import load_fd001

# Use a clean style for readability
sns.set_theme(style="whitegrid")

# Folder containing the FD001 files
BASE_PATH = Path("data/raw")


def compute_rul(df: pd.DataFrame) -> pd.DataFrame:
    """Attach Remaining Useful Life (RUL) per row for the training set."""
    max_cycles = df.groupby("engine_id")["cycle"].transform("max")
    df = df.copy()
    df["RUL"] = max_cycles - df["cycle"]
    return df


def plot_sensors_over_cycles(df: pd.DataFrame, sensors: Iterable[str], engines: Iterable[int], title: str):
    """Plot sensor trajectories over cycles for selected engines."""
    subset = df[df["engine_id"].isin(engines)]
    n_sensors = len(sensors)
    fig, axes = plt.subplots(n_sensors, 1, figsize=(10, 3 * n_sensors), sharex=True)
    if n_sensors == 1:
        axes = [axes]
    for ax, sensor in zip(axes, sensors):
        sns.lineplot(
            data=subset,
            x="cycle",
            y=sensor,
            hue="engine_id",
            ax=ax,
            marker="o",
            linewidth=1.0,
            alpha=0.9,
        )
        ax.set_title(f"{sensor} over cycles (selected engines)")
        ax.set_ylabel(sensor)
    axes[-1].set_xlabel("Cycle")
    fig.suptitle(title, y=0.995)
    fig.tight_layout()
    plt.show()


def plot_degradation_trends(train_df: pd.DataFrame, sensors: List[str]):
    """Plot sensor vs cycle colored by RUL to visualize degradation."""
    df = compute_rul(train_df)
    # Normalize RUL color scale for interpretability
    for sensor in sensors:
        plt.figure(figsize=(8, 4))
        scatter = sns.scatterplot(
            data=df,
            x="cycle",
            y=sensor,
            hue="RUL",
            palette="viridis_r",
            alpha=0.5,
            s=15,
        )
        scatter.set_title(f"{sensor} vs cycle (color = RUL)")
        scatter.set_xlabel("Cycle")
        scatter.set_ylabel(sensor)
        plt.legend(title="RUL", bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.tight_layout()
        plt.show()


def plot_cycle_distribution(train_df: pd.DataFrame):
    """Distribution of cycles per engine to understand lifespan spread."""
    cycles = train_df.groupby("engine_id")["cycle"].max().rename("max_cycle")
    plt.figure(figsize=(8, 4))
    sns.histplot(cycles, bins=20, kde=True)
    plt.title("Distribution of max cycles per engine (train)")
    plt.xlabel("Max cycle count")
    plt.ylabel("Engine count")
    plt.tight_layout()
    plt.show()


def correlated_sensors_with_degradation(train_df: pd.DataFrame, top_k: int = 8) -> pd.DataFrame:
    """
    Compute Pearson correlations between sensors and RUL.
    Returns top sensors most correlated (negative indicates degradation with time).
    """
    df = compute_rul(train_df)
    sensor_cols = [c for c in df.columns if c.startswith("sensor_")]
    corr = df[sensor_cols + ["RUL"]].corr()["RUL"].drop("RUL").sort_values()
    top = corr.head(top_k)
    print("\nTop sensors correlated with degradation (most negative first):")
    print(top)
    return top


def comment_on_noise_and_stability(train_df: pd.DataFrame, sensors: Iterable[str], window: int = 5):
    """
    Provide simple noise/stability indicators via rolling std and coefficient of variation.
    """
    df = train_df.copy()
    comments = {}
    for sensor in sensors:
        rolling_std = df.groupby("engine_id")[sensor].rolling(window, min_periods=1).std().reset_index(level=0, drop=True)
        cv = df.groupby("engine_id")[sensor].apply(lambda x: x.std() / (x.mean() + 1e-8))
        comments[sensor] = {
            "median_rolling_std": rolling_std.median(),
            "median_cv_per_engine": cv.median(),
        }
    print("\nSensor noise/stability summary (median across engines):")
    for sensor, stats in comments.items():
        print(f"{sensor}: rolling_std≈{stats['median_rolling_std']:.4f}, cv≈{stats['median_cv_per_engine']:.4f}")
    return comments


def main():
    train_df, test_df, _ = load_fd001(BASE_PATH)

    # Pick a small, interpretable subset of sensors with known signal (adjust as needed)
    sensors_to_view = ["sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_9", "sensor_11"]
    engines_to_view = [1, 2, 3, 4, 5]  # limited engines for clarity

    # 1) Plot selected sensor values over cycles for multiple engines
    plot_sensors_over_cycles(train_df, sensors_to_view[:3], engines_to_view, "Sensor trajectories (sample engines)")

    # 2) Visualize degradation trends toward failure (color by RUL)
    plot_degradation_trends(train_df, sensors_to_view[:2])

    # 3) Plot distribution of cycles per engine
    plot_cycle_distribution(train_df)

    # 4) Identify sensors correlated with degradation (RUL)
    correlated_sensors_with_degradation(train_df, top_k=10)

    # 5) Comment on sensor noise and stability
    comment_on_noise_and_stability(train_df, sensors_to_view[:4], window=5)


if __name__ == "__main__":
    main()
