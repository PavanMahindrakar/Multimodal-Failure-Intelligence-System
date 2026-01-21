"""
FD001 tabular baseline: Logistic Regression (binary classification).

Target:
- label = 1 if RUL <= 30 cycles, else 0

Outputs:
- JSON metrics saved under evaluation/
- confusion matrix PNG saved under report/
"""

from pathlib import Path

import numpy as np

from ml_baselines.fd001_tabular_common import (
    BaselineConfig,
    build_tabular_dataset,
    compute_metrics,
    plot_and_save_confusion_matrix,
    save_metrics,
)


def main():
    cfg = BaselineConfig()
    train_table, val_table, feature_cols = build_tabular_dataset(cfg)

    X_train = train_table[feature_cols].to_numpy(dtype=np.float32)
    y_train = train_table["label"].to_numpy(dtype=np.int64)

    X_val = val_table[feature_cols].to_numpy(dtype=np.float32)
    y_val = val_table["label"].to_numpy(dtype=np.int64)

    # Logistic Regression baseline with standardization
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", n_jobs=None)),
        ]
    )
    model.fit(X_train, y_train)

    # Probability of class 1
    y_prob = model.predict_proba(X_val)[:, 1]

    metrics = compute_metrics(y_val, y_prob, threshold=0.5)
    metrics.update(
        {
            "model": "logistic_regression",
            "features": len(feature_cols),
            "rolling_window": cfg.rolling_window,
            "rul_threshold": cfg.rul_threshold,
            "val_ratio": cfg.val_ratio,
            "seed": cfg.seed,
        }
    )

    out_metrics = Path("evaluation") / "fd001_logreg_metrics.json"
    out_cm = Path("report") / "fd001_logreg_confusion_matrix.png"

    save_metrics(metrics, out_metrics)
    plot_and_save_confusion_matrix(
        y_val,
        y_prob,
        threshold=metrics["threshold"],
        title="FD001 Logistic Regression (val) - Confusion Matrix",
        out_path=out_cm,
    )

    print("Saved metrics to:", out_metrics.as_posix())
    print("Saved confusion matrix to:", out_cm.as_posix())
    print("Metrics:", metrics)


if __name__ == "__main__":
    main()

