"""Train win-probability models from Cricsheet features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from xgboost import XGBClassifier

from ml.constants import (
    FEATURE_COLUMNS,
    MODEL_KEYS,
    TEST_FEATURE_COLUMNS,
    TEST_MODEL_KEYS,
)
from ml.cricsheet import build_feature_dataframe
from ml.cricsheet_test import build_test_feature_dataframe


def time_split(df: pd.DataFrame, test_frac: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.copy()
    df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce")
    df = df.sort_values("match_date")
    split_idx = int(len(df) * (1 - test_frac))
    return df.iloc[:split_idx], df.iloc[split_idx:]


def evaluate(name: str, y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    metrics = {
        "log_loss": float(log_loss(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10)
    metrics["calibration"] = {
        "mean_predicted": [float(x) for x in prob_pred],
        "fraction_positive": [float(x) for x in prob_true],
    }
    print(f"\n{name}: log_loss={metrics['log_loss']:.4f}  "
          f"brier={metrics['brier_score']:.4f}  auc={metrics['roc_auc']:.4f}")
    return metrics


def train_limited_overs_model(
    df: pd.DataFrame,
    model_key: str,
    *,
    use_xgb: bool = True,
) -> tuple[object | None, dict]:
    subset = df[
        (df["match_type"].str.lower() == model_key.split("_")[0])
        & (df["innings_number"] == (1 if "innings1" in model_key else 2))
    ]
    if len(subset) < 500:
        print(f"Skipping {model_key}: only {len(subset)} rows")
        return None, {}

    train_df, test_df = time_split(subset)
    X_train = train_df[FEATURE_COLUMNS].values
    y_train = train_df["label"].values
    X_test = test_df[FEATURE_COLUMNS].values
    y_test = test_df["label"].values

    model = _make_model(use_xgb)
    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:, 1]
    metrics = evaluate(model_key, y_test, y_prob)
    metrics["train_rows"] = len(train_df)
    metrics["test_rows"] = len(test_df)
    return model, metrics


def train_test_model(
    df: pd.DataFrame,
    model_key: str,
    *,
    use_xgb: bool = True,
) -> tuple[object | None, dict]:
    inn_num = int(model_key.replace("test_innings", ""))
    subset = df[df["innings_number"] == inn_num]
    if len(subset) < 200:
        print(f"Skipping {model_key}: only {len(subset)} rows")
        return None, {}

    train_df, test_df = time_split(subset)
    X_train = train_df[TEST_FEATURE_COLUMNS].values
    y_train = train_df["label"].values
    X_test = test_df[TEST_FEATURE_COLUMNS].values
    y_test = test_df["label"].values

    model = _make_model(use_xgb)
    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:, 1]
    metrics = evaluate(model_key, y_test, y_prob)
    metrics["train_rows"] = len(train_df)
    metrics["test_rows"] = len(test_df)
    return model, metrics


def _make_model(use_xgb: bool):
    if use_xgb:
        return XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )
    return LogisticRegression(max_iter=1000, C=1.0)


def save_artifact(output_dir: Path, model_key: str, model, features: list[str]) -> None:
    artifact = {"model": model, "features": features, "model_key": model_key}
    out_path = output_dir / f"{model_key}.joblib"
    joblib.dump(artifact, out_path)
    print(f"Saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train win probability models")
    parser.add_argument("--data-dir", type=Path, default=Path("all_json"))
    parser.add_argument(
        "--tests-dir",
        type=Path,
        default=Path("tests_json"),
        help="Directory with Cricsheet Test JSON files",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("ml/models"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--tests-only", action="store_true")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_metrics: dict = {}
    total_rows = 0

    if not args.tests_only and args.data_dir.exists():
        print(f"Building T20/ODI features from {args.data_dir} ...")
        df = build_feature_dataframe(args.data_dir, limit=args.limit)
        total_rows += len(df)
        print(f"T20/ODI rows: {len(df):,}  matches: {df['match_id'].nunique():,}")

        for key in MODEL_KEYS:
            model, metrics = train_limited_overs_model(
                df, key, use_xgb=not args.baseline
            )
            if model is None:
                continue
            save_artifact(args.output_dir, key, model, FEATURE_COLUMNS)
            all_metrics[key] = metrics

    if not args.skip_tests and args.tests_dir.exists():
        print(f"\nBuilding Test features from {args.tests_dir} ...")
        test_df = build_test_feature_dataframe(args.tests_dir, limit=args.limit)
        total_rows += len(test_df)
        print(f"Test rows: {len(test_df):,}  matches: {test_df['match_id'].nunique():,}")

        for key in TEST_MODEL_KEYS:
            model, metrics = train_test_model(
                test_df, key, use_xgb=not args.baseline
            )
            if model is None:
                continue
            save_artifact(args.output_dir, key, model, TEST_FEATURE_COLUMNS)
            all_metrics[key] = metrics

    meta = {
        "feature_columns": FEATURE_COLUMNS,
        "test_feature_columns": TEST_FEATURE_COLUMNS,
        "model_keys": list(all_metrics.keys()),
        "metrics": all_metrics,
        "total_rows": total_rows,
    }
    meta_path = args.output_dir / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nMetadata saved to {meta_path}")


if __name__ == "__main__":
    main()
