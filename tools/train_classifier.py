"""
train_classifier.py — Fall Risk ML Classifier Training Script
==============================================================
Collects feature vectors from labeled CSV session logs and trains
an XGBoost / scikit-learn classifier, then exports it to ONNX format
for deployment on the Jetson Nano Orin.

Usage:
    python tools/train_classifier.py \
        --data-dir logs/ \
        --output models/fall_risk_classifier.onnx \
        --model xgboost

Author: Pre-Fall Detection System
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── Label Mapping ─────────────────────────────────────────────────────────────

LABEL_MAP = {"SAFE": 0, "WARNING": 1, "DANGER": 2}


# ── Data Loading ──────────────────────────────────────────────────────────────

def load_labeled_data(data_dir: str) -> tuple:
    """
    Load all CSV session logs from data_dir and concatenate into a
    single feature matrix X and label vector y.

    Args:
        data_dir: Directory containing labeled CSV files.

    Returns:
        (X: np.ndarray shape [N, 9], y: np.ndarray shape [N])
    """
    feature_cols = [
        "trunk_lean_angle",
        "com_x",
        "com_y",
        "bos_width",
        "com_bos_ratio",
        "lateral_com_velocity",
        "stability_score",
        "knee_flexion_left",
        "knee_flexion_right",
    ]

    all_dfs = []
    csv_files = list(Path(data_dir).glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in: {data_dir}")

    for csv_path in csv_files:
        df = pd.read_csv(csv_path)
        if "risk_level" not in df.columns:
            logger.warning("Skipping %s — missing 'risk_level' column.", csv_path)
            continue
        # Only keep rows with valid detections
        df = df[df[feature_cols].notna().all(axis=1)]
        all_dfs.append(df)
        logger.info("Loaded %d rows from %s", len(df), csv_path.name)

    combined = pd.concat(all_dfs, ignore_index=True)
    logger.info("Total samples: %d", len(combined))

    # Log class distribution
    counts = combined["risk_level"].value_counts()
    logger.info("Class distribution:\n%s", counts.to_string())

    X = combined[feature_cols].values.astype(np.float32)
    y = combined["risk_level"].map(LABEL_MAP).values.astype(np.int64)

    return X, y


# ── Model Training ────────────────────────────────────────────────────────────

def train_xgboost(X: np.ndarray, y: np.ndarray):
    """Train an XGBoost multiclass classifier."""
    try:
        from xgboost import XGBClassifier  # type: ignore
    except ImportError as exc:
        raise ImportError("xgboost not installed. Run: pip install xgboost") from exc

    from sklearn.model_selection import StratifiedKFold, cross_val_score

    clf = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        use_label_encoder=False,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    )

    # Cross-validation to estimate generalisation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(clf, X, y, cv=cv, scoring="f1_macro")
    logger.info("CV F1-macro: %.3f ± %.3f", scores.mean(), scores.std())

    clf.fit(X, y)
    return clf


def train_sklearn_svm(X: np.ndarray, y: np.ndarray):
    """Train an SVM classifier as an alternative."""
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=10.0, gamma="scale", probability=True,
                    decision_function_shape="ovr", random_state=42)),
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(clf, X, y, cv=cv, scoring="f1_macro")
    logger.info("SVM CV F1-macro: %.3f ± %.3f", scores.mean(), scores.std())

    clf.fit(X, y)
    return clf


# ── ONNX Export ───────────────────────────────────────────────────────────────

def export_to_onnx(clf, model_type: str, output_path: str, n_features: int = 9) -> None:
    """
    Export a trained sklearn/xgboost model to ONNX format.

    Args:
        clf: Trained classifier object.
        model_type: "xgboost" or "sklearn_svm".
        output_path: Destination .onnx file path.
        n_features: Number of input features (must match training).
    """
    try:
        import onnx  # type: ignore
        from skl2onnx import convert_sklearn  # type: ignore
        from skl2onnx.common.data_types import FloatTensorType  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "skl2onnx and onnx not installed. "
            "Run: pip install skl2onnx onnx"
        ) from exc

    initial_type = [("float_input", FloatTensorType([None, n_features]))]
    onnx_model = convert_sklearn(clf, initial_types=initial_type,
                                 target_opset=12)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(onnx_model.SerializeToString())

    logger.info("ONNX model saved: %s", output_path)


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(clf, X: np.ndarray, y: np.ndarray) -> None:
    """Print a full classification report."""
    from sklearn.metrics import classification_report
    y_pred = clf.predict(X)
    report = classification_report(
        y, y_pred,
        target_names=["SAFE", "WARNING", "DANGER"],
        zero_division=0,
    )
    logger.info("Training set classification report:\n%s", report)


# ── CLI Entry Point ───────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and export fall-risk ONNX classifier."
    )
    parser.add_argument(
        "--data-dir", required=True,
        help="Directory containing labeled CSV session logs."
    )
    parser.add_argument(
        "--output", default="models/fall_risk_classifier.onnx",
        help="Output path for the ONNX model."
    )
    parser.add_argument(
        "--model", choices=["xgboost", "svm"], default="xgboost",
        help="Which ML algorithm to use."
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    args = parse_args()

    logger.info("Loading training data from: %s", args.data_dir)
    X, y = load_labeled_data(args.data_dir)

    if args.model == "xgboost":
        logger.info("Training XGBoost classifier …")
        clf = train_xgboost(X, y)
    else:
        logger.info("Training SVM classifier …")
        clf = train_sklearn_svm(X, y)

    evaluate(clf, X, y)
    export_to_onnx(clf, args.model, args.output, n_features=X.shape[1])
    logger.info("Training complete.")


if __name__ == "__main__":
    main()
