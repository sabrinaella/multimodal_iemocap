from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)

from src.config import EMOTION_ORDER, FIGURE_DIR, REPORT_DIR


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    metadata: pd.DataFrame,
) -> tuple[dict, pd.DataFrame, np.ndarray]:
    true_label = np.argmax(y_true, axis=1)
    pred_label = np.argmax(y_pred_proba, axis=1)

    metrics = {
        "weighted_accuracy": float(accuracy_score(true_label, pred_label)),
        "unweighted_accuracy": float(recall_score(true_label, pred_label, average="macro")),
        "macro_f1": float(f1_score(true_label, pred_label, average="macro")),
    }

    prediction_df = metadata.copy()
    prediction_df["true_label"] = [EMOTION_ORDER[i] for i in true_label]
    prediction_df["pred_label"] = [EMOTION_ORDER[i] for i in pred_label]
    prediction_df["is_correct"] = prediction_df["true_label"] == prediction_df["pred_label"]

    cm = confusion_matrix(true_label, pred_label, labels=list(range(len(EMOTION_ORDER))))
    return metrics, prediction_df, cm


def build_gender_evaluation(prediction_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for gender, group in prediction_df.groupby("gender"):
        rows.append(
            {
                "gender": gender,
                "total": int(len(group)),
                "accuracy": float((group["true_label"] == group["pred_label"]).mean()),
                "macro_f1": float(
                    f1_score(
                        group["true_label"],
                        group["pred_label"],
                        labels=EMOTION_ORDER,
                        average="macro",
                        zero_division=0,
                    )
                ),
                "unweighted_accuracy": float(
                    recall_score(
                        group["true_label"],
                        group["pred_label"],
                        labels=EMOTION_ORDER,
                        average="macro",
                        zero_division=0,
                    )
                ),
            }
        )
    return pd.DataFrame(rows)


def save_evaluation_outputs(
    metrics: dict,
    prediction_df: pd.DataFrame,
    confusion: np.ndarray,
    report_dir: Path = REPORT_DIR,
    figure_dir: Path = FIGURE_DIR,
) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    (report_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    report_text = classification_report(
        prediction_df["true_label"],
        prediction_df["pred_label"],
        labels=EMOTION_ORDER,
        target_names=EMOTION_ORDER,
        zero_division=0,
    )
    (report_dir / "classification_report.txt").write_text(report_text, encoding="utf-8")

    prediction_df.to_csv(report_dir / "test_predictions.csv", index=False)
    build_gender_evaluation(prediction_df).to_csv(
        report_dir / "evaluation_by_gender.csv",
        index=False,
    )

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        confusion,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=EMOTION_ORDER,
        yticklabels=EMOTION_ORDER,
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(figure_dir / "confusion_matrix.png", dpi=200)
    plt.close()


def save_training_curves(history, figure_dir: Path = FIGURE_DIR) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 5))
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figure_dir / "training_loss.png", dpi=200)
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.plot(history.history["accuracy"], label="Train Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figure_dir / "training_accuracy.png", dpi=200)
    plt.close()
