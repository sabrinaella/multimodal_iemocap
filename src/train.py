from __future__ import annotations

import json
import time

from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from src.config import (
    BATCH_SIZE,
    EPOCHS,
    LOG_DIR,
    MODEL_DIR,
    REPORT_DIR,
    ensure_output_dirs,
)
from src.data_loader import build_distribution_reports, load_raw_parquet, prepare_emotion_dataset
from src.evaluate import evaluate_predictions, save_evaluation_outputs, save_training_curves
from src.model import build_multimodal_model
from src.preprocessing import (
    build_audio_features,
    build_labels,
    build_text_features,
    set_random_seed,
    split_dataset,
)


def save_distribution_reports(distribution_reports: dict) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    for name, report in distribution_reports.items():
        report.to_csv(REPORT_DIR / f"{name}.csv", index=name.endswith("_per_emotion") or name.endswith("_per_gender"))


def main() -> None:
    total_start = time.perf_counter()
    timings = {}

    ensure_output_dirs()
    set_random_seed()

    step_start = time.perf_counter()
    raw_df = load_raw_parquet()
    df = prepare_emotion_dataset(raw_df)
    save_distribution_reports(build_distribution_reports(df))
    timings["data_loading_time_seconds"] = time.perf_counter() - step_start

    step_start = time.perf_counter()
    x_audio = build_audio_features(df)
    timings["audio_preprocessing_time_seconds"] = time.perf_counter() - step_start

    step_start = time.perf_counter()
    x_text, _tokenizer = build_text_features(df)
    y, label_encoder = build_labels(df)
    timings["text_preprocessing_time_seconds"] = time.perf_counter() - step_start

    metadata = df[["file", "gender", "emotion", "major_emotion", "text"]].copy()
    splits = split_dataset(x_audio, x_text, y, metadata)
    x_audio_train, x_text_train, y_train, _meta_train = splits["train"]
    x_audio_valid, x_text_valid, y_valid, _meta_valid = splits["valid"]
    x_audio_test, x_text_test, y_test, meta_test = splits["test"]

    model = build_multimodal_model(num_classes=len(label_encoder.classes_))
    callbacks = [
        ModelCheckpoint(
            MODEL_DIR / "best_model.keras",
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
        ),
    ]

    step_start = time.perf_counter()
    history = model.fit(
        [x_audio_train, x_text_train],
        y_train,
        validation_data=([x_audio_valid, x_text_valid], y_valid),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
    )
    timings["training_time_seconds"] = time.perf_counter() - step_start

    model.save(MODEL_DIR / "final_model.keras")
    save_training_curves(history)

    step_start = time.perf_counter()
    y_pred_proba = model.predict([x_audio_test, x_text_test])
    metrics, prediction_df, confusion = evaluate_predictions(y_test, y_pred_proba, meta_test)
    save_evaluation_outputs(metrics, prediction_df, confusion)
    timings["evaluation_time_seconds"] = time.perf_counter() - step_start

    timings["total_runtime_seconds"] = time.perf_counter() - total_start
    run_summary = {
        "dataset_total_after_filter": int(len(df)),
        "emotion_classes": list(label_encoder.classes_),
        "metrics": metrics,
        "timings": timings,
    }
    (LOG_DIR / "run_summary.json").write_text(
        json.dumps(run_summary, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(run_summary, indent=2))


if __name__ == "__main__":
    main()
