from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import EMOTION_ORDER, RAW_DATA_DIR, TARGET_EMOTION_MAP


def find_parquet_files(raw_data_dir: Path = RAW_DATA_DIR) -> list[Path]:
    files = sorted(raw_data_dir.glob("train-*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"Tidak ada file parquet di {raw_data_dir}. "
            "Masukkan train-00000-of-00003.parquet sampai train-00002-of-00003.parquet."
        )
    return files


def load_raw_parquet(raw_data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    parquet_files = find_parquet_files(raw_data_dir)
    columns = [
        "file",
        "audio",
        "gender",
        "transcription",
        "major_emotion",
    ]
    frames = [pd.read_parquet(file, columns=columns) for file in parquet_files]
    return pd.concat(frames, ignore_index=True)


def prepare_emotion_dataset(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    df = df[df["major_emotion"].isin(TARGET_EMOTION_MAP)].copy()
    df["emotion"] = df["major_emotion"].map(TARGET_EMOTION_MAP)
    df["emotion"] = pd.Categorical(df["emotion"], categories=EMOTION_ORDER, ordered=True)
    df["text"] = df["transcription"].fillna("").astype(str).str.strip()
    df["gender"] = df["gender"].fillna("Unknown").astype(str)
    df = df[df["text"] != ""].reset_index(drop=True)
    return df[["file", "audio", "text", "emotion", "gender", "major_emotion"]]


def build_distribution_reports(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    emotion_distribution = (
        df["emotion"]
        .value_counts()
        .reindex(EMOTION_ORDER)
        .rename_axis("emotion")
        .reset_index(name="count")
    )
    gender_distribution = (
        df["gender"]
        .value_counts()
        .rename_axis("gender")
        .reset_index(name="count")
    )
    gender_per_emotion = pd.crosstab(df["emotion"], df["gender"]).reindex(EMOTION_ORDER)
    emotion_per_gender = pd.crosstab(df["gender"], df["emotion"])[EMOTION_ORDER]

    return {
        "emotion_distribution": emotion_distribution,
        "gender_distribution": gender_distribution,
        "gender_per_emotion": gender_per_emotion,
        "emotion_per_gender": emotion_per_gender,
    }
