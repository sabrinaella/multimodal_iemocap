from __future__ import annotations

from io import BytesIO

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.utils import to_categorical
from tqdm.auto import tqdm

from src.config import (
    AUDIO_SAMPLE_RATE,
    EMOTION_ORDER,
    MAX_SPEC_LEN,
    MAX_TEXT_LEN,
    MAX_WORDS,
    N_MELS,
    SEED,
    TEST_SIZE,
    VALID_SIZE,
)


def set_random_seed(seed: int = SEED) -> None:
    import random
    import tensorflow as tf

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _extract_audio_bytes(audio_value: object) -> bytes | None:
    if isinstance(audio_value, dict):
        return audio_value.get("bytes")

    if hasattr(audio_value, "as_py"):
        value = audio_value.as_py()
        if isinstance(value, dict):
            return value.get("bytes")

    return None


def extract_melspectrogram_from_bytes(
    audio_value: object,
    sample_rate: int = AUDIO_SAMPLE_RATE,
    n_mels: int = N_MELS,
    max_len: int = MAX_SPEC_LEN,
) -> np.ndarray:
    audio_bytes = _extract_audio_bytes(audio_value)
    if not audio_bytes:
        return np.zeros((n_mels, max_len), dtype=np.float32)

    try:
        audio, sr = sf.read(BytesIO(audio_bytes), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if sr != sample_rate:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=sample_rate)

        mel = librosa.feature.melspectrogram(y=audio, sr=sample_rate, n_mels=n_mels)
        mel_db = librosa.power_to_db(mel, ref=np.max)

        if mel_db.shape[1] < max_len:
            pad_width = max_len - mel_db.shape[1]
            mel_db = np.pad(mel_db, pad_width=((0, 0), (0, pad_width)), mode="constant")
        else:
            mel_db = mel_db[:, :max_len]

        return mel_db.astype(np.float32)
    except Exception:
        return np.zeros((n_mels, max_len), dtype=np.float32)


def build_audio_features(df: pd.DataFrame) -> np.ndarray:
    audio_features = [
        extract_melspectrogram_from_bytes(audio_value)
        for audio_value in tqdm(df["audio"], desc="Extracting audio features")
    ]
    x_audio = np.asarray(audio_features, dtype=np.float32)
    return x_audio[..., np.newaxis]


def build_text_features(df: pd.DataFrame) -> tuple[np.ndarray, Tokenizer]:
    tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
    tokenizer.fit_on_texts(df["text"])
    sequences = tokenizer.texts_to_sequences(df["text"])
    x_text = pad_sequences(
        sequences,
        maxlen=MAX_TEXT_LEN,
        padding="post",
        truncating="post",
    )
    return x_text, tokenizer


def build_labels(df: pd.DataFrame) -> tuple[np.ndarray, LabelEncoder]:
    label_encoder = LabelEncoder()
    label_encoder.fit(EMOTION_ORDER)
    encoded = label_encoder.transform(df["emotion"].astype(str))
    y = to_categorical(encoded, num_classes=len(label_encoder.classes_))
    return y, label_encoder


def split_dataset(
    x_audio: np.ndarray,
    x_text: np.ndarray,
    y: np.ndarray,
    metadata: pd.DataFrame,
):
    stratify_labels = np.argmax(y, axis=1)
    x_audio_train, x_audio_temp, x_text_train, x_text_temp, y_train, y_temp, meta_train, meta_temp = train_test_split(
        x_audio,
        x_text,
        y,
        metadata,
        test_size=VALID_SIZE + TEST_SIZE,
        random_state=SEED,
        stratify=stratify_labels,
    )

    temp_stratify_labels = np.argmax(y_temp, axis=1)
    relative_test_size = TEST_SIZE / (VALID_SIZE + TEST_SIZE)
    x_audio_valid, x_audio_test, x_text_valid, x_text_test, y_valid, y_test, meta_valid, meta_test = train_test_split(
        x_audio_temp,
        x_text_temp,
        y_temp,
        meta_temp,
        test_size=relative_test_size,
        random_state=SEED,
        stratify=temp_stratify_labels,
    )

    return {
        "train": (x_audio_train, x_text_train, y_train, meta_train.reset_index(drop=True)),
        "valid": (x_audio_valid, x_text_valid, y_valid, meta_valid.reset_index(drop=True)),
        "test": (x_audio_test, x_text_test, y_test, meta_test.reset_index(drop=True)),
    }
