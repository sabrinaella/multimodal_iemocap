from __future__ import annotations

from tensorflow.keras.layers import (
    LSTM,
    Add,
    Attention,
    BatchNormalization,
    Bidirectional,
    Concatenate,
    Conv2D,
    Dense,
    Dropout,
    Embedding,
    Flatten,
    GlobalAveragePooling1D,
    Input,
    LayerNormalization,
    MaxPooling2D,
    MultiHeadAttention,
    Reshape,
)
from tensorflow.keras.models import Model

from src.config import MAX_TEXT_LEN, MAX_WORDS


def build_multimodal_model(num_classes: int) -> Model:
    audio_input = Input(shape=(128, 128, 1), name="audio_input")

    x_audio = Conv2D(32, (3, 3), activation="relu", padding="same")(audio_input)
    x_audio = BatchNormalization()(x_audio)
    x_audio = MaxPooling2D((2, 2))(x_audio)

    x_audio = Conv2D(64, (3, 3), activation="relu", padding="same")(x_audio)
    x_audio = BatchNormalization()(x_audio)
    x_audio = MaxPooling2D((2, 2))(x_audio)

    x_audio = Conv2D(128, (3, 3), activation="relu", padding="same")(x_audio)
    x_audio = BatchNormalization()(x_audio)
    x_audio = MaxPooling2D((2, 2))(x_audio)

    x_audio = Flatten()(x_audio)
    x_audio = Dense(256, activation="relu")(x_audio)
    x_audio = Dropout(0.3)(x_audio)
    audio_embedding = Dense(128, activation="relu", name="audio_embedding")(x_audio)

    text_input = Input(shape=(MAX_TEXT_LEN,), name="text_input")

    x_text = Embedding(input_dim=MAX_WORDS, output_dim=300)(text_input)
    x_text = Bidirectional(LSTM(128, return_sequences=True))(x_text)
    attention_text = Attention()([x_text, x_text])
    x_text = GlobalAveragePooling1D()(attention_text)
    x_text = Dense(256, activation="relu")(x_text)
    x_text = Dropout(0.3)(x_text)
    text_embedding = Dense(128, activation="relu", name="text_embedding")(x_text)

    audio_expand = Reshape((1, 128))(audio_embedding)
    text_expand = Reshape((1, 128))(text_embedding)

    audio_to_text = MultiHeadAttention(num_heads=4, key_dim=128)(
        query=audio_expand,
        value=text_expand,
        key=text_expand,
    )
    text_to_audio = MultiHeadAttention(num_heads=4, key_dim=128)(
        query=text_expand,
        value=audio_expand,
        key=audio_expand,
    )

    audio_to_text = Add()([audio_expand, audio_to_text])
    audio_to_text = LayerNormalization()(audio_to_text)

    text_to_audio = Add()([text_expand, text_to_audio])
    text_to_audio = LayerNormalization()(text_to_audio)

    audio_to_text = Flatten()(audio_to_text)
    text_to_audio = Flatten()(text_to_audio)

    fusion = Concatenate()([audio_to_text, text_to_audio])
    fusion = Dense(256, activation="relu")(fusion)
    fusion = Dropout(0.4)(fusion)
    output = Dense(num_classes, activation="softmax", name="emotion_output")(fusion)

    model = Model(inputs=[audio_input, text_input], outputs=output)
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
