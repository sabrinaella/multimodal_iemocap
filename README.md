# Deteksi Emosi Multimodal Menggunakan Integrasi Data Teks dan Audio Berbasis Deep Learning
Project ini menjalankan klasifikasi emosi multimodal IEMOCAP menggunakan audio dan teks. Dataset dibaca dari tiga file parquet lokal, bukan dari Kaggle atau Google Colab.

## Struktur Folder
```text
2026_apdm_sabrina/
├── data/
│   ├── raw/
│   └── processed/
├── src/
├── outputs/
│   ├── figures/
│   ├── logs/
│   ├── models/
│   └── reports/
├── 01_multimodal_iemocap.ipynb
├── requirements.txt
└── README.md
```

## Label Emosi

Dataset difilter menjadi empat label:

```text
angry
happy
neutral
sad
```

Label `excited` dimapping menjadi `happy`. Label lain seperti `frustrated`, `disgust`, `fear`, `surprise`, dan `other` tidak digunakan.

Kolom `EmoAct`, `EmoVal`, dan `EmoDom` tidak digunakan. Kolom `gender` disimpan untuk analisis dan evaluasi per gender, tetapi tidak menjadi input model.

## Output Running

Setiap running akan menyimpan hasil ke:

```text
outputs/models/
outputs/figures/
outputs/reports/
outputs/logs/
```

Durasi komputasi yang dicatat:

```text
data_loading_time_seconds
audio_preprocessing_time_seconds
text_preprocessing_time_seconds
training_time_seconds
evaluation_time_seconds
total_runtime_seconds
```

## Menjalankan Training dari Terminal

```bash
source .venv/bin/activate
python -m src.train
```