# 2026 APDM Sabrina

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

## Setup di VSCode Server

```bash
mkdir 2026_apdm_sabrina
cd 2026_apdm_sabrina
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name 2026_apdm_sabrina --display-name "Python (2026_apdm_sabrina)"
```

Masukkan tiga file parquet ke:

```text
data/raw/
```

Nama file yang diharapkan:

```text
train-00000-of-00003.parquet
train-00001-of-00003.parquet
train-00002-of-00003.parquet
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

Atau buka `01_multimodal_iemocap.ipynb` di VSCode server dan jalankan cell secara berurutan.
