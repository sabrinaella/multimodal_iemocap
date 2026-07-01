from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"
FIGURE_DIR = OUTPUT_DIR / "figures"
REPORT_DIR = OUTPUT_DIR / "reports"
LOG_DIR = OUTPUT_DIR / "logs"

PARQUET_PATTERN = "train-*.parquet"

SEED = 42

TARGET_EMOTION_MAP = {
    "angry": "angry",
    "sad": "sad",
    "neutral": "neutral",
    "happy": "happy",
    "excited": "happy",
}

EMOTION_ORDER = ["angry", "happy", "neutral", "sad"]

AUDIO_SAMPLE_RATE = 16000
N_MELS = 128
MAX_SPEC_LEN = 128

MAX_WORDS = 10000
MAX_TEXT_LEN = 100

TEST_SIZE = 0.10
VALID_SIZE = 0.10
BATCH_SIZE = 16
EPOCHS = 30


def ensure_output_dirs() -> None:
    for directory in [
        PROCESSED_DATA_DIR,
        MODEL_DIR,
        FIGURE_DIR,
        REPORT_DIR,
        LOG_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)
