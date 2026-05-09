"""
config.py — Central configuration for BioAcoustic Frog Classifier
Mohith Akshay Duggirala · 235819090 · MIT Bengaluru 2024-25
"""

import os

# ── Project Root ──────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))

# ── Phase 1: Preprocessing Paths ─────────────────────────────────────────────
RAW_AUDIO_DIR    = os.path.join(ROOT, "data", "raw")          # put MP3s here
EXCEL_PATH       = os.path.join(ROOT, "data", "Frog calls_Reference parameters.xlsx")
PROCESSED_DIR    = os.path.join(ROOT, "data", "processed")    # classified WAVs per species
SPECTROGRAM_DIR  = os.path.join(ROOT, "data", "spectrograms") # saved PNG spectrograms
SUMMARY_CSV      = os.path.join(ROOT, "outputs", "phase1_summary.csv")
UNCLASSIFIED_DIR = os.path.join(ROOT, "data", "unclassified") # no-match files

# ── Phase 1: Audio Processing Parameters ─────────────────────────────────────
NOISE_START_SEC  = 0      # start of noise sample window (seconds)
NOISE_END_SEC    = 1      # end of noise sample window (seconds)
LOW_FREQ_HZ      = 500    # bandpass lower cutoff (Hz)
HIGH_FREQ_HZ     = 7000   # bandpass upper cutoff (Hz) — extended to cover 5600-6200 Hz species calls
BUTTER_ORDER     = 4      # Butterworth filter order (higher = steeper roll-off)

# ── Phase 1: Excel Column Names ───────────────────────────────────────────────
# Note: "Speceis" is intentional — matches the typo in the reference Excel file
COL_SPECIES      = "Speceis"
COL_LOW_FREQ     = "Low Freq (Hz)"
COL_HIGH_FREQ    = "High Freq (Hz)"

# ── Phase 2: CNN Training Paths ───────────────────────────────────────────────
MODEL_DIR        = os.path.join(ROOT, "models")
MODEL_PATH       = os.path.join(MODEL_DIR, "frog_cnn.keras")
BEST_MODEL_PATH  = os.path.join(MODEL_DIR, "frog_cnn_best.keras")
LABEL_MAP_PATH   = os.path.join(MODEL_DIR, "label_map.json")
TRAIN_HISTORY_CSV= os.path.join(ROOT, "outputs", "training_history.csv")
CONFUSION_PLOT   = os.path.join(ROOT, "outputs", "confusion_matrix.png")

# ── Phase 2: Mel Spectrogram Parameters ──────────────────────────────────────
SAMPLE_RATE      = 22050  # resample all audio to this rate for consistency
N_MELS           = 128    # number of mel filter banks
HOP_LENGTH       = 512    # STFT hop length
N_FFT            = 2048   # FFT window size
FIXED_DURATION   = 5.0    # clip/pad all audio to this duration (seconds)
# → results in shape (N_MELS, time_frames) = (128, ~215) input to CNN

# ── Phase 2: Training Hyperparameters ─────────────────────────────────────────
BATCH_SIZE       = 16
EPOCHS           = 50
LEARNING_RATE    = 1e-3
VAL_SPLIT        = 0.15   # fraction of training data used for validation
TEST_SPLIT       = 0.15   # fraction held out completely for testing
RANDOM_SEED      = 42
DROPOUT_RATE     = 0.4
PATIENCE         = 10     # early stopping patience (epochs)

# ── Ensure all directories exist ─────────────────────────────────────────────
for _dir in [RAW_AUDIO_DIR, PROCESSED_DIR, SPECTROGRAM_DIR,
             UNCLASSIFIED_DIR, MODEL_DIR,
             os.path.join(ROOT, "outputs")]:
    os.makedirs(_dir, exist_ok=True)
