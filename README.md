# BioAcoustic Frog Call Classifier

**Mohith Akshay Duggirala · 235819090 · MIT Bengaluru · 2024–25**

A GPU-accelerated two-phase pipeline for automated frog species classification from field audio recordings collected in Coorg, Karnataka (Western Ghats).

---

## Overview

| Phase | Description | Tech |
|-------|-------------|------|
| **Phase 1** | Audio preprocessing, denoising, bandpass filtering, frequency-based species classification | PyTorch · Torchaudio · GPU |
| **Phase 2** | CNN training on log-mel spectrograms for binary species detection | PyTorch · CNN · SpecAugment |

**Dataset:** 1,419 field recordings · 14 target species · Coorg, Karnataka  
**Hardware:** NVIDIA RTX 3050 Laptop GPU (4 GB VRAM)

---

## Results

### Phase 1 — Preprocessing
- **1,419 / 1,419 files** processed (100%)
- **0 errors** · GPU-accelerated at ~1.1 files/sec
- All files denoised, bandpass filtered (500–7000 Hz), and classified by peak frequency

### Phase 2 — CNN Training
| Metric | Value |
|--------|-------|
| Architecture | Conv2D × 3 → GAP → Dense |
| Parameters | 126,434 |
| Best val accuracy | **99.53%** |
| Test accuracy | **98.59%** |
| Training time | 5m 12s (19 epochs, early stop) |

---

## Species Detected

| Species | Files |
|---------|-------|
| *Raorchestes tuberohumorous* | 1,408 |
| *Microhyla sholigari* | 3 |
| *Pseudophyllatus waynadensis* | 3 |
| *Microhyla ornata* | 3 |
| *Minervarya agricola* | 3 |
| *Euphlyctis cyanophlyctis* | 2 |
| *Raorchestes glandulosus* | 2 |
| Others | 5 |

---

## Project Structure

```
MohithAkshay_235819090_BioAcoustic Classifier/
├── config.py                    # All hyperparameters and paths
├── phase1_preprocess.py         # GPU-accelerated audio preprocessing + classification
├── phase2_train.py              # CNN training (binary: R.tuberohumorous vs Other)
├── phase2_predict.py            # Inference script (single file or batch folder)
├── collect_minority_data.py     # iNaturalist data collector for minority species
├── download_dataset.py          # Kaggle dataset downloader
├── requirements.txt             # Python dependencies
│
├── data/
│   ├── raw/                     # Input MP3/WAV files (not tracked by git)
│   ├── processed/<species>/     # Phase 1 output WAVs (not tracked by git)
│   ├── unclassified/            # Files that couldn't be classified
│   └── Frog calls_Reference parameters.xlsx  # Species frequency reference DB
│
├── models/
│   ├── frog_cnn_best.pt         # Best model checkpoint (use Git LFS)
│   ├── frog_cnn_final.pt        # Final model
│   └── label_map.json           # Class index → species name mapping
│
└── outputs/
    ├── phase1_summary.csv       # Per-file classification results
    ├── confusion_matrix.png     # Test set confusion matrix
    ├── training_history_plot.png
    └── training_history.csv
```

---

## Setup & Usage

### 1. Install Dependencies

```bash
pip install torch==2.5.1+cu118 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

### 2. Run Phase 1 — Preprocessing

```bash
python phase1_preprocess.py
```

- Reads MP3s from `data/raw/`
- GPU-accelerated: spectral subtraction, bandpass filter, peak FFT
- Classifies by matching peak frequency to `Frog calls_Reference parameters.xlsx`
- Outputs processed WAVs to `data/processed/<species>/`
- Resume-safe: skips already-processed files

### 3. Run Phase 2 — CNN Training

```bash
python phase2_train.py
```

- Loads WAVs from `data/processed/`
- Binary mode: *R. tuberohumorous* vs *Other*
- SpecAugment + class-weighted loss + WeightedRandomSampler
- Saves best model to `models/frog_cnn_best.pt`

### 4. Run Inference on New Recordings

```bash
# Single file
python phase2_predict.py path/to/recording.wav

# Batch folder
python phase2_predict.py path/to/folder/ --output results.csv

# Custom confidence threshold
python phase2_predict.py path/to/folder/ --threshold 0.90
```

---

## Key Technical Design

### GPU Acceleration (Phase 1)
- **Spectral subtraction**: `torch.stft` / `torch.istft` for noise profile estimation
- **Bandpass filter**: `torchaudio.functional.bandpass_biquad` (cascaded biquads)
- **Peak frequency**: GPU FFT with bin search capped at 7000 Hz to exclude noise

### CNN Architecture (Phase 2)
```
Input (1 × 128 × 216)
→ Conv2D(32) → BN → ReLU → MaxPool2D
→ Conv2D(64) → BN → ReLU → MaxPool2D
→ Conv2D(128) → BN → ReLU → MaxPool2D
→ GlobalAveragePool
→ Dense(256) → Dropout(0.4)
→ Dense(2, softmax)
```

### Handling Class Imbalance
- `CrossEntropyLoss` with inverse-frequency class weights
- `WeightedRandomSampler` for balanced mini-batches
- SpecAugment (frequency + time masking), time shift, Gaussian noise injection

---

## Requirements

```
torch>=2.5.1 (CUDA 11.8)
torchaudio>=2.5.1
librosa>=0.10
soundfile
pandas
openpyxl
scipy
matplotlib
seaborn
scikit-learn
tqdm
```

---

## Reference

Species frequency ranges from:  
`Frog calls_Reference parameters.xlsx` — compiled from field measurements at Coorg recording sites.

Additional data collected via [iNaturalist API](https://api.inaturalist.org/v1) for minority species augmentation.

---

*Submitted as part of the BioAcoustic Classification project · MIT Bengaluru · 2024–25*
