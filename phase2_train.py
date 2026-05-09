"""
phase2_train.py -- CNN Frog Species Classifier (PyTorch)
Mohith Akshay Duggirala - 235819090 - MIT Bengaluru 2024-25

Pipeline:
  1. Load processed WAVs from data/processed/<species>/
  2. Extract fixed-size log-mel spectrograms (128 x 216 x 1)
  3. Safe train/val/test split (handles single-sample classes)
  4. Build CNN with class-weighted loss (handles 99.2% imbalance)
  5. Train with early stopping + LR scheduling
  6. Save best model + label map + training history + confusion matrix
"""

import os
import sys
import json
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import librosa
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

try:
    from config import (
        PROCESSED_DIR, MODEL_DIR, LABEL_MAP_PATH,
        TRAIN_HISTORY_CSV, CONFUSION_PLOT,
        SAMPLE_RATE, N_MELS, HOP_LENGTH, N_FFT, FIXED_DURATION,
        BATCH_SIZE, EPOCHS, LEARNING_RATE, VAL_SPLIT, TEST_SPLIT,
        RANDOM_SEED, DROPOUT_RATE, PATIENCE,
    )
except ImportError:
    print("[ERROR] config.py not found.")
    sys.exit(1)

BEST_MODEL_PATH = os.path.join(MODEL_DIR, "frog_cnn_best.pt")
MODEL_PATH      = os.path.join(MODEL_DIR, "frog_cnn_final.pt")

# ── Binary mode: R.tuberohumorous vs "Other" ──────────────────────────────────
BINARY_MODE     = True
DOMINANT_SPECIES = "Raorchestes tuberohumorous"

np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


# ==============================================================================
#  FEATURE EXTRACTION
# ==============================================================================
TIME_FRAMES = int(np.floor(FIXED_DURATION * SAMPLE_RATE / HOP_LENGTH)) + 1


def wav_to_melspec(wav_path: str) -> np.ndarray:
    """Load WAV -> log-mel spectrogram (N_MELS, TIME_FRAMES) normalised [0,1]."""
    audio, _ = librosa.load(wav_path, sr=SAMPLE_RATE, mono=True)
    target_len = int(FIXED_DURATION * SAMPLE_RATE)
    if len(audio) < target_len:
        audio = np.pad(audio, (0, target_len - len(audio)))
    else:
        audio = audio[:target_len]

    mel    = librosa.feature.melspectrogram(
        y=audio, sr=SAMPLE_RATE, n_mels=N_MELS,
        hop_length=HOP_LENGTH, n_fft=N_FFT,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    mn, mx  = log_mel.min(), log_mel.max()
    log_mel = (log_mel - mn) / (mx - mn + 1e-8)
    return log_mel.astype(np.float32)   # (N_MELS, TIME_FRAMES)


# ==============================================================================
#  DATASET  — aggressive augmentation for minority class
# ==============================================================================
class FrogDataset(Dataset):
    def __init__(self, paths, labels, augment=False):
        self.paths   = paths
        self.labels  = labels
        self.augment = augment

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        mel   = wav_to_melspec(self.paths[idx])          # (N_MELS, TIME_FRAMES)
        label = self.labels[idx]

        if self.augment:
            # 1. Time shift (+/- 15%)
            shift = int(TIME_FRAMES * 0.15 * np.random.uniform(-1, 1))
            mel   = np.roll(mel, shift, axis=1)

            # 2. Frequency masking (SpecAugment)
            f0  = np.random.randint(0, N_MELS // 4)
            fw  = np.random.randint(4, N_MELS // 6)
            mel[f0:f0 + fw, :] = 0

            # 3. Time masking
            t0  = np.random.randint(0, TIME_FRAMES // 4)
            tw  = np.random.randint(4, TIME_FRAMES // 8)
            mel[:, t0:t0 + tw] = 0

            # 4. Gaussian noise (stronger for minority class)
            noise_scale = 0.02 if label == 1 else 0.005
            mel = mel + np.random.normal(0, noise_scale, mel.shape).astype(np.float32)
            mel = np.clip(mel, 0.0, 1.0)

            # 5. Amplitude scaling
            mel = mel * np.random.uniform(0.8, 1.2)
            mel = np.clip(mel, 0.0, 1.0)

        mel   = torch.from_numpy(mel).unsqueeze(0)       # (1, N_MELS, TIME_FRAMES)
        label = torch.tensor(label, dtype=torch.long)
        return mel, label


# ==============================================================================
#  MODEL
# ==============================================================================
class FrogCNN(nn.Module):
    """
    Lightweight CNN: 3x (Conv->BN->ReLU->MaxPool) -> GAP -> Dense -> Softmax
    """
    def __init__(self, num_classes: int, dropout: float = 0.4):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(1,  32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 2
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 3
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.gap       = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.gap(self.features(x)))


# ==============================================================================
#  SAFE SPLIT (handles classes with very few samples)
# ==============================================================================
def safe_split(paths, labels, test_frac, val_frac, seed):
    """
    Stratified split that gracefully handles classes with 1-2 samples
    by assigning them only to the training set.
    """
    from collections import defaultdict
    rng = np.random.default_rng(seed)

    by_class = defaultdict(list)
    for i, lbl in enumerate(labels):
        by_class[lbl].append(i)

    train_idx, val_idx, test_idx = [], [], []

    for lbl, idxs in by_class.items():
        idxs = list(rng.permutation(idxs))
        n    = len(idxs)
        if n == 1:
            train_idx.extend(idxs)
        elif n == 2:
            train_idx.append(idxs[0])
            val_idx.append(idxs[1])
        else:
            n_test = max(1, int(n * test_frac))
            n_val  = max(1, int(n * val_frac))
            n_test = min(n_test, n - 2)
            n_val  = min(n_val,  n - n_test - 1)
            test_idx.extend(idxs[:n_test])
            val_idx.extend(idxs[n_test:n_test + n_val])
            train_idx.extend(idxs[n_test + n_val:])

    return (
        [paths[i]  for i in train_idx], [labels[i] for i in train_idx],
        [paths[i]  for i in val_idx],   [labels[i] for i in val_idx],
        [paths[i]  for i in test_idx],  [labels[i] for i in test_idx],
    )


# ==============================================================================
#  MAIN TRAINING
# ==============================================================================
def run_phase2():
    print("\n" + "=" * 60)
    print("  PHASE 2 -- CNN Frog Species Classifier (PyTorch)")
    print("  Mohith Akshay - 235819090 - MIT Bengaluru")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device : {device}")
    if device.type == "cuda":
        print(f"  GPU    : {torch.cuda.get_device_name(0)}")

    # -- Discover WAVs --------------------------------------------------------
    if not os.path.isdir(PROCESSED_DIR):
        print(f"[ERROR] {PROCESSED_DIR} not found. Run Phase 1 first.")
        sys.exit(1)

    all_paths, all_species = [], []
    species_dirs = sorted([
        d for d in os.listdir(PROCESSED_DIR)
        if os.path.isdir(os.path.join(PROCESSED_DIR, d))
        and d.lower() != "unclassified"
    ])

    for sp in species_dirs:
        sp_dir = os.path.join(PROCESSED_DIR, sp)
        wavs   = [f for f in os.listdir(sp_dir) if f.lower().endswith(".wav")]
        for w in wavs:
            all_paths.append(os.path.join(sp_dir, w))
            all_species.append(sp)

    # -- Binary mode: merge all non-dominant species into "Other" -------------
    if BINARY_MODE:
        print(f"\n  [BINARY MODE]  '{DOMINANT_SPECIES}'  vs  'Other'")
        all_species = [
            DOMINANT_SPECIES if s == DOMINANT_SPECIES else "Other"
            for s in all_species
        ]
        class_names = [DOMINANT_SPECIES, "Other"]
        labels      = [0 if s == DOMINANT_SPECIES else 1 for s in all_species]
        n_cls       = 2
        label_map   = {0: DOMINANT_SPECIES, 1: "Other"}
    else:
        le          = LabelEncoder()
        labels      = le.fit_transform(all_species).tolist()
        n_cls       = len(le.classes_)
        label_map   = {int(i): str(c) for i, c in enumerate(le.classes_)}

    print(f"\n  Class distribution:")
    for cls, cnt in zip(*np.unique(all_species, return_counts=True)):
        print(f"    {cls:<45} {cnt:>5} files")

    # -- Split ----------------------------------------------------------------
    tr_p, tr_l, va_p, va_l, te_p, te_l = safe_split(
        all_paths, labels, TEST_SPLIT, VAL_SPLIT, RANDOM_SEED
    )
    print(f"\n  Train : {len(tr_p)}  |  Val : {len(va_p)}  |  Test : {len(te_p)}")

    # -- Class weights (inverse frequency) ------------------------------------
    counts      = np.bincount(tr_l, minlength=n_cls).astype(float)
    counts      = np.where(counts == 0, 1, counts)
    cls_weights = (1.0 / counts)
    cls_weights /= cls_weights.sum() / n_cls
    weight_tensor = torch.tensor(cls_weights, dtype=torch.float32).to(device)
    print(f"\n  Class weights computed (inverse freq, normalised).")

    # -- Datasets & Loaders ---------------------------------------------------
    train_ds = FrogDataset(tr_p, tr_l, augment=True)
    val_ds   = FrogDataset(va_p, va_l, augment=False)
    test_ds  = FrogDataset(te_p, te_l, augment=False)

    # WeightedRandomSampler to oversample minority classes in each batch
    sample_w = [cls_weights[l] for l in tr_l]
    sampler  = WeightedRandomSampler(sample_w, len(sample_w), replacement=True)

    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler,
                          num_workers=0, pin_memory=(device.type == "cuda"))
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=0)
    test_dl  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=0)

    # -- Model ----------------------------------------------------------------
    model     = FrogCNN(num_classes=n_cls, dropout=DROPOUT_RATE).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-6, verbose=False
    )

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Params : {total_params:,}")

    # -- Save label map -------------------------------------------------------
    os.makedirs(MODEL_DIR, exist_ok=True)
    # label_map already set above in binary/non-binary branch
    with open(LABEL_MAP_PATH, "w") as f:
        json.dump(label_map, f, indent=2)
    print(f"  Label map -> {LABEL_MAP_PATH}")

    # -- Training loop --------------------------------------------------------
    print(f"\n  Training up to {EPOCHS} epochs (early stop patience={PATIENCE}) ...\n")

    history       = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc  = 0.0
    patience_left = PATIENCE
    t_start       = time.time()

    for epoch in range(1, EPOCHS + 1):
        # ---- Train
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for mel, lbl in train_dl:
            mel, lbl = mel.to(device), lbl.to(device)
            optimizer.zero_grad()
            out  = model(mel)
            loss = criterion(out, lbl)
            loss.backward()
            optimizer.step()
            tr_loss    += loss.item() * len(lbl)
            tr_correct += (out.argmax(1) == lbl).sum().item()
            tr_total   += len(lbl)

        # ---- Validate
        model.eval()
        va_loss, va_correct, va_total = 0.0, 0, 0
        with torch.no_grad():
            for mel, lbl in val_dl:
                mel, lbl = mel.to(device), lbl.to(device)
                out  = model(mel)
                loss = criterion(out, lbl)
                va_loss    += loss.item() * len(lbl)
                va_correct += (out.argmax(1) == lbl).sum().item()
                va_total   += len(lbl)

        tr_loss /= max(tr_total, 1); tr_acc = tr_correct / max(tr_total, 1)
        va_loss /= max(va_total, 1); va_acc = va_correct / max(va_total, 1)

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)

        scheduler.step(va_loss)
        lr_now = optimizer.param_groups[0]["lr"]

        print(f"  Epoch {epoch:>3}/{EPOCHS}  "
              f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.3f}  "
              f"va_loss={va_loss:.4f} va_acc={va_acc:.3f}  "
              f"lr={lr_now:.2e}")

        # Early stopping / checkpoint
        if va_acc > best_val_acc:
            best_val_acc  = va_acc
            patience_left = PATIENCE
            torch.save({
                "epoch": epoch, "model_state": model.state_dict(),
                "val_acc": va_acc, "label_map": label_map,
            }, BEST_MODEL_PATH)
            print(f"    [*] Best model saved (val_acc={va_acc:.4f})")
        else:
            patience_left -= 1
            if patience_left == 0:
                print(f"\n  Early stopping triggered at epoch {epoch}.")
                break

    total_time = time.time() - t_start
    print(f"\n  Training complete in {total_time:.1f}s")
    print(f"  Best val accuracy : {best_val_acc:.4f}")

    # Load best weights for evaluation
    ckpt = torch.load(BEST_MODEL_PATH, map_location=device)
    model.load_state_dict(ckpt["model_state"])

    # -- Test evaluation ------------------------------------------------------
    model.eval()
    all_preds, all_true = [], []
    te_loss, te_correct, te_total = 0.0, 0, 0
    with torch.no_grad():
        for mel, lbl in test_dl:
            mel, lbl = mel.to(device), lbl.to(device)
            out   = model(mel)
            loss  = criterion(out, lbl)
            te_loss    += loss.item() * len(lbl)
            te_correct += (out.argmax(1) == lbl).sum().item()
            te_total   += len(lbl)
            all_preds.extend(out.argmax(1).cpu().numpy())
            all_true.extend(lbl.cpu().numpy())

    te_acc = te_correct / max(te_total, 1)
    print(f"\n  Test accuracy : {te_acc*100:.2f}%")
    print(f"  Test loss     : {te_loss/max(te_total,1):.4f}")

    if te_total > 0:
        tgt    = [label_map[i] for i in range(n_cls)]
        labels_present = sorted(set(all_true) | set(all_preds))
        tgt_present    = [label_map[i] for i in labels_present]
        print("\n  Classification Report:")
        print(classification_report(all_true, all_preds,
                                    labels=labels_present,
                                    target_names=tgt_present,
                                    zero_division=0))

        cm  = confusion_matrix(all_true, all_preds)
        fig, ax = plt.subplots(figsize=(max(6, n_cls), max(5, n_cls - 1)))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=tgt, yticklabels=tgt, ax=ax)
        ax.set_xlabel("Predicted", fontweight="bold")
        ax.set_ylabel("Actual",    fontweight="bold")
        ax.set_title("Confusion Matrix -- Frog Species CNN", fontweight="bold")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(CONFUSION_PLOT, dpi=120)
        plt.close()
        print(f"  Confusion matrix -> {CONFUSION_PLOT}")

    # -- Save final model + history -------------------------------------------
    torch.save({
        "model_state": model.state_dict(),
        "label_map": label_map, "n_classes": n_cls,
    }, MODEL_PATH)
    print(f"\n  Final model saved -> {MODEL_PATH}")

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(TRAIN_HISTORY_CSV, index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(hist_df["train_acc"], label="Train", color="#2979ff")
    axes[0].plot(hist_df["val_acc"],   label="Val",   color="#00e676")
    axes[0].set_title("Accuracy"); axes[0].legend(); axes[0].set_xlabel("Epoch")

    axes[1].plot(hist_df["train_loss"], label="Train", color="#ff5252")
    axes[1].plot(hist_df["val_loss"],   label="Val",   color="#ffab00")
    axes[1].set_title("Loss"); axes[1].legend(); axes[1].set_xlabel("Epoch")

    plt.suptitle("FrogCNN Training History", fontweight="bold")
    plt.tight_layout()
    hist_plot = TRAIN_HISTORY_CSV.replace(".csv", "_plot.png")
    plt.savefig(hist_plot, dpi=120)
    plt.close()
    print(f"  Training history -> {hist_plot}")

    print("\n" + "=" * 60)
    print("  PHASE 2 COMPLETE")
    print(f"  Best model  -> {BEST_MODEL_PATH}")
    print(f"  Label map   -> {LABEL_MAP_PATH}")
    print(f"  Run phase2_predict.py to classify new recordings.")
    print("=" * 60 + "\n")


# ==============================================================================
if __name__ == "__main__":
    run_phase2()
