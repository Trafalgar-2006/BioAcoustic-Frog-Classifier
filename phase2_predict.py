"""
phase2_predict.py -- Frog Species Inference Script
Mohith Akshay Duggirala - 235819090 - MIT Bengaluru 2024-25

Classifies a single audio file or an entire folder of recordings
using the trained CNN model from Phase 2.

Usage:
  python phase2_predict.py audio/my_recording.wav
  python phase2_predict.py audio/field_session/          (batch mode)
  python phase2_predict.py audio/ --threshold 0.85       (custom confidence)
"""

import os
import sys
import json
import argparse
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import librosa

try:
    from config import (
        MODEL_DIR, LABEL_MAP_PATH, SAMPLE_RATE,
        N_MELS, HOP_LENGTH, N_FFT, FIXED_DURATION, DROPOUT_RATE,
    )
except ImportError:
    print("[ERROR] config.py not found.")
    sys.exit(1)

BEST_MODEL_PATH = os.path.join(MODEL_DIR, "frog_cnn_best.pt")
AUDIO_EXTS      = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
TIME_FRAMES     = int(np.floor(FIXED_DURATION * SAMPLE_RATE / HOP_LENGTH)) + 1


# ==============================================================================
#  MODEL (must match phase2_train.py)
# ==============================================================================
class FrogCNN(nn.Module):
    def __init__(self, num_classes: int, dropout: float = 0.4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1,  32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
        self.gap        = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 256), nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.gap(self.features(x)))


# ==============================================================================
#  FEATURE EXTRACTION
# ==============================================================================
def wav_to_melspec(path: str) -> np.ndarray:
    """Load audio -> normalised log-mel spectrogram (1, N_MELS, TIME_FRAMES)."""
    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    target   = int(FIXED_DURATION * SAMPLE_RATE)
    audio    = np.pad(audio, (0, max(0, target - len(audio))))[:target]

    mel     = librosa.feature.melspectrogram(
        y=audio, sr=SAMPLE_RATE, n_mels=N_MELS,
        hop_length=HOP_LENGTH, n_fft=N_FFT,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    mn, mx  = log_mel.min(), log_mel.max()
    log_mel = (log_mel - mn) / (mx - mn + 1e-8)
    return log_mel.astype(np.float32)[np.newaxis, ...]   # (1, N_MELS, TIME_FRAMES)


# ==============================================================================
#  LOAD MODEL
# ==============================================================================
def load_model(device):
    if not os.path.exists(BEST_MODEL_PATH):
        print(f"[ERROR] Model not found: {BEST_MODEL_PATH}")
        print("  Run phase2_train.py first.")
        sys.exit(1)

    if not os.path.exists(LABEL_MAP_PATH):
        print(f"[ERROR] Label map not found: {LABEL_MAP_PATH}")
        sys.exit(1)

    with open(LABEL_MAP_PATH) as f:
        label_map = json.load(f)
    label_map = {int(k): v for k, v in label_map.items()}
    n_cls     = len(label_map)

    ckpt  = torch.load(BEST_MODEL_PATH, map_location=device)
    model = FrogCNN(num_classes=n_cls, dropout=DROPOUT_RATE).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    print(f"  Model loaded  : {BEST_MODEL_PATH}")
    print(f"  Classes       : {list(label_map.values())}")
    print(f"  Best val acc  : {ckpt.get('val_acc', 'N/A')}")
    return model, label_map


# ==============================================================================
#  PREDICT SINGLE FILE
# ==============================================================================
def predict_file(path: str, model, label_map: dict,
                 device, threshold: float = 0.80) -> dict:
    """
    Returns dict with:
      - species     : predicted class name
      - confidence  : softmax probability [0..1]
      - probabilities: all class probabilities
      - flagged     : True if confidence < threshold
    """
    try:
        mel    = wav_to_melspec(path)
        tensor = torch.from_numpy(mel).unsqueeze(0).to(device)  # (1,1,N_MELS,T)
        with torch.no_grad():
            logits = model(tensor)
            probs  = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

        pred_idx    = int(np.argmax(probs))
        confidence  = float(probs[pred_idx])
        species     = label_map[pred_idx]
        all_probs   = {label_map[i]: round(float(p), 4) for i, p in enumerate(probs)}

        return {
            "file":          os.path.basename(path),
            "species":       species,
            "confidence":    round(confidence, 4),
            "probabilities": all_probs,
            "flagged":       confidence < threshold,
        }
    except Exception as e:
        return {
            "file":    os.path.basename(path),
            "species": "ERROR",
            "error":   str(e),
            "flagged": True,
        }


# ==============================================================================
#  MAIN
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Frog species inference using trained CNN"
    )
    parser.add_argument("input", help="Audio file or folder to classify")
    parser.add_argument("--threshold", type=float, default=0.80,
                        help="Confidence threshold below which result is flagged (default: 0.80)")
    parser.add_argument("--output", default=None,
                        help="Optional: save results to this CSV path")
    args = parser.parse_args()

    print("\n" + "=" * 65)
    print("  FrogCNN Inference -- Bioacoustic Species Classifier")
    print("  Mohith Akshay - 235819090 - MIT Bengaluru")
    print("=" * 65)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device : {device}")
    model, label_map = load_model(device)
    print(f"  Confidence threshold : {args.threshold:.0%}\n")

    # Collect files
    target = args.input
    if os.path.isfile(target):
        files = [target]
    elif os.path.isdir(target):
        files = sorted([
            os.path.join(root, f)
            for root, _, fnames in os.walk(target)
            for f in fnames
            if os.path.splitext(f)[1].lower() in AUDIO_EXTS
        ])
        print(f"  Found {len(files)} audio files in '{target}'\n")
    else:
        print(f"[ERROR] '{target}' is not a valid file or folder.")
        sys.exit(1)

    if not files:
        print("  No audio files found.")
        sys.exit(0)

    # Run predictions
    results  = []
    flagged  = []
    print(f"  {'File':<40} {'Species':<35} {'Conf':>6}  {'Flag'}")
    print(f"  {'-'*40} {'-'*35} {'-'*6}  {'-'*4}")

    for path in files:
        res = predict_file(path, model, label_map, device, args.threshold)
        results.append(res)
        flag_str = " LOW" if res.get("flagged") else ""
        conf_str = f"{res.get('confidence', 0):.1%}" if "confidence" in res else "ERROR"
        sp_str   = res.get("species", "ERROR")
        print(f"  {res['file']:<40} {sp_str:<35} {conf_str:>6} {flag_str}")
        if res.get("flagged"):
            flagged.append(res["file"])

    # Summary
    classified = [r for r in results if r.get("species") not in ("ERROR",)]
    print(f"\n  Processed  : {len(results)}")
    print(f"  Classified : {len(classified)}")
    print(f"  Flagged    : {len(flagged)}  (confidence < {args.threshold:.0%})")

    if flagged:
        print(f"\n  Low-confidence files (review manually):")
        for f in flagged[:10]:
            print(f"    - {f}")

    # Species count
    from collections import Counter
    counts = Counter(r["species"] for r in classified)
    print(f"\n  Species breakdown:")
    for sp, cnt in counts.most_common():
        print(f"    {sp:<45} {cnt:>5}")

    # Save CSV
    if args.output:
        import csv
        with open(args.output, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["file", "species", "confidence", "flagged"])
            writer.writeheader()
            for r in results:
                writer.writerow({
                    "file":       r.get("file", ""),
                    "species":    r.get("species", "ERROR"),
                    "confidence": r.get("confidence", 0),
                    "flagged":    r.get("flagged", True),
                })
        print(f"\n  Results saved -> {args.output}")

    print("\n" + "=" * 65 + "\n")


if __name__ == "__main__":
    main()
