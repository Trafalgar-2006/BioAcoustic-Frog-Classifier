"""
download_dataset.py — Download Kaggle Anuran dataset + organise for Phase 1
Mohith Akshay Duggirala · 235819090 · MIT Bengaluru 2024-25

Dataset: mehmetbayin/anuran-sound-frogs-or-toads-dataset
Contains labelled frog/toad call recordings (.wav / .mp3)

This script:
  1. Downloads the dataset via kagglehub
  2. Copies all audio files into data/raw/ for Phase 1 processing
  3. Optionally copies pre-labelled files directly into data/processed/<species>/
     so Phase 2 CNN training can start immediately (bypassing Phase 1)

Usage:
  python download_dataset.py              # download + copy to raw only
  python download_dataset.py --direct     # copy labelled files to processed/ directly
"""

import os
import sys
import shutil

# ── Config ────────────────────────────────────────────────────────────────────
try:
    from config import RAW_AUDIO_DIR, PROCESSED_DIR
except ImportError:
    print("[ERROR] config.py not found — run from project root.")
    sys.exit(1)

KAGGLE_DATASET = "mehmetbayin/anuran-sound-frogs-or-toads-dataset"
AUDIO_EXTS     = {".wav", ".mp3", ".flac", ".ogg"}

DIRECT_MODE = "--direct" in sys.argv


def find_audio_files(root: str) -> list[tuple[str, str]]:
    """Walk root and return (full_path, parent_folder_name) for all audio files."""
    found = []
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            if os.path.splitext(fname)[1].lower() in AUDIO_EXTS:
                found.append((os.path.join(dirpath, fname), os.path.basename(dirpath)))
    return found


def main():
    print("\n" + "█" * 60)
    print("  Dataset Downloader — Anuran Frog/Toad Calls (Kaggle)")
    print("  Mohith Akshay · 235819090 · MIT Bengaluru")
    print("█" * 60 + "\n")

    # ── Step 1: Download via kagglehub ────────────────────────────────────────
    try:
        import kagglehub
    except ImportError:
        print("[ERROR] kagglehub not installed.")
        print("  Run:  C:\\frogenv\\Scripts\\pip.exe install kagglehub")
        sys.exit(1)

    print(f"Downloading: {KAGGLE_DATASET}")
    print("(Requires Kaggle API credentials — see https://www.kaggle.com/settings)\n")

    try:
        dataset_path = kagglehub.dataset_download(KAGGLE_DATASET)
        print(f"\nDataset downloaded to: {dataset_path}\n")
    except Exception as e:
        print(f"[ERROR] Download failed: {e}")
        print("\nManual alternative:")
        print(f"  1. Go to https://www.kaggle.com/datasets/{KAGGLE_DATASET}")
        print(f"  2. Download and extract ZIP")
        print(f"  3. Place audio files in: data/raw/")
        sys.exit(1)

    # ── Step 2: Find all audio files in downloaded dataset ────────────────────
    audio_files = find_audio_files(dataset_path)
    print(f"Found {len(audio_files)} audio file(s) in downloaded dataset.\n")

    if not audio_files:
        print("[WARNING] No audio files found in dataset path.")
        print(f"  Check: {dataset_path}")
        return

    # ── Step 3a: Copy all to data/raw/ (for Phase 1 pipeline) ────────────────
    os.makedirs(RAW_AUDIO_DIR, exist_ok=True)
    copied_raw = 0
    for fpath, folder_name in audio_files:
        dest = os.path.join(RAW_AUDIO_DIR, os.path.basename(fpath))
        # Avoid overwriting — rename with folder prefix if conflict
        if os.path.exists(dest):
            stem, ext = os.path.splitext(os.path.basename(fpath))
            dest = os.path.join(RAW_AUDIO_DIR, f"{folder_name}_{stem}{ext}")
        shutil.copy2(fpath, dest)
        copied_raw += 1

    print(f"  Copied {copied_raw} file(s) → data/raw/")

    # ── Step 3b: --direct mode: copy labelled files to data/processed/<species>/
    if DIRECT_MODE:
        print("\n  --direct mode: copying labelled files to data/processed/ …")
        copied_direct = 0
        skipped = 0
        for fpath, folder_name in audio_files:
            # Use parent folder name as species label
            # Skip generic folder names that are unlikely to be species labels
            skip_names = {"audio", "data", "dataset", "recordings",
                          "train", "test", "val", "sounds", "files"}
            if folder_name.lower() in skip_names:
                skipped += 1
                continue

            species_dir = os.path.join(PROCESSED_DIR, folder_name)
            os.makedirs(species_dir, exist_ok=True)

            # Convert to WAV name (Phase 2 expects .wav)
            stem = os.path.splitext(os.path.basename(fpath))[0]
            dest = os.path.join(species_dir, f"{stem}.wav")

            if not os.path.exists(dest):
                shutil.copy2(fpath, dest)
                copied_direct += 1

        print(f"  Copied {copied_direct} file(s) → data/processed/<species>/")
        if skipped:
            print(f"  Skipped {skipped} file(s) with generic folder names.")
        print("\n  You can now run Phase 2 directly (CNN training on Kaggle labels).")
        print("  Or run Phase 1 first to re-classify using the reference Excel DB.")

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("  Download complete!")
    print(f"  Raw audio → data/raw/  ({copied_raw} files)")
    if DIRECT_MODE:
        print(f"  Labelled  → data/processed/  ({copied_direct} files)")
    print("\n  Next steps:")
    print("    Phase 1:  run_phase1.bat          (frequency-based classification)")
    print("    Phase 2:  run_phase2_train.bat     (CNN training)")
    print("─" * 60 + "\n")


if __name__ == "__main__":
    main()
