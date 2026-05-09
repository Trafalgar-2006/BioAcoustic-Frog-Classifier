"""
phase1_preprocess.py  —  GPU-Accelerated Frog Call Preprocessing & Classification
Mohith Akshay Duggirala · 235819090 · MIT Bengaluru 2024-25

Pipeline (per file):
  A. Decode MP3 → waveform  (torchaudio, CPU — I/O bound)
  B. Spectral-subtraction noise reduction  (torch FFT on GPU)
  C. Butterworth bandpass filter            (torchaudio.functional on GPU)
  D. Peak frequency extraction              (torch FFT on GPU)
  E. Species classification via Excel range lookup  (pandas, CPU — trivial)
  F. Save denoised WAV  (soundfile, CPU)
  G. Save mel-spectrogram PNG  (matplotlib, CPU — optional, enabled by default)

Key improvements over v1:
  • GPU acceleration (STFT / filter / peak-freq) via torch + torchaudio
  • RESUME-SAFE: already-processed files are skipped automatically
  • Single-threaded (no multiprocessing) — avoids the freeze / hang
  • Matplotlib figure pool: figures are reused, not re-created, per file
  • Graceful CUDA fallback to CPU if GPU not available
  • Live progress bar + per-file status lines
  • Summary CSV written incrementally (even on crash the partial CSV is saved)
"""

import os
import sys
import warnings
import time
import json
import math

import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ── Torch imports (with helpful error message) ────────────────────────────────
try:
    import torch
    import torchaudio
    import torchaudio.functional as AF
except ImportError:
    print("\n[ERROR] PyTorch / torchaudio not found in this environment.")
    print("  Run:  pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121")
    sys.exit(1)

# ── Project config ─────────────────────────────────────────────────────────────
try:
    from config import (
        RAW_AUDIO_DIR, EXCEL_PATH, PROCESSED_DIR, SPECTROGRAM_DIR,
        SUMMARY_CSV, UNCLASSIFIED_DIR,
        NOISE_START_SEC, NOISE_END_SEC,
        LOW_FREQ_HZ, HIGH_FREQ_HZ, BUTTER_ORDER,
        COL_SPECIES, COL_LOW_FREQ, COL_HIGH_FREQ,
        SAMPLE_RATE,
    )
except ImportError:
    print("[ERROR] config.py not found — run from the project root directory.")
    sys.exit(1)

# ── Phase 1 — specific settings ───────────────────────────────────────────────
SAVE_SPECTROGRAMS = True   # set False to skip PNG generation and save ~40% time
BATCH_REPORT_EVERY = 50   # print a mini-summary every N files


# ==============================================================================
#  DEVICE SETUP
# ==============================================================================
def get_device():
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        name = torch.cuda.get_device_name(0)
        mem  = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"  GPU  : {name}  ({mem:.1f} GB VRAM)")
    else:
        dev = torch.device("cpu")
        print("  GPU  : NOT FOUND — running on CPU (slower)")
    return dev


# ==============================================================================
#  STEP A — Load audio (CPU / torchaudio decoder)
# ==============================================================================
def load_audio(path: str, target_sr: int, device: torch.device):
    """
    Load any audio file → mono float32 tensor on `device`.
    Returns (waveform, sample_rate).
    """
    wav, sr = torchaudio.load(path)          # (channels, samples)
    if wav.shape[0] > 1:                     # stereo → mono
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = AF.resample(wav, sr, target_sr)
    return wav.squeeze(0).to(device), target_sr   # (samples,)


# ==============================================================================
#  STEP B — Noise Reduction (GPU STFT)
# ==============================================================================
def noise_reduction_gpu(audio: torch.Tensor, sr: int,
                        t0: float, t1: float) -> torch.Tensor:
    """Spectral subtraction using torch.stft / istft on GPU."""
    n_fft    = 1024
    hop      = n_fft // 4
    win      = torch.hann_window(n_fft, device=audio.device)

    n0, n1 = int(t0 * sr), int(t1 * sr)
    if n1 - n0 < n_fft:          # noise window too short → skip
        return audio

    def _stft(x):
        return torch.stft(x, n_fft=n_fft, hop_length=hop,
                          window=win, return_complex=True)

    noise_spec   = _stft(audio[n0:n1])
    noise_prof   = noise_spec.abs().mean(dim=-1, keepdim=True)   # (freq, 1)
    audio_spec   = _stft(audio)
    magnitude    = torch.clamp(audio_spec.abs() - noise_prof, min=0.0)
    phase        = audio_spec / (audio_spec.abs() + 1e-9)
    clean_spec   = magnitude * phase

    return torch.istft(clean_spec, n_fft=n_fft, hop_length=hop,
                       window=win, length=len(audio))


# ==============================================================================
#  STEP C — Bandpass Filter (GPU — torchaudio biquad cascade)
# ==============================================================================
def bandpass_filter_gpu(audio: torch.Tensor, sr: int,
                        lo: float, hi: float, order: int = 4) -> torch.Tensor:
    """
    Approximate Butterworth bandpass using cascaded biquad sections.
    torchaudio.functional.bandpass_biquad does a 2nd-order section;
    we stack (order//2) passes for higher roll-off.
    """
    passes = max(1, order // 2)
    central_freq = (lo + hi) / 2.0
    Q = central_freq / (hi - lo + 1e-6)   # quality factor
    for _ in range(passes):
        audio = AF.bandpass_biquad(audio, sr, central_freq, Q)
    return audio


# ==============================================================================
#  STEP D — Peak Frequency Extraction (GPU FFT)
# ==============================================================================
def extract_peak_frequency_gpu(audio: torch.Tensor, sr: int,
                               max_freq_hz: float = 6000.0) -> float:
    """
    Return dominant frequency (Hz) via magnitude spectrum.
    Search is limited to [20 Hz, max_freq_hz] to avoid picking up
    high-frequency noise above the biologically relevant range.
    Reference DB species are all in 100-4860 Hz range.
    """
    n_fft    = 2048
    win      = torch.hann_window(n_fft, device=audio.device)
    pad      = (n_fft - len(audio) % n_fft) % n_fft
    padded   = torch.nn.functional.pad(audio, (0, pad))
    frames   = padded.unfold(0, n_fft, n_fft // 2)   # (frames, n_fft)
    mag      = (frames * win).abs().pow(2).mean(dim=0)

    freq_res = sr / n_fft
    # Zero out DC (bin 0) and restrict to max_freq_hz
    min_bin  = max(1, int(20.0 / freq_res))           # ignore DC / sub-20 Hz
    max_bin  = min(n_fft // 2, int(max_freq_hz / freq_res) + 1)
    search   = mag[min_bin:max_bin]
    peak_bin = int(search.argmax().item()) + min_bin
    return peak_bin * freq_res


# ==============================================================================
#  STEP E — Species Classification (CPU — pandas lookup, trivial cost)
# ==============================================================================
def classify_species(peak_freq: float, ref_df: pd.DataFrame,
                     tolerance: float = 0.15):
    """
    Classify species by peak frequency with optional tolerance.
    tolerance=0.15 means freq ranges are expanded by 15% on each side
    to handle slight calibration differences.
    """
    lo_adj = ref_df[COL_LOW_FREQ]  * (1 - tolerance)
    hi_adj = ref_df[COL_HIGH_FREQ] * (1 + tolerance)
    mask    = (lo_adj <= peak_freq) & (hi_adj >= peak_freq)
    matches = ref_df[mask]
    if matches.empty:
        return None, None, None
    if len(matches) > 1:
        mids     = (matches[COL_LOW_FREQ] + matches[COL_HIGH_FREQ]) / 2
        best_idx = (mids - peak_freq).abs().idxmin()
        matches  = matches.loc[[best_idx]]
    row = matches.iloc[0]
    return str(row[COL_SPECIES]), float(row[COL_LOW_FREQ]), float(row[COL_HIGH_FREQ])


# ==============================================================================
#  STEP F — Save WAV (CPU)
# ==============================================================================
def save_wav(audio_tensor: torch.Tensor, sr: int, path: str):
    """Convert GPU tensor → numpy → WAV file."""
    arr = audio_tensor.detach().cpu().numpy().astype(np.float32)
    # Clip to [-1, 1] to avoid soundfile clipping warnings
    arr = np.clip(arr, -1.0, 1.0)
    sf.write(path, arr, sr, subtype="PCM_16")


# ==============================================================================
#  STEP G — Save Spectrogram PNG (CPU matplotlib)
# ==============================================================================
_FIG = None   # global figure reuse — avoids 1,419 figure alloc/dealloc cycles
_AX  = None

def save_spectrogram(audio_tensor: torch.Tensor, sr: int,
                     title: str, save_path: str):
    """Mel-spectrogram PNG using reusable matplotlib figure."""
    global _FIG, _AX

    audio_np = audio_tensor.detach().cpu().numpy().astype(np.float32)

    import librosa, librosa.display
    mel  = librosa.feature.melspectrogram(y=audio_np, sr=sr, n_mels=128)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    if _FIG is None:
        _FIG, _AX = plt.subplots(figsize=(10, 4), dpi=80)
    else:
        _AX.clear()

    img = librosa.display.specshow(mel_db, sr=sr, x_axis="time",
                                   y_axis="mel", ax=_AX, cmap="magma")
    _FIG.colorbar(img, ax=_AX, format="%+2.0f dB")
    _AX.set_title(title, fontsize=10, fontweight="bold")
    _AX.set_xlabel("Time (s)")
    _AX.set_ylabel("Frequency (Hz)")
    _FIG.tight_layout()
    _FIG.savefig(save_path, bbox_inches="tight")
    # Clear colorbar artists so next call doesn't stack
    _FIG.clf()
    _AX = _FIG.add_subplot(111)


# ==============================================================================
#  LOAD REFERENCE EXCEL
# ==============================================================================
def load_reference_db(excel_path: str) -> pd.DataFrame:
    if not os.path.exists(excel_path):
        raise FileNotFoundError(
            f"Reference Excel not found: {excel_path}\n"
            "Expected: data/Frog calls_Reference parameters.xlsx"
        )
    df = pd.read_excel(excel_path)
    print(f"\n  Reference DB : {len(df)} entries")
    print(f"  Columns      : {df.columns.tolist()}")

    required = [COL_SPECIES, COL_LOW_FREQ, COL_HIGH_FREQ]
    missing  = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns in Excel: {missing}\nActual: {df.columns.tolist()}")

    df[COL_LOW_FREQ]  = pd.to_numeric(df[COL_LOW_FREQ],  errors="coerce")
    df[COL_HIGH_FREQ] = pd.to_numeric(df[COL_HIGH_FREQ], errors="coerce")
    return df.dropna(subset=[COL_LOW_FREQ, COL_HIGH_FREQ])


# ==============================================================================
#  ALREADY-DONE CHECK (resume support)
# ==============================================================================
def get_already_processed(processed_dir: str, unclassified_dir: str) -> set:
    """Return set of stems already present in processed/ or unclassified/."""
    done = set()
    for root, _, files in os.walk(processed_dir):
        for f in files:
            if f.lower().endswith(".wav"):
                done.add(os.path.splitext(f)[0])
    for f in os.listdir(unclassified_dir):
        if f.lower().endswith(".wav"):
            done.add(os.path.splitext(f)[0])
    return done


# ==============================================================================
#  PROCESS ONE FILE
# ==============================================================================
def process_file(file_name: str, ref_df: pd.DataFrame,
                 device: torch.device) -> dict:
    """
    Full pipeline for a single audio file.
    Returns a result dict.  On error, returns dict with 'status': 'error'.
    """
    file_path = os.path.join(RAW_AUDIO_DIR, file_name)
    stem      = os.path.splitext(file_name)[0]

    try:
        # A — Load
        audio, sr = load_audio(file_path, SAMPLE_RATE, device)
        if audio.numel() == 0:
            raise ValueError("Empty audio after loading.")

        duration_sec = round(audio.numel() / sr, 2)

        # B — Noise Reduction
        audio = noise_reduction_gpu(audio, sr, NOISE_START_SEC, NOISE_END_SEC)

        # C — Bandpass (clean signal before freq extraction)
        audio = bandpass_filter_gpu(audio, sr, LOW_FREQ_HZ, HIGH_FREQ_HZ, BUTTER_ORDER)

        # D — Peak Frequency (capped at 7000 Hz to cover all species incl. extended R.tuberohumorous)
        peak_freq = extract_peak_frequency_gpu(audio, sr, max_freq_hz=7000.0)

        # E — Classify
        species, lo, hi = classify_species(peak_freq, ref_df)

        # F — Save WAV
        out_dir = os.path.join(PROCESSED_DIR, species) if species else UNCLASSIFIED_DIR
        os.makedirs(out_dir, exist_ok=True)
        wav_path = os.path.join(out_dir, f"{stem}.wav")
        save_wav(audio, sr, wav_path)

        # G — Save Spectrogram (optional)
        spec_path = None
        if SAVE_SPECTROGRAMS:
            spec_dir = os.path.join(SPECTROGRAM_DIR, species or "unclassified")
            os.makedirs(spec_dir, exist_ok=True)
            spec_path = os.path.join(spec_dir, f"{stem}.png")
            title = (
                f"{species}  |  Peak: {peak_freq:.1f} Hz  |  Range: {lo:.0f}–{hi:.0f} Hz"
                if species
                else f"UNCLASSIFIED  |  Peak: {peak_freq:.1f} Hz"
            )
            save_spectrogram(audio, sr, title, spec_path)

        return {
            "file_name":    file_name,
            "species":      species or "Unclassified",
            "peak_freq_hz": round(peak_freq, 2),
            "low_freq_hz":  round(lo, 2)  if lo  else None,
            "high_freq_hz": round(hi, 2)  if hi  else None,
            "sample_rate":  sr,
            "duration_sec": duration_sec,
            "status":       "classified" if species else "unclassified",
            "wav_path":     os.path.relpath(wav_path),
            "spec_path":    os.path.relpath(spec_path) if spec_path else None,
            "error":        None,
        }

    except Exception as exc:
        return {
            "file_name": file_name,
            "status":    "error",
            "species":   None,
            "error":     str(exc),
        }


# ==============================================================================
#  MAIN
# ==============================================================================
def run_phase1():
    print("\n" + "=" * 65)
    print("  PHASE 1 — GPU-Accelerated BioAcoustic Preprocessing")
    print("  Mohith Akshay · 235819090 · MIT Bengaluru")
    print("=" * 65)

    # ── Device ────────────────────────────────────────────────────────────────
    device = get_device()

    if device.type == "cuda":
        # Warm-up CUDA context (avoids 1–2s lag on first real operation)
        _ = torch.zeros(1, device=device)
        torch.cuda.synchronize()
        print(f"  CUDA warm-up done. Ready.\n")

    # ── Reference data ────────────────────────────────────────────────────────
    ref_df = load_reference_db(EXCEL_PATH)

    # ── Discover audio files ──────────────────────────────────────────────────
    AUDIO_EXTS = (".mp3", ".wav", ".flac", ".ogg", ".m4a")
    all_files = sorted([
        f for f in os.listdir(RAW_AUDIO_DIR)
        if f.lower().endswith(AUDIO_EXTS)
    ])

    if not all_files:
        print(f"\n[WARNING] No audio files found in: {RAW_AUDIO_DIR}")
        return

    # ── Resume: skip already-processed ───────────────────────────────────────
    done_stems  = get_already_processed(PROCESSED_DIR, UNCLASSIFIED_DIR)
    todo_files  = [f for f in all_files
                   if os.path.splitext(f)[0] not in done_stems]
    skipped_cnt = len(all_files) - len(todo_files)

    print(f"\n  Total files  : {len(all_files)}")
    print(f"  Already done : {skipped_cnt}  (skipped — resume mode)")
    print(f"  To process   : {len(todo_files)}")
    print(f"  Spectrograms : {'ON' if SAVE_SPECTROGRAMS else 'OFF (faster)'}")
    print()

    if not todo_files:
        print("  ✅ All files already processed. Nothing to do!\n")
        # Still rebuild CSV from existing processed files if needed
        _rebuild_csv_if_missing()
        return

    # ── Process files ─────────────────────────────────────────────────────────
    results, errors = [], []
    t_start = time.time()

    # Partial CSV — written incrementally so a crash doesn't lose everything
    partial_csv = SUMMARY_CSV.replace(".csv", "_partial.csv")

    os.makedirs(os.path.dirname(SUMMARY_CSV), exist_ok=True)

    with tqdm(todo_files, desc="Phase 1", unit="file",
              colour="green", dynamic_ncols=True) as pbar:
        for idx, file_name in enumerate(pbar, 1):
            t0 = time.time()
            res = process_file(file_name, ref_df, device)
            elapsed = time.time() - t0

            if res.get("error"):
                errors.append(res)
                pbar.write(f"  ERR  {file_name:<35}  {res['error'][:60]}")
            else:
                results.append(res)
                sp  = res["species"]
                tag = "OK" if sp != "Unclassified" else "??"
                pbar.write(
                    f"  {tag} {sp:<40}  {res['peak_freq_hz']:>7.1f} Hz"
                    f"  [{elapsed:.2f}s]"
                )

            # Checkpoint CSV every 50 files
            if idx % BATCH_REPORT_EVERY == 0 and results:
                pd.DataFrame(results + errors).to_csv(partial_csv, index=False)

            # GPU memory cleanup every 100 files
            if device.type == "cuda" and idx % 100 == 0:
                torch.cuda.empty_cache()

    # ── Final CSV ──────────────────────────────────────────────────────────────
    all_results = results + errors
    if all_results:
        pd.DataFrame(all_results).to_csv(SUMMARY_CSV, index=False)
        # Remove partial checkpoint
        if os.path.exists(partial_csv):
            os.remove(partial_csv)
        print(f"\n  Summary CSV  -> {SUMMARY_CSV}")

    # ── Stats ──────────────────────────────────────────────────────────────────
    total_time  = time.time() - t_start
    classified   = sum(1 for r in results if r["status"] == "classified")
    unclassified = sum(1 for r in results if r["status"] == "unclassified")

    print("\n" + "-" * 65)
    print("  PHASE 1 COMPLETE")
    print(f"  Processed    : {len(todo_files)}  files in {total_time:.1f}s"
          f"  ({total_time/max(len(todo_files),1):.2f}s/file avg)")
    print(f"  Classified   : {classified}")
    print(f"  Unclassified : {unclassified}")
    print(f"  Errors       : {len(errors)}")
    if skipped_cnt:
        print(f"  Skipped      : {skipped_cnt}  (already done)")
    print("-" * 65)

    if results:
        print("\n  Species breakdown:")
        for sp, cnt in pd.DataFrame(results).groupby("species").size().items():
            print(f"    {sp:<45}  {cnt:>4} file(s)")

    if errors:
        print(f"\n  Failed files ({len(errors)}):")
        for e in errors[:10]:
            print(f"    X {e['file_name']}: {e['error']}")
        if len(errors) > 10:
            print(f"    ... and {len(errors)-10} more (see {SUMMARY_CSV})")

    print()


def _rebuild_csv_if_missing():
    """If summary CSV is missing but processed files exist, note it."""
    if not os.path.exists(SUMMARY_CSV):
        print("  [INFO] Summary CSV not found — run with fresh files or check outputs/")


# ==============================================================================
if __name__ == "__main__":
    run_phase1()
