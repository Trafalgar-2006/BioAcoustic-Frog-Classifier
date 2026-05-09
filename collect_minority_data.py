"""
collect_minority_data.py -- iNaturalist Sound Collector for Minority Species
Mohith Akshay Duggirala - 235819090 - MIT Bengaluru 2024-25

Downloads frog call recordings from iNaturalist API (free, no auth needed)
for the underrepresented species, processes them via GPU, and saves them
directly into data/processed/<species>/ for Phase 2 training.

Usage:
  python collect_minority_data.py              # download + process all
  python collect_minority_data.py --dry-run    # preview only
"""

import os
import sys
import json
import time
import warnings
import urllib.request
import urllib.parse
warnings.filterwarnings("ignore")

import numpy as np
import soundfile as sf

try:
    import torch
    import torchaudio
    import torchaudio.functional as AF
except ImportError:
    print("[ERROR] PyTorch/torchaudio not found.")
    sys.exit(1)

try:
    from config import (PROCESSED_DIR, SAMPLE_RATE,
                        NOISE_START_SEC, NOISE_END_SEC,
                        LOW_FREQ_HZ, HIGH_FREQ_HZ, BUTTER_ORDER)
except ImportError:
    print("[ERROR] config.py not found.")
    sys.exit(1)

DRY_RUN = "--dry-run" in sys.argv

# ==============================================================================
#  TARGET SPECIES  (folder name -> iNaturalist taxon search name)
# ==============================================================================
MINORITY_SPECIES = {
    "Microhyla ornata":            "Microhyla ornata",
    "Microhyla sholigari":         "Microhyla sholigari",
    "Pseudophyllatus waynadensis": "Pseudophyllatus waynadensis",
    "Indosylvirana indica":        "Indosylvirana indica",
    "Minervarya agricola":         "Minervarya agricola",
    "Raorchestes glandulosus":     "Raorchestes glandulosus",
    "Clinotarsus curtipes":        "Clinotarsus curtipes",
    "Euphlyctis cyanophlyctis":    "Euphlyctis cyanophlyctis",
    "Polypedates pseudocruciger":  "Polypedates pseudocruciger",
    "Rhacophorus malabaricus":     "Rhacophorus malabaricus",
}

TARGET_PER_SPECIES = 60
INATURALIST_API    = "https://api.inaturalist.org/v1"
TEMP_DIR           = os.path.join("data", "_inat_temp")
HEADERS            = {
    "User-Agent": "FrogBioAcousticClassifier/1.0 (student research; MIT Bengaluru)",
    "Accept":     "application/json",
}


# ==============================================================================
#  iNATURALIST API HELPERS
# ==============================================================================
def get_taxon_id(species_name: str) -> int | None:
    """Look up iNaturalist taxon ID for a species name."""
    query = urllib.parse.quote(species_name)
    url   = f"{INATURALIST_API}/taxa?q={query}&rank=species&per_page=5"
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=12) as r:
            data = json.loads(r.read().decode())
        for result in data.get("results", []):
            name = result.get("name", "")
            if name.lower() == species_name.lower():
                return result["id"]
            # Fuzzy: accept if close
            if species_name.lower().split()[0] in name.lower():
                return result["id"]
    except Exception as e:
        print(f"      [TAXON ERROR] {e}")
    return None


def get_sound_observations(taxon_id: int, max_count: int = 100) -> list:
    """
    Fetch research-grade observations with sounds for a taxon.
    Returns list of sound file URLs.
    """
    sound_urls = []
    page       = 1
    per_page   = 200

    while len(sound_urls) < max_count:
        params = urllib.parse.urlencode({
            "taxon_id":     taxon_id,
            "sounds":       "true",
            "quality_grade":"research",
            "per_page":     per_page,
            "page":         page,
            "order_by":     "id",
            "order":        "desc",
        })
        url = f"{INATURALIST_API}/observations?{params}"
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=15) as r:
                data = json.loads(r.read().decode())
        except Exception as e:
            print(f"      [OBS ERROR] {e}")
            break

        results = data.get("results", [])
        if not results:
            break

        for obs in results:
            for sound in obs.get("sounds", []):
                file_url = sound.get("file_url") or sound.get("file")
                if file_url and len(sound_urls) < max_count:
                    sound_urls.append({
                        "url":    file_url,
                        "obs_id": obs.get("id", "?"),
                        "ext":    sound.get("file_content_type", "audio/mpeg")
                    })

        total = data.get("total_results", 0)
        if page * per_page >= total:
            break
        page += 1
        time.sleep(0.5)

    return sound_urls


# ==============================================================================
#  AUDIO PROCESSING (GPU)
# ==============================================================================
def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def process_and_save(src_path: str, out_path: str, device: torch.device) -> bool:
    """Load, resample, denoise, bandpass, save WAV. Returns True on success."""
    try:
        wav, sr = torchaudio.load(src_path)
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != SAMPLE_RATE:
            wav = AF.resample(wav, sr, SAMPLE_RATE)
        audio = wav.squeeze(0).to(device)

        if audio.numel() < SAMPLE_RATE // 2:   # skip clips < 0.5s
            return False

        # Spectral subtraction noise reduction
        n_fft = 1024
        hop   = n_fft // 4
        win   = torch.hann_window(n_fft, device=device)
        n0 = int(NOISE_START_SEC * SAMPLE_RATE)
        n1 = int(NOISE_END_SEC   * SAMPLE_RATE)
        if n1 - n0 >= n_fft and len(audio) > n1:
            def _stft(x):
                return torch.stft(x, n_fft=n_fft, hop_length=hop,
                                  window=win, return_complex=True)
            ns   = _stft(audio[n0:n1])
            prof = ns.abs().mean(dim=-1, keepdim=True)
            spec = _stft(audio)
            mag  = torch.clamp(spec.abs() - prof, min=0.0)
            ph   = spec / (spec.abs() + 1e-9)
            audio = torch.istft(mag * ph, n_fft=n_fft, hop_length=hop,
                                window=win, length=len(audio))

        # Bandpass filter
        passes  = max(1, BUTTER_ORDER // 2)
        central = (LOW_FREQ_HZ + HIGH_FREQ_HZ) / 2.0
        Q       = central / (HIGH_FREQ_HZ - LOW_FREQ_HZ + 1e-6)
        for _ in range(passes):
            audio = AF.bandpass_biquad(audio, SAMPLE_RATE, central, Q)

        arr = audio.detach().cpu().numpy().astype(np.float32)
        arr = np.clip(arr, -1.0, 1.0)
        sf.write(out_path, arr, SAMPLE_RATE, subtype="PCM_16")
        return True

    except Exception as e:
        if os.path.exists(out_path):
            os.remove(out_path)
        return False


def download_file(url: str, dest: str) -> bool:
    """Download a file. Returns True if successful and > 5KB."""
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=30) as r:
            with open(dest, "wb") as f:
                f.write(r.read())
        return os.path.getsize(dest) > 5000
    except Exception as e:
        if os.path.exists(dest):
            os.remove(dest)
        return False


# ==============================================================================
#  MAIN
# ==============================================================================
def run():
    print("\n" + "=" * 65)
    print("  iNaturalist Sound Collector -- Minority Frog Species")
    print("  Mohith Akshay - 235819090 - MIT Bengaluru")
    print("=" * 65)

    if DRY_RUN:
        print("  [DRY RUN - no files downloaded]\n")

    device = get_device()
    print(f"  Device : {device}" +
          (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    os.makedirs(TEMP_DIR, exist_ok=True)
    grand_downloaded = 0
    summary = {}

    for sp_folder, inat_name in MINORITY_SPECIES.items():
        sp_dir   = os.path.join(PROCESSED_DIR, sp_folder)
        os.makedirs(sp_dir, exist_ok=True)
        existing = [f for f in os.listdir(sp_dir) if f.lower().endswith(".wav")]
        needed   = max(0, TARGET_PER_SPECIES - len(existing))

        print(f"\n  [{sp_folder}]")
        print(f"    Existing: {len(existing)} | Target: {TARGET_PER_SPECIES} | Need: {needed}")

        if needed == 0:
            print("    Already at target - skipping.")
            summary[sp_folder] = len(existing)
            continue

        if DRY_RUN:
            print(f"    Would query iNaturalist for taxon '{inat_name}'")
            continue

        # Look up taxon ID
        print(f"    Looking up taxon ID for '{inat_name}' ...", end=" ", flush=True)
        taxon_id = get_taxon_id(inat_name)
        if not taxon_id:
            print("NOT FOUND on iNaturalist")
            summary[sp_folder] = len(existing)
            continue
        print(f"taxon_id={taxon_id}")

        # Fetch sound URLs
        print(f"    Fetching sound observations ...", end=" ", flush=True)
        sounds = get_sound_observations(taxon_id, max_count=needed + 20)
        print(f"{len(sounds)} sounds found")

        if not sounds:
            print("    No sounds found on iNaturalist.")
            summary[sp_folder] = len(existing)
            continue

        downloaded = 0
        for i, sound in enumerate(sounds):
            if downloaded >= needed:
                break

            url    = sound["url"]
            obs_id = sound["obs_id"]
            ext    = ".mp3" if "mpeg" in sound["ext"] else ".ogg"
            stem   = f"inat_{obs_id}_{i}"
            tmp    = os.path.join(TEMP_DIR, stem + ext)
            out    = os.path.join(sp_dir, stem + ".wav")

            if os.path.exists(out):
                downloaded += 1
                continue

            print(f"    [{downloaded+1}/{needed}] obs={obs_id} ...", end=" ", flush=True)
            if not download_file(url, tmp):
                print("DL FAIL")
                continue

            ok = process_and_save(tmp, out, device)
            if os.path.exists(tmp):
                os.remove(tmp)

            if ok:
                downloaded += 1
                print("OK")
            else:
                print("PROCESS FAIL")

            time.sleep(0.3)

        final = len([f for f in os.listdir(sp_dir) if f.lower().endswith(".wav")])
        summary[sp_folder] = final
        grand_downloaded += downloaded
        print(f"    Done: {final} total WAVs in processed/{sp_folder}/")

    # Cleanup
    if os.path.exists(TEMP_DIR):
        try:
            if not os.listdir(TEMP_DIR):
                os.rmdir(TEMP_DIR)
        except Exception:
            pass

    # Summary
    print("\n" + "=" * 65)
    print("  COLLECTION COMPLETE")
    print("=" * 65)
    print(f"\n  {'Species':<45} {'Files':>6}  Status")
    print(f"  {'-'*45} {'-'*6}  {'-'*15}")
    for sp, cnt in summary.items():
        status = "OK" if cnt >= TARGET_PER_SPECIES else f"need {TARGET_PER_SPECIES - cnt} more"
        print(f"  {sp:<45} {cnt:>6}  {status}")
    print(f"\n  Total new files: {grand_downloaded}")
    print("\n  Next: python phase2_train.py")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    run()
