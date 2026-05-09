import os
import pandas as pd
import librosa
import numpy as np
import scipy.signal
import soundfile as sf
import matplotlib.pyplot as plt
import librosa.display
import shutil

# Define paths to your files
input_folder_path = '/content/mydrive/MyDrive/FrogCallClassification/Coorg'  # Folder containing MP3 files
excel_file_path = '/content/mydrive/MyDrive/FrogCallClassification/Frog calls_Reference parameters.xlsx'
output_base_path = '/content/drive/MyDrive/Processed_Audio/'  # Base path for output folders

# Ensure the output base path exists
os.makedirs(output_base_path, exist_ok=True)

# Noise reduction function
def noise_reduction(audio, sr, noise_start_time, noise_end_time):
    noise_start = int(noise_start_time * sr)
    noise_end = int(noise_end_time * sr)
    noise_sample = audio[noise_start:noise_end]
    noise_profile = np.mean(librosa.stft(noise_sample), axis=1)
    audio_stft = librosa.stft(audio)
    audio_stft_denoised = audio_stft - noise_profile[:, np.newaxis]
    audio_denoised = librosa.istft(audio_stft_denoised)
    return audio_denoised

# Bandpass filter function
def bandpass_filter(audio, sr, low_freq, high_freq):
    nyquist = 0.5 * sr
    low = low_freq / nyquist
    high = high_freq / nyquist
    b, a = scipy.signal.butter(1, [low, high], btype='band')
    audio_filtered = scipy.signal.lfilter(b, a, audio)
    return audio_filtered

# Process audio function
def process_audio(input_file, noise_start_time, noise_end_time, low_freq, high_freq):
    audio, sr = librosa.load(input_file, sr=None)
    audio_denoised = noise_reduction(audio, sr, noise_start_time, noise_end_time)
    audio_filtered = bandpass_filter(audio_denoised, sr, low_freq, high_freq)

    # Extract peak frequency from the audio
    stft = np.abs(librosa.stft(audio_filtered))
    peak_freq = np.mean(librosa.fft_frequencies(sr=sr)[np.argmax(np.max(stft, axis=1))])

    return audio_filtered, sr, peak_freq

# Load Excel data
def load_excel_data(excel_file_path):
    df = pd.read_excel(excel_file_path)
    return df

# Plot spectrogram
def plot_spectrogram(audio, sr, title):
    plt.figure(figsize=(10, 4))
    D = librosa.amplitude_to_db(np.abs(librosa.stft(audio)), ref=np.max)
    librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='log')
    plt.colorbar(format='%+2.0f dB')
    plt.title(title)
    plt.tight_layout()
    plt.show()

# Initialize parameters
noise_start_time = 0  # Start time of noise sample in seconds
noise_end_time = 1  # End time of noise sample in seconds
low_freq = 500  # Low frequency cutoff for bandpass filter
high_freq = 4000  # High frequency cutoff for bandpass filter

# Load the Excel file
df = load_excel_data(excel_file_path)

# Print the column names to ensure they match
print("Excel columns:", df.columns.tolist())

# Dictionary to track the processed files
processed_files = []

# Process each MP3 file in the input folder
for file_name in os.listdir(input_folder_path):
    if file_name.endswith('.mp3'):
        audio_file_path = os.path.join(input_folder_path, file_name)
        print(f"Processing file: {file_name}")

        # Process the audio file
        processed_audio, sr, peak_frequency = process_audio(audio_file_path, noise_start_time, noise_end_time, low_freq, high_freq)

        # Find the species that matches the frequency range
        try:
            species_row = df.loc[(df['Low Freq (Hz)'] <= peak_frequency) & (df['High Freq (Hz)'] >= peak_frequency)]

            if not species_row.empty:
                species_name = species_row['Speceis'].values[0]
                frequency_range = (species_row['Low Freq (Hz)'].values[0], species_row['High Freq (Hz)'].values[0])
                print(f"Species name: {species_name}")
                print(f"Frequency range: {frequency_range}")
                print(f"Peak Frequency of Interest: {peak_frequency}")

                # Plot processed audio spectrogram
                plot_spectrogram(processed_audio, sr, f'{species_name} - {os.path.splitext(file_name)[0]} - Processed Audio Spectrogram')

                # Save the processed audio file to the species-specific folder
                species_folder = os.path.join(output_base_path, species_name)
                os.makedirs(species_folder, exist_ok=True)
                output_file_path = os.path.join(species_folder, f"{os.path.splitext(file_name)[0]}.wav")
                sf.write(output_file_path, processed_audio, sr)

                # Add to the list of processed files
                processed_files.append({
                    'file_name': file_name,
                    'species_name': species_name,
                    'peak_frequency': peak_frequency,
                    'output_file_path': output_file_path
                })
            else:
                print(f"No species found for peak frequency {peak_frequency} in file {file_name}")
        except KeyError as e:
            print(f"KeyError: {e}. Check the column names in your Excel file.")

# Display the species names with their frequencies identified in the MP3 files
for file_info in processed_files:
    print(f"File Name: {file_info['file_name']}")
    print(f"Species Name: {file_info['species_name']}")
    print(f"Peak Frequency: {file_info['peak_frequency']}")
    print(f"Output File Path: {file_info['output_file_path']}")

# Inform about the total number of files processed
print(f"Total files processed: {len(processed_files)}")