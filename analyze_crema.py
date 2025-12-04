# import os
# import glob
# import torch
# import numpy as np
# import librosa
# import parselmouth
# import matplotlib.pyplot as plt
# from tqdm import tqdm
# from sklearn.ensemble import RandomForestRegressor
# from sklearn.metrics import mean_absolute_error
# from sklearn.model_selection import train_test_split
# from transformers import WhisperModel, WhisperProcessor

# # --- 1. CONFIGURATION ---
# # Path to your CREMA-D audio files
# CREMA_D_ROOT = "/ssd_scratch/cvit/saket3/AudioWAV" 

# # Hyperparameters from WHISTRESS Paper (Section 4.1)
# SAMPLE_RATE = 16000
# WHISPER_FRAME_STRIDE = 0.02  # 20ms
# POOLING_WINDOW_MS = 0.3      # 300ms
# POOLING_FRAMES = int(POOLING_WINDOW_MS / WHISPER_FRAME_STRIDE) # 15 frames
# MODEL_NAME = "openai/whisper-small.en"

# # --- 2. MODEL SETUP ---
# device = "cuda" if torch.cuda.is_available() else "cpu"
# print(f"Loading Whisper model on {device}...")
# model = WhisperModel.from_pretrained(MODEL_NAME).eval().to(device)
# processor = WhisperProcessor.from_pretrained(MODEL_NAME)

# # --- 3. HELPER FUNCTIONS ---

# def get_cremad_files(root_dir):
#     """
#     Finds all .wav files in the CREMA-D directory.
#     """
#     files = glob.glob(os.path.join(root_dir, "*.wav"))
#     if len(files) == 0:
#         # Try recursive search if files are in subfolders
#         files = glob.glob(os.path.join(root_dir, "**", "*.wav"), recursive=True)
    
#     print(f"Found {len(files)} audio files in {root_dir}")
#     return files

# def extract_aligned_prosody(audio_path):
#     """
#     Extracts Pitch (F0) and Energy (RMS) with 20ms stride to match Whisper frames.
#     """
#     try:
#         y, sr = librosa.load(audio_path, sr=SAMPLE_RATE)
        
#         # --- A. Pitch (F0) via Parselmouth (Praat) ---
#         snd = parselmouth.Sound(y, sampling_frequency=sr)
#         # pitch_floor=75, pitch_ceiling=600 is standard for human speech
#         pitch_obj = snd.to_pitch(time_step=WHISPER_FRAME_STRIDE, pitch_floor=75.0, pitch_ceiling=600.0)
#         pitch_values = pitch_obj.selected_array['frequency']
        
#         # --- B. Energy (RMS) via Librosa ---
#         # Window: 75ms (0.075), Hop: 20ms (0.02)
#         frame_length = int(0.075 * sr)
#         hop_length = int(WHISPER_FRAME_STRIDE * sr)
#         rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length, center=True)[0]
        
#         # Truncate to match lengths (sometimes off by 1 frame)
#         min_len = min(len(pitch_values), len(rms))
#         return pitch_values[:min_len], rms[:min_len], y
        
#     except Exception as e:
#         print(f"Error reading {audio_path}: {e}")
#         return None, None, None

# def process_file(audio_path):
#     """
#     Runs one audio file through Whisper and aligns/pools the features.
#     """
#     # 1. Get Raw Prosody
#     raw_pitch, raw_energy, y = extract_aligned_prosody(audio_path)
#     if raw_pitch is None: return None
    
#     # 2. Get Whisper Embeddings
#     inputs = processor(y, sampling_rate=SAMPLE_RATE, return_tensors="pt")
#     input_features = inputs.input_features.to(device)
    
#     with torch.no_grad():
#         outputs = model.encoder(input_features, output_hidden_states=True)
#         # outputs.hidden_states is a tuple of 13 tensors (Input Embeds + 12 layers)
    
#     # 3. Calculate Valid Length
#     # Whisper pads to 30s (1500 frames). We must stop at the actual audio end.
#     duration = librosa.get_duration(y=y, sr=SAMPLE_RATE)
#     n_valid_frames = int(duration / WHISPER_FRAME_STRIDE)
#     limit = min(n_valid_frames, 1500, len(raw_pitch))
    
#     # 4. Pooling Loop (300ms windows)
#     file_data = {
#         'embeddings': {i: [] for i in range(13)}, # 0-12 Layers
#         'pitch': [],
#         'energy': []
#     }
    
#     for i in range(0, limit, POOLING_FRAMES):
#         end = i + POOLING_FRAMES
#         if end > limit: break # Drop incomplete last chunk
        
#         # Pool Targets
#         chunk_pitch = raw_pitch[i:end]
#         # Max pooling for Pitch (Paper Sec 4.1)
#         # Note: We handle unvoiced (0) by taking max, which prefers voiced parts.
#         file_data['pitch'].append(np.max(chunk_pitch))
        
#         # Mean pooling for Energy (Paper Sec 4.1)
#         file_data['energy'].append(np.mean(raw_energy[i:end]))
        
#         # Pool Embeddings
#         # Mean pooling for Embeddings (Paper Sec 4.1)
#         for layer_idx, layer_tensor in enumerate(outputs.hidden_states):
#             # layer_tensor: [1, 1500, 768] -> chunk: [1, 15, 768]
#             chunk_emb = layer_tensor[0, i:end, :] 
#             mean_emb = chunk_emb.mean(dim=0).cpu().numpy()
#             file_data['embeddings'][layer_idx].append(mean_emb)
            
#     return file_data

# # --- 4. MAIN EXECUTION ---

# def main():
#     files = get_cremad_files(CREMA_D_ROOT)
    
#     # Storage for aggregated dataset
#     X_all_layers = {i: [] for i in range(13)}
#     y_pitch_all = []
#     y_energy_all = []
    
#     print("Processing audio files and extracting features...")
#     valid_chunks = 0
    
#     for f in tqdm(files):
#         data = process_file(f)
#         if data:
#             if len(data['pitch']) > 0:
#                 y_pitch_all.extend(data['pitch'])
#                 y_energy_all.extend(data['energy'])
                
#                 for layer_idx in range(13):
#                     X_all_layers[layer_idx].extend(data['embeddings'][layer_idx])
                
#                 valid_chunks += len(data['pitch'])

#     print(f"Total extracted 300ms chunks: {valid_chunks}")
    
#     if valid_chunks == 0:
#         print("No valid chunks found. Check your paths/audio.")
#         return

#     # --- 5. NORMALIZATION (CRITICAL FIX) ---
#     print("\nNormalizing Targets (Min-Max Scaling)...")
    
#     y_p_array = np.array(y_pitch_all)
#     y_e_array = np.array(y_energy_all)
    
#     # Calculate global min/max
#     p_min, p_max = y_p_array.min(), y_p_array.max()
#     e_min, e_max = y_e_array.min(), y_e_array.max()
    
#     print(f"Pitch Range: {p_min:.2f} - {p_max:.2f} Hz")
#     print(f"Energy Range: {e_min:.4f} - {e_max:.4f}")
    
#     # Normalize to [0, 1]
#     y_p_norm = (y_p_array - p_min) / (p_max - p_min)
#     y_e_norm = (y_e_array - e_min) / (e_max - e_min)

#     # --- 6. RANDOM FOREST PROBING ---
#     print("\nTraining Random Forests per layer...")
    
#     pitch_mae_results = []
#     energy_mae_results = []
    
#     # Create consistent train/test split indices
#     indices = np.arange(len(y_p_norm))
#     train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=42)
    
#     # Loop over layers 0 to 12
#     for layer_idx in range(13):
#         X = np.array(X_all_layers[layer_idx])
#         X_train, X_test = X[train_idx], X[test_idx]
        
#         # --- A. Predict Normalized PITCH ---
#         rf_pitch = RandomForestRegressor(n_estimators=50, max_depth=10, n_jobs=-1, random_state=42)
#         rf_pitch.fit(X_train, y_p_norm[train_idx])
#         p_preds = rf_pitch.predict(X_test)
        
#         # Calculate MAE percentage (on normalized data)
#         p_mae_percent = mean_absolute_error(y_p_norm[test_idx], p_preds) * 100
#         pitch_mae_results.append(p_mae_percent)
        
#         # --- B. Predict Normalized ENERGY ---
#         rf_energy = RandomForestRegressor(n_estimators=50, max_depth=10, n_jobs=-1, random_state=42)
#         rf_energy.fit(X_train, y_e_norm[train_idx])
#         e_preds = rf_energy.predict(X_test)
        
#         e_mae_percent = mean_absolute_error(y_e_norm[test_idx], e_preds) * 100
#         energy_mae_results.append(e_mae_percent)
        
#         print(f"Layer {layer_idx:02d} | Pitch MAE: {p_mae_percent:.2f}% | Energy MAE: {e_mae_percent:.2f}%")

#     # --- 7. PLOTTING ---
#     plt.figure(figsize=(10, 6))
#     layers = range(13)
    
#     plt.plot(layers, pitch_mae_results, marker='o', label='Pitch (F0) MAE%', linewidth=2)
#     plt.plot(layers, energy_mae_results, marker='s', label='Energy (RMS) MAE%', linewidth=2)
    
#     plt.title(f"Prosodic Information by Layer (CREMA-D, {valid_chunks} samples)")
#     plt.xlabel("Whisper Encoder Layer (0-12)")
#     plt.ylabel("Mean Absolute Error % (Lower is Better)")
#     plt.legend()
#     plt.grid(True, alpha=0.3)
#     plt.xticks(layers)
    
#     save_path = "cremad_layer_analysis_fixed.png"
#     plt.savefig(save_path)
#     print(f"\nPlot saved to {save_path}")
#     print("Done!")

# if __name__ == "__main__":
#     main()

import os
import glob
import torch
import numpy as np
import librosa
import parselmouth
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from transformers import WhisperModel, WhisperProcessor

# --- 1. CONFIGURATION ---
CREMA_D_ROOT = "/ssd_scratch/cvit/saket3/AudioWAV" 

# Hyperparameters from WHISTRESS Paper (Section 4.1)
SAMPLE_RATE = 16000
WHISPER_FRAME_STRIDE = 0.02  # 20ms
POOLING_WINDOW_MS = 0.3      # 300ms
POOLING_FRAMES = int(POOLING_WINDOW_MS / WHISPER_FRAME_STRIDE) # 15 frames
MODEL_NAME = "openai/whisper-small.en"

# --- 2. MODEL SETUP ---
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading Whisper model on {device}...")
model = WhisperModel.from_pretrained(MODEL_NAME).eval().to(device)
processor = WhisperProcessor.from_pretrained(MODEL_NAME)

# --- 3. HELPER FUNCTIONS ---

def get_cremad_files(root_dir):
    """
    Filters for High Intensity (_HI) files only.
    Structure: Speaker_Sentence_Emotion_Intensity.wav
    Example: 1001_IEO_FEA_HI.wav
    """
    # Grab all wav files first
    all_files = glob.glob(os.path.join(root_dir, "*.wav"))
    
    # 1. Must end in _HI.wav (High Intensity)
    # 2. Must NOT contain _NEU_ (Neutral) - just to be safe
    target_files = []
    
    for f in all_files:
        if f.endswith("_HI.wav") and "_NEU_" not in f:
            target_files.append(f)
            
    print(f"Total files scanned: {len(all_files)}")
    print(f"Selected 'High Intensity' emotional files: {len(target_files)}")
    return target_files

def extract_aligned_prosody(audio_path):
    """
    Extracts Pitch (F0) and Energy (dB) with 20ms stride.
    """
    try:
        y, sr = librosa.load(audio_path, sr=SAMPLE_RATE)
        
        # --- A. Pitch (F0) via Parselmouth (Praat) ---
        snd = parselmouth.Sound(y, sampling_frequency=sr)
        # pitch_floor=75, pitch_ceiling=600 is standard for human speech
        pitch_obj = snd.to_pitch(time_step=WHISPER_FRAME_STRIDE, pitch_floor=75.0, pitch_ceiling=600.0)
        pitch_values = pitch_obj.selected_array['frequency']
        
        # --- B. Energy (RMS -> dB) ---
        # Window: 75ms (0.075), Hop: 20ms (0.02)
        frame_length = int(0.075 * sr)
        hop_length = int(WHISPER_FRAME_STRIDE * sr)
        rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length, center=True)[0]
        
        # Convert to dB (Log Scale) - Critical for correct MAE analysis
        # Add epsilon to avoid log(0)
        rms_db = librosa.amplitude_to_db(rms, ref=np.max) 
        
        # Truncate to match lengths
        min_len = min(len(pitch_values), len(rms_db))
        return pitch_values[:min_len], rms_db[:min_len], y
        
    except Exception as e:
        print(f"Error reading {audio_path}: {e}")
        return None, None, None

def process_file(audio_path):
    """
    Runs one audio file through Whisper and aligns/pools the features.
    """
    # 1. Get Raw Prosody
    raw_pitch, raw_energy_db, y = extract_aligned_prosody(audio_path)
    if raw_pitch is None: return None
    
    # 2. Get Whisper Embeddings
    inputs = processor(y, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    input_features = inputs.input_features.to(device)
    
    with torch.no_grad():
        outputs = model.encoder(input_features, output_hidden_states=True)
    
    # 3. Calculate Valid Length (Whisper pads to 30s, we need actual length)
    duration = librosa.get_duration(y=y, sr=SAMPLE_RATE)
    n_valid_frames = int(duration / WHISPER_FRAME_STRIDE)
    limit = min(n_valid_frames, 1500, len(raw_pitch))
    
    # 4. Pooling Loop (300ms windows)
    file_data = {
        'embeddings': {i: [] for i in range(13)}, # 0-12 Layers
        'pitch': [],
        'energy': []
    }
    
    for i in range(0, limit, POOLING_FRAMES):
        end = i + POOLING_FRAMES
        if end > limit: break # Drop incomplete last chunk
        
        # [cite_start]Pool Pitch (Max) [cite: 136]
        file_data['pitch'].append(np.max(raw_pitch[i:end]))
        
        # [cite_start]Pool Energy (Mean of dB) [cite: 136]
        file_data['energy'].append(np.mean(raw_energy_db[i:end]))
        
        # [cite_start]Pool Embeddings (Mean) [cite: 137]
        for layer_idx, layer_tensor in enumerate(outputs.hidden_states):
            chunk_emb = layer_tensor[0, i:end, :] 
            mean_emb = chunk_emb.mean(dim=0).cpu().numpy()
            file_data['embeddings'][layer_idx].append(mean_emb)
            
    return file_data

# --- 4. MAIN EXECUTION ---

def main():
    files = get_cremad_files(CREMA_D_ROOT)
    
    if len(files) == 0:
        print("No files found. Please check your path and ensure files end in '_HI.wav'.")
        return

    # Storage for aggregated dataset
    X_all_layers = {i: [] for i in range(13)}
    y_pitch_all = []
    y_energy_all = []
    
    print("Extracting features (this may take a few minutes)...")
    valid_chunks = 0
    
    for f in tqdm(files):
        data = process_file(f)
        if data:
            if len(data['pitch']) > 0:
                y_pitch_all.extend(data['pitch'])
                y_energy_all.extend(data['energy'])
                
                for layer_idx in range(13):
                    X_all_layers[layer_idx].extend(data['embeddings'][layer_idx])
                
                valid_chunks += len(data['pitch'])

    print(f"Total extracted 300ms chunks: {valid_chunks}")
    
    if valid_chunks == 0:
        print("No valid chunks extracted.")
        return

    # --- 5. NORMALIZATION ---
    print("\nNormalizing Targets (Min-Max Scaling)[cite: 143]...")
    
    y_p_array = np.array(y_pitch_all)
    y_e_array = np.array(y_energy_all)
    
    # Normalize Pitch
    p_min, p_max = y_p_array.min(), y_p_array.max()
    y_p_norm = (y_p_array - p_min) / (p_max - p_min)
    
    # Normalize Energy (dB)
    e_min, e_max = y_e_array.min(), y_e_array.max()
    y_e_norm = (y_e_array - e_min) / (e_max - e_min)
    
    print(f"Pitch Range: {p_min:.1f} - {p_max:.1f} Hz")
    print(f"Energy Range (dB): {e_min:.1f} - {e_max:.1f} dB")

    # --- 6. RANDOM FOREST PROBING ---
    print("\nTraining Random Forests per layer...")
    
    pitch_mae_results = []
    energy_mae_results = []
    
    # Consistent Split
    indices = np.arange(len(y_p_norm))
    train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=42)
    
    for layer_idx in range(13):
        X = np.array(X_all_layers[layer_idx])
        X_train, X_test = X[train_idx], X[test_idx]
        
        # A. Predict Normalized Pitch
        rf_pitch = RandomForestRegressor(n_estimators=50, max_depth=10, n_jobs=-1, random_state=42)
        rf_pitch.fit(X_train, y_p_norm[train_idx])
        p_preds = rf_pitch.predict(X_test)
        
        # MAE %
        p_mae_percent = mean_absolute_error(y_p_norm[test_idx], p_preds) * 100
        pitch_mae_results.append(p_mae_percent)
        
        # B. Predict Normalized Energy
        rf_energy = RandomForestRegressor(n_estimators=50, max_depth=10, n_jobs=-1, random_state=42)
        rf_energy.fit(X_train, y_e_norm[train_idx])
        e_preds = rf_energy.predict(X_test)
        
        # MAE %
        e_mae_percent = mean_absolute_error(y_e_norm[test_idx], e_preds) * 100
        energy_mae_results.append(e_mae_percent)
        
        print(f"Layer {layer_idx:02d} | Pitch MAE: {p_mae_percent:.2f}% | Energy MAE: {e_mae_percent:.2f}%")

    # --- 7. PLOTTING ---
    plt.figure(figsize=(10, 6))
    layers = range(13)
    
    plt.plot(layers, pitch_mae_results, marker='o', label='Pitch (F0) MAE%', linewidth=2)
    plt.plot(layers, energy_mae_results, marker='s', label='Energy (RMS) MAE%', linewidth=2)
    
    plt.title(f"Prosodic Information (High Intensity Only)")
    plt.xlabel("Whisper Encoder Layer (0-12)")
    plt.ylabel("Normalized MAE % (Lower is Better)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(layers)
    
    save_path = "cremad_hi_analysis.png"
    plt.savefig(save_path)
    print(f"\nPlot saved to {save_path}")

if __name__ == "__main__":
    main()