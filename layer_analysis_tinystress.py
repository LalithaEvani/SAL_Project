import os
import sys

# --- 0. CRITICAL: FORCE ALL CACHING TO SCRATCH ---
# This must run BEFORE any other imports (like torch/transformers/datasets)
SCRATCH_DIR = "/ssd_scratch/cvit/saket2"
CACHE_ROOT = os.path.join(SCRATCH_DIR, "hf_cache")

# Create directories
os.makedirs(CACHE_ROOT, exist_ok=True)
os.makedirs(os.path.join(CACHE_ROOT, "datasets"), exist_ok=True)
os.makedirs(os.path.join(CACHE_ROOT, "models"), exist_ok=True)

# Override ALL Hugging Face Cache paths
os.environ["HF_HOME"] = CACHE_ROOT
os.environ["HF_DATASETS_CACHE"] = os.path.join(CACHE_ROOT, "datasets")
os.environ["TRANSFORMERS_CACHE"] = os.path.join(CACHE_ROOT, "models")
os.environ["HUGGINGFACE_HUB_CACHE"] = os.path.join(CACHE_ROOT, "hub")

# Prevent using /tmp or home for large downloads
os.environ["TMPDIR"] = SCRATCH_DIR 
os.environ["TEMP"] = SCRATCH_DIR
os.environ["TMP"] = SCRATCH_DIR

print(f"--> Force-redirected all caches to: {CACHE_ROOT}")
print(f"--> Force-redirected temp files to: {SCRATCH_DIR}")

# --- NOW IMPORT HEAVY LIBRARIES ---
import torch
import numpy as np
import librosa
import parselmouth
import pandas as pd
#import matplotlib.pyplot as plt
#import seaborn as sns
from tqdm import tqdm
from datasets import load_dataset, Audio
from transformers import WhisperConfig
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from whistress.model.model import WhiStress 

# --- CONFIGURATION ---
OUTPUT_IMAGE = "layerwise_analysis_plot.png"
OUTPUT_CSV = "layerwise_analysis.csv"

# Paper Hyperparameters
SAMPLE_RATE = 16000
WHISPER_FRAME_STRIDE = 0.02  # 20ms
POOLING_WINDOW_MS = 0.3      # 300ms
POOLING_FRAMES = int(POOLING_WINDOW_MS / WHISPER_FRAME_STRIDE) # 15 frames

# --- 1. SETUP MODEL ---
device = "cuda" if torch.cuda.is_available() else "cpu"
backbone_name = "openai/whisper-small.en"

print(f"Loading configuration for {backbone_name}...")
# Note: we don't strictly need cache_dir arg here anymore since env vars handle it, 
# but keeping it is safe.
config = WhisperConfig.from_pretrained(backbone_name, cache_dir=os.environ["TRANSFORMERS_CACHE"])
whistress_model = WhiStress(config=config, whisper_backbone_name=backbone_name).to(device)
whistress_model.eval()

# --- 2. DYNAMIC HOOKS (Full Sequence) ---
activations = {}
def get_activation(name):
    def hook(model, input, output):
        # output[0] is hidden_state
        activations[name] = output[0].detach() 
    return hook

num_layers = config.encoder_layers
print(f"Registering hooks for {num_layers} encoder layers...")
for i in range(num_layers):
    whistress_model.whisper_model.model.encoder.layers[i].register_forward_hook(get_activation(f'layer_{i}'))

# --- 3. ALIGNED SIGNAL PROCESSING ---
def extract_aligned_acoustics(audio_array):
    """
    Extracts Pitch and Energy with exact 20ms stride to match Whisper.
    """
    try:
        # 1. Pitch (F0) using Praat (Robust for speech)
        snd = parselmouth.Sound(audio_array, sampling_frequency=SAMPLE_RATE)
        pitch_obj = snd.to_pitch(time_step=WHISPER_FRAME_STRIDE, pitch_floor=75.0, pitch_ceiling=600.0)
        raw_pitch = pitch_obj.selected_array['frequency']

        # 2. RMS Energy (dB)
        # Window: 75ms, Hop: 20ms
        frame_len = int(0.075 * SAMPLE_RATE)
        hop_len = int(WHISPER_FRAME_STRIDE * SAMPLE_RATE)
        rms = librosa.feature.rms(y=audio_array, frame_length=frame_len, hop_length=hop_len, center=True)[0]
        
        # Convert to dB (Log scale is standard for energy regression)
        raw_energy_db = librosa.amplitude_to_db(rms, ref=np.max)

        # Truncate to match shortest length
        min_len = min(len(raw_pitch), len(raw_energy_db))
        return raw_pitch[:min_len], raw_energy_db[:min_len]

    except Exception as e:
        return None, None

# --- 4. PROCESSING LOOP (Windowing) ---
def collect_windowed_data(dataset):
    # Storage: List of all 300ms window vectors
    layer_data = {f'layer_{i}': [] for i in range(num_layers)}
    y_energy_windows = []
    y_pitch_windows = []

    print("Resampling audio to 16kHz...")
    dataset = dataset.cast_column("audio", Audio(sampling_rate=SAMPLE_RATE))
    processor = whistress_model.processor
    
    # Optional: Debug with smaller subset if needed
    # dataset = dataset.select(range(1000)) 

    print("Processing samples into 300ms windows...")
    
    for sample in tqdm(dataset):
        audio_array = sample['audio']['array']
        
        # A. Get Acoustics (Aligned to 20ms)
        raw_pitch, raw_energy = extract_aligned_acoustics(audio_array)
        if raw_pitch is None: continue

        # B. Get Whisper Embeddings (Aligned to 20ms)
        inputs = processor(audio_array, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        input_features = inputs.input_features.to(device)
        
        with torch.no_grad():
            _ = whistress_model.whisper_model.model.encoder(input_features)
        
        # C. Align and Window
        whisper_len = activations['layer_0'].shape[1]
        valid_frames = min(len(raw_pitch), whisper_len)
        
        # Iterate in 300ms chunks (15 frames)
        for start_idx in range(0, valid_frames, POOLING_FRAMES):
            end_idx = start_idx + POOLING_FRAMES
            
            # Drop incomplete last chunk
            if end_idx > valid_frames: break
            
            # --- POOLING STRATEGIES ---
            
            # 1. Pitch: Max Pooling
            chunk_pitch = np.max(raw_pitch[start_idx:end_idx])
            
            # 2. Energy: Mean Pooling
            chunk_energy = np.mean(raw_energy[start_idx:end_idx])
            
            # 3. Embeddings: Mean Pooling
            for i in range(num_layers):
                layer_name = f'layer_{i}'
                # Get [seq_len, 768] -> Slice [15, 768] -> Mean [768]
                full_seq = activations[layer_name].cpu().numpy()[0]
                chunk_emb = np.mean(full_seq[start_idx:end_idx, :], axis=0)
                
                layer_data[layer_name].append(chunk_emb)
            
            y_pitch_windows.append(chunk_pitch)
            y_energy_windows.append(chunk_energy)

    return layer_data, np.array(y_energy_windows), np.array(y_pitch_windows)

# --- 5. EVALUATION ---
def train_and_evaluate(X, y_raw):
    X = np.array(X)
    
    # Max-Min Normalization
    y_min = np.min(y_raw)
    y_max = np.max(y_raw)
    
    if y_max - y_min == 0: return 0.0
        
    y_norm = (y_raw - y_min) / (y_max - y_min)
    
    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y_norm, test_size=0.2, random_state=42)

    # Random Forest Regressor
    rf = RandomForestRegressor(n_estimators=50, max_depth=10,n_jobs=-1, random_state=42)
    rf.fit(X_train, y_train)
    preds = rf.predict(X_test)
    
    # Return MAE percentage
    return mean_absolute_error(y_test, preds) * 100

def generate_plot(df):
    print("\nGenerating plot...")
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    
    plt.figure(figsize=(10, 6))

    # Plot Pitch (F0)
    sns.lineplot(
        data=df, 
        x="Layer", 
        y="Pitch_MAE", 
        marker='o', 
        markersize=8, 
        color="#87CEEB", 
        linewidth=2.5,
        label="Pitch (f0)"
    )

    # Plot Energy
    sns.lineplot(
        data=df, 
        x="Layer", 
        y="Energy_MAE", 
        marker='s', 
        markersize=8, 
        color="#FA8072", 
        linewidth=2.5,
        label="Energy"
    )

    plt.title("Prosodic Information Analysis (MAE%)", fontsize=14, pad=15)
    plt.ylabel("MAE(%)", fontsize=12)
    plt.xlabel("Layer", fontsize=12)
    
    plt.xticks(np.arange(1, 13, 1))
    plt.legend(loc="upper left", frameon=True)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_IMAGE, dpi=300)
    print(f"Plot saved successfully to {OUTPUT_IMAGE}")

if __name__ == "__main__":
    dataset_name = "slprl/TinyStress-15K"
    split_name = "test" 
    
    print(f"Loading {dataset_name}...")
    
    # Force use of the specific cache dir defined in env vars
    # trust_remote_code=True is safer for custom datasets
    dataset = load_dataset(
        dataset_name, 
        split=split_name, 
        cache_dir=os.environ["HF_DATASETS_CACHE"], 
        trust_remote_code=True
    )
    
    # Run Windowing Pipeline
    layer_data, y_energy, y_pitch = collect_windowed_data(dataset)
    
    print(f"\nExtracted {len(y_energy)} valid 300ms windows.")
    print("\n--- FULL LAYER-WISE ANALYSIS (MAE%) ---")
    
    results = []

    for i in range(num_layers):
        layer_name = f'layer_{i}'
        mae_energy = train_and_evaluate(layer_data[layer_name], y_energy)
        mae_pitch = train_and_evaluate(layer_data[layer_name], y_pitch)
        
        results.append({
            "Layer": i + 1,
            "Energy_MAE": mae_energy,
            "Pitch_MAE": mae_pitch
        })
        print(f"Layer {i+1}: Energy MAE% = {mae_energy:.2f} | Pitch MAE% = {mae_pitch:.2f}")

    # Save CSV
    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nCSV Analysis saved to {OUTPUT_CSV}")

    # Generate Plot
    #generate_plot(df)