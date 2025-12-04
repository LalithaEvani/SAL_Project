import torch
import evaluate
import json
import librosa  # <-- New import
import pandas as pd  # <-- New import
from tqdm import tqdm
from pathlib import Path
from whistress import WhiStressInferenceClient

# --- This part is identical to your old script ---
CURRENT_DIR = Path(__file__).parent

precision_metric = evaluate.load("precision")
recall_metric = evaluate.load("recall")
f1_metric = evaluate.load("f1")

whistress_client = WhiStressInferenceClient(device="cuda" if torch.cuda.is_available() else "cpu")

def compute_prf_metrics(predictions, references, average="binary"):
    """
    Computes precision, recall, and F1 using Hugging Face's `evaluate`.
    """
    p = precision_metric.compute(predictions=predictions, references=references, average=average)["precision"]
    r = recall_metric.compute(predictions=predictions, references=references, average=average)["recall"]
    f = f1_metric.compute(predictions=predictions, references=references, average=average)["f1"]

    return {"precision": p, "recall": r, "f1": f}


def calculate_metrics_on_dataset(dataset):
    """
    This function is identical, as it expects a list of dictionaries 
    in the same format we are about to create.
    """
    predictions = []
    references = []
    for sample in tqdm(dataset):
        gt_stresses = sample['stress_pattern']['binary']
        
        scored = whistress_client.predict(
            audio=sample['audio'],
            transcription=sample['transcription'], 
            return_pairs=True
        )
        
        _, pred_stresses = zip(*scored)
        
        # Ensure the lengths are the same 
        if len(pred_stresses) != len(gt_stresses):
            print(f"Warning: Length mismatch for sample. Skipping.")
            print(f"  Pred: {len(pred_stresses)}, Ref: {len(gt_stresses)}")
            print(f"  Text: {sample['transcription']}")
            continue # Skip this problematic sample
            
        predictions.extend(pred_stresses)
        references.extend(gt_stresses)
        
    return compute_prf_metrics(predictions, references, average="binary")

# --- This is the NEW part that loads your custom dataset ---

# --- (Keep all your other imports and functions the same) ---
import string # <-- You may need to add this import at the top

# This is the set of punctuation we will remove
# We keep commas and periods if they are part of a word (like 1.5)
# but for this dataset, it looks like they are all separate.
# We'll target the main culprits from your log.
PUNCT_TO_REMOVE = set(string.punctuation)
# You can be more specific if you want:
# PUNCT_TO_REMOVE = {'.', '?', '!', ',', ';', ':'}


def load_emphassess_dataset(json_path, audio_dir):
    """
    Loads and transforms the EmphAssess dataset into the format 
    our evaluation script expects.
    
    *** UPDATED TO FILTER PUNCTUATION ***
    """
    print(f"Loading labels from {json_path}")
    try:
        df = pd.read_json(json_path, lines=True)
    except Exception:
        df = pd.read_json(json_path, lines=False)

    
    transformed_dataset = []
    print(f"Loading audio from {audio_dir} and transforming {len(df)} samples...")

    for _, row in tqdm(df.iterrows(), total=len(df)):
        # 1. Construct Audio Path
        audio_file = f"{row['id']}.wav"
        audio_path = audio_dir / audio_file
        
        if not audio_path.exists():
            print(f"Warning: Audio file not found, skipping: {audio_path}")
            continue
            
        # 2. Load Audio Array
        try:
            audio_array, sr = librosa.load(audio_path, sr=16000, mono=True)
        except Exception as e:
            print(f"Warning: Error loading audio file {audio_path}, skipping. Error: {e}")
            continue

        # 3. *** NEW: Clean words and create labels simultaneously ***
        cleaned_words = []
        binary_stresses = []
        original_indices = set(row['gold_emphasis']) # Use a set for fast lookup

        for i, word in enumerate(row['src_sentence']):
            # If the word is just punctuation, skip it
            if word in PUNCT_TO_REMOVE:
                continue
            
            # If it's a real word, add it to our new list
            cleaned_words.append(word)
            
            # Now, check if this word's *original* index was stressed
            if i in original_indices:
                binary_stresses.append(1)
            else:
                binary_stresses.append(0)

        # 4. Join the *cleaned* word list into a string
        transcription = " ".join(cleaned_words)

        # 5. Assemble the new "sample" dictionary
        # Now, len(transcription.split()) == len(binary_stresses)
        new_sample = {
            'transcription': transcription,
            'audio': {
                'array': audio_array,
                'sampling_rate': 16000
            },
            'stress_pattern': {
                'binary': binary_stresses
            }
        }
        
        # Final check to prevent any edge cases
        if len(cleaned_words) != len(binary_stresses):
             print(f"Warning: Internal build error, skipping {row['id']}")
             continue

        transformed_dataset.append(new_sample)
        
    return transformed_dataset

# --- (The rest of your script, including if __name__ == "__main__":, stays the same) ---


if __name__ == "__main__":
    
    # --- Define your new dataset paths ---
    DATA_DIR = Path("/ssd_scratch/cvit/saket2/EmphAssess")
    JSON_PATH = DATA_DIR / "gold_df.json"
    AUDIO_DIR = DATA_DIR 
    
    dataset_name = "EmphAssess (Custom)"
    split_name = "all" # This dataset isn't pre-split

    # --- Run the custom loader ---
    custom_dataset = load_emphassess_dataset(json_path=JSON_PATH, audio_dir=AUDIO_DIR)
    
    if not custom_dataset:
        print("No data was loaded. Please check your paths and file formats.")
    else:
        # --- Run the same evaluation functions ---
        print(f"Evaluating WhiStress on {dataset_name} for split {split_name}...")
        metrics = calculate_metrics_on_dataset(dataset=custom_dataset)
        
        # --- Save the results ---
        results = {
            "dataset": dataset_name,
            "split": split_name,
            "metrics": metrics
        }
        print(f"Results: {results}")
        
        results_dir = CURRENT_DIR / "evaluation_results"
        results_dir.mkdir(parents=True, exist_ok=True)
        
        with open(f"{results_dir}/whistress_emphassess_evaluation.json", "w") as f:
            json.dump(results, f, indent=2)
        
        print(f"Successfully saved results to {results_dir}/whistress_emphassess_evaluation.json")