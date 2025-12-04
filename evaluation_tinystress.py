import os # <-- 1. IMPORT OS FIRST

# --- CACHE FIX FOR /ssd_scratch/ SERVER ---
cache_dir = "/ssd_scratch/cvit/saket2/hf_cache"
os.environ['HF_DATASETS_CACHE'] = cache_dir
os.environ['HF_HOME'] = cache_dir 
os.environ['HF_EVALUATE_CACHE'] = cache_dir
# --- END OF FIX ---

import torch
import evaluate
import json
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from whistress import WhiStressInferenceClient # Your model class
from datasets import load_dataset
import numpy as np
import xml.etree.ElementTree as ET # For parsing SSML
import re # For parsing SSML
from collections import Counter # For counting words
import string # For cleaning words

# --- 1. Setup ---
CURRENT_DIR = Path(__file__).parent
whistress_client = WhiStressInferenceClient(device="cuda" if torch.cuda.is_available() else "cpu")

# --- 2. Helper Functions ---

def get_word_duration(timestamps, index, total_duration):
    """
    Calculates a word's duration from the timestamp list.
    """
    t_start = timestamps[index]
    t_end = timestamps[index+1] if (index + 1) < len(timestamps) else total_duration
    return t_end - t_start

#
#
# --- THIS IS THE FIXED FUNCTION ---
#
#
def parse_ssml_for_prosody(ssml_string, num_words):
    """
    Parses the SSML string to find the prosody parameters for each word.
    Also returns the canonical list of words.
    
    *** CORRECTED VERSION (FIXES SSML PARSING BUG) ***
    """
    # Regex to find prosody tags and their attributes
    prosody_regex = re.compile(r'<prosody rate="(\d+)%" volume="([+\-][\d\.]+)dB" pitch="([+\-][\d\.]+)st">(.+?)</prosody>')
    
    # Use ET to get the canonical word list
    try:
        root = ET.fromstring(f"<root>{ssml_string}</root>")
    except ET.ParseError:
        try:
            root = ET.fromstring(ssml_string)
        except ET.ParseError:
            print(f"Warning: Failed to parse SSML: {ssml_string}")
            return None, None, None
        
    words = [node.strip() for node in root.itertext() if node.strip()]
    
    if len(words) != num_words:
         print(f"Warning: SSML word count ({len(words)}) doesn't match timestamp count ({num_words}). Skipping.")
         return " ".join(words), None, None

    transcription = " ".join(words)
    
    prosody_params = [{'rate': 100.0, 'volume_db': 0.0, 'pitch_st': 0.0} for _ in range(num_words)]
    stressed_sections = prosody_regex.findall(ssml_string)
    
    for rate, volume, pitch, inner_text in stressed_sections:
        
        # --- THIS IS THE FIX ---
        # Remove all inner tags (like <mark/>) to get just the text
        inner_text_cleaned = re.sub(r'<.+?>', '', inner_text)
        # --- END OF FIX ---
        
        stressed_words = [w.strip() for w in inner_text_cleaned.split() if w.strip()]
        
        for i in range(len(words) - len(stressed_words) + 1):
            if words[i:i+len(stressed_words)] == stressed_words:
                for j in range(len(stressed_words)):
                    prosody_params[i+j] = {
                        'rate': float(rate),
                        'volume_db': float(volume),
                        'pitch_st': float(pitch)
                    }
    
    return transcription, words, prosody_params
#
#
# --- END OF FIXED FUNCTION ---
#
#


# --- 3. Main Analysis Function ---

def run_full_analysis(dataset, whistress_client):
    """
    Runs inference and full SSML/Timestamp analysis on every sample.
    """
    word_level_results = []
    all_predictions = []
    all_references = []

    for sample in tqdm(dataset, desc="Analyzing all samples"):
        
        gt_indices = set(sample['emphasis_indices'])
        timestamps = sample['word_start_timestamps']
        num_words = len(timestamps)
        
        transcription, words, prosody_params = parse_ssml_for_prosody(sample['ssml'], num_words)
        
        if not words or not prosody_params:
            continue
        
        gt_stresses = [1 if i in gt_indices else 0 for i in range(num_words)]

        try:
            scored = whistress_client.predict(
                audio=sample['audio'], 
                transcription=transcription, 
                return_pairs=True
            )
            _, pred_stresses_tuple = zip(*scored)
            pred_stresses = list(pred_stresses_tuple)
        except Exception as e:
            print(f"Warning: Model prediction failed. Skipping. {e}")
            continue

        if len(pred_stresses) != len(gt_stresses):
            print(f"Warning: Model length mismatch. Pred: {len(pred_stresses)}, Ref: {len(gt_stresses)}. Skipping.")
            continue
            
        all_predictions.extend(pred_stresses)
        all_references.extend(gt_stresses)
        
        total_duration = len(sample['audio']['array']) / sample['audio']['sampling_rate']

        for i in range(num_words):
            word_str = words[i]
            pred = pred_stresses[i]
            ref = gt_stresses[i]
            
            duration = get_word_duration(timestamps, i, total_duration)
            
            clean_word = word_str.lower().strip(string.punctuation)
            if not clean_word:
                clean_word = word_str
            
            word_data = {
                "word": clean_word,
                "is_correct": pred == ref,
                "prediction": pred,
                "reference": ref,
                "error_type": "Correct" if pred == ref else 
                              ("False_Negative" if pred == 0 and ref == 1 else "False_Positive"),
                "duration_sec": duration
            }
            word_data.update(prosody_params[i])
            word_level_results.append(word_data)

    # --- Calculate Final Metrics ---
    precision_metric = evaluate.load("precision")
    recall_metric = evaluate.load("recall")
    f1_metric = evaluate.load("f1")
    
    p = precision_metric.compute(predictions=all_predictions, references=all_references, average="binary")["precision"]
    r = recall_metric.compute(predictions=all_predictions, references=all_references, average="binary")["recall"]
    f = f1_metric.compute(predictions=all_predictions, references=all_references, average="binary")["f1"]
    
    print(f"\n--- Overall Model Performance (TinyStress-15K - {split_name}) ---")
    print(f"Precision: {p:.4f}")
    print(f"Recall:    {r:.4f}")
    print(f"F1-Score:  {f:.4f}")
        
    return word_level_results

# --- 4. Main Execution Block ---
if __name__ == "__main__":
    
    if not os.path.exists(cache_dir):
        try:
            os.makedirs(cache_dir, exist_ok=True)
            print(f"Created cache directory: {cache_dir}")
        except OSError as e:
            print(f"Warning: Could not create cache directory {cache_dir}. Error: {e}")
    else:
        print(f"Using existing cache directory: {cache_dir}")
        
    
    dataset_name = "slprl/TinyStress-15K" 
    split_name = 'test' # Using the 'test' split as you requested
    
    print(f"Loading Hugging Face dataset {dataset_name} (split: {split_name})...")
    
    try:
        dataset = load_dataset(dataset_name, split=split_name) 
    except Exception as e:
        print(f"--- FATAL ERROR ---")
        print(f"Failed to load split='test' for 'slprl/TinyStress-15K'.")
        print(f"Error: {e}")
        exit()
    
    # --- Run Full Analysis ---
    all_results = run_full_analysis(dataset, whistress_client)
    
    if not all_results:
        print("FATAL: Analysis completed but no results were generated. Exiting.")
    else:
        df = pd.DataFrame(all_results)
        output_csv_path = "tinystress_TESTSET_full_error_analysis.csv"
        df.to_csv(output_csv_path, index=False)
        print(f"\nSuccessfully saved full analysis for {len(df)} words to {output_csv_path}")

        # --- Perform and Print the Final Analysis ---
        
        print("\n\n--- LEVEL 1: BASIC WORD & BIAS ANALYSIS ---")
        total_errors = len(df[df['is_correct'] == False])
        print(f"Total words analyzed: {len(df)}")
        print(f"Total misclassified words: {total_errors}")

        # print("\n--- RQ1: Top 10 Most Misclassified Words ---")
        # misclassified_words = df[df['is_correct'] == False]['word']
        # word_error_counts = Counter(misclassified_words).most_common(10)
        # print(pd.DataFrame(word_error_counts, columns=['Word', 'Error_Count']).to_string(index=False))
        print("\n--- RQ1: Top Misclassified Words (Broken Down by Error Type) ---")
        
        # Get all error rows
        error_df = df[df['is_correct'] == False]
        
        # Group by both word and error type, then count and sort
        error_breakdown = error_df.groupby(['word', 'error_type']).size().reset_index(name='count')
        error_breakdown = error_breakdown.sort_values(by='count', ascending=False)
        
        # Print the top 15 to see the full pattern
        print(error_breakdown.head(15).to_string(index=False))

        print("\n--- RQ2: Overall Error Types (Bias) ---")
        error_type_counts = df[df['is_correct'] == False]['error_type'].value_counts()
        print(error_type_counts)

        # == LEVEL 2: GROUND-TRUTH PARAMETER ANALYSIS ==
        print("\n\n--- LEVEL 2: GROUND-TRUTH PARAMETER ANALYSIS (Word-Level) ---")
        print("\n--- RQ3a: False Negatives (Model MISSED stress) ---")
        fn_df = df[(df['error_type'] == 'False_Negative')]
        tp_df = df[(df['error_type'] == 'Correct') & (df['reference'] == 1)]
        analysis_fn = {
            "Metric": ["SSML Volume (dB)", "SSML Pitch (st)", "SSML Rate (%)", "Duration (sec)"],
            "✅ Correct (True Positive)": [tp_df['volume_db'].mean(), tp_df['pitch_st'].mean(), tp_df['rate'].mean(), tp_df['duration_sec'].mean()],
            "❌ Incorrect (False Negative)": [fn_df['volume_db'].mean(), fn_df['pitch_st'].mean(), fn_df['rate'].mean(), fn_df['duration_sec'].mean()]
        }
        print(pd.DataFrame(analysis_fn).to_string(index=False, float_format="%.2f"))
        print(">> Interpretation: If 'Incorrect' values are lower, the model missed 'weak' stress.")

        print("\n--- RQ3b: False Positives (Model INVENTED stress) ---")
        fp_df = df[(df['error_type'] == 'False_Positive')]
        tn_df = df[(df['error_type'] == 'Correct') & (df['reference'] == 0)]
        analysis_fp = {
            "Metric": ["SSML Volume (dB)", "SSML Pitch (st)", "SSML Rate (%)", "Duration (sec)"],
            "✅ Correct (True Negative)": [tn_df['volume_db'].mean(), tn_df['pitch_st'].mean(), tn_df['rate'].mean(), tn_df['duration_sec'].mean()],
            "❌ Incorrect (False Positive)": [fp_df['volume_db'].mean(), fp_df['pitch_st'].mean(), fp_df['rate'].mean(), fp_df['duration_sec'].mean()]
        }
        print(pd.DataFrame(analysis_fp).to_string(index=False, float_format="%.2f"))
        print(">> Interpretation: If 'Incorrect' values are higher, the model was 'tricked'.")
        
        # == LEVEL 3: SSML/PARAMETER ANALYSIS ==
        print("\n\n--- LEVEL 3: SSML PARAMETER ANALYSIS ---")
        print("\n--- RQ4: Model Accuracy vs. SSML Parameters ---")
        
        stressed_words_df = df[df['reference'] == 1].copy()
        
        if stressed_words_df.empty:
            print("No stressed words found in this sample slice to analyze.")
        else:
            print("\nAccuracy vs. Synthetic Volume (dB):")
            stressed_words_df['volume_bin'] = pd.cut(stressed_words_df['volume_db'], bins=range(0, 8, 1), right=False)
            print(stressed_words_df.groupby('volume_bin')['is_correct'].mean().reset_index(name='accuracy').to_string(index=False, float_format="%.3f"))

            print("\nAccuracy vs. Synthetic Pitch (semitones):")
            stressed_words_df['pitch_bin'] = pd.cut(stressed_words_df['pitch_st'], bins=range(0, 8, 1), right=False)
            print(stressed_words_df.groupby('pitch_bin')['is_correct'].mean().reset_index(name='accuracy').to_string(index=False, float_format="%.3f"))
            
            print("\nAccuracy vs. Synthetic Rate (%):")
            stressed_words_df['rate_bin'] = pd.cut(stressed_words_df['rate'], bins=range(50, 101, 10), right=False)
            print(stressed_words_df.groupby('rate_bin')['is_correct'].mean().reset_index(name='accuracy').to_string(index=False, float_format="%.3f"))