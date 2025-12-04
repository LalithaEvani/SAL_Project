import os

# -------------------------------------------------------------------
# --- 1. DEFINE AND SET ENVIRONMENT VARIABLES *BEFORE* IMPORTING DATASETS ---
# This is the most critical step. The library reads these variables on import.
cache_path = "/ssd_scratch/cvit/saket2/huggingface_cache"

os.environ['HF_HOME'] = cache_path
os.environ['HF_DATASETS_CACHE'] = cache_path
os.environ['TRANSFORMERS_CACHE'] = cache_path # Good to set this too
os.environ['TMPDIR'] = cache_path # Also set for any generic temporary files
# -------------------------------------------------------------------


# --- 2. Now import the library ---
# It will read the environment variables we just set
from datasets import load_dataset


# --- 3. Create the directory if it doesn't exist ---
# The exist_ok=True means it won't raise an error if the folder is already there.
os.makedirs(cache_path, exist_ok=True)
# -------------------------------------------------------------------


print(f"Using cache directory (set via environment variables): {cache_path}")

# --- 4. Pass the path to the load_dataset function (as a failsafe) ---
# This is now technically redundant, but it provides a good "defense in depth".
dataset = load_dataset(
    "slprl/TinyStress-15K", 
    split="train", 
    cache_dir=cache_path 
)

# --- Your original code ---
sample = dataset[0]
words = sample["transcription"].split()
stressed_words = [words[i] for i in sample["emphasis_indices"]]

print(sample["transcription"])
print(sample["emphasis_indices"])
print(stressed_words)

print("\nSuccessfully loaded dataset.")