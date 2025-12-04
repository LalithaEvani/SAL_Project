# SAL_Project
Based on WHISTRESS: Enriching Transcriptions with Sentence Stress Detection

* This repository extends the original WHISTRESS code with model-parallel support, allowing Whisper-small.en to be spread across multiple GPUs for memory compatibility.
* We perform Prosodic Information Analysis Using Random Forest Probing which can be found in the codebase.
* We apply various layer aggregation techniques to improve the generalization performance of the model.

## Training the Model

To train the WHISTRESS model (with the modified model-parallel setup for Whisper-small.en), run:

```bash
torchrun --nproc_per_node=3 -m whistress.training.train \
    --dataset_path TinyStress_Preprocessed_Path \
    --transcription_column_name transcription \
    --dataset_train tinyStress-15K \
    --dataset_eval tinyStress-15K \
    --is_train true
```
## Evaluation Scripts

The repository provides separate evaluation files for each dataset.  
You can find them in the project root directory:

- **EmphAssess Evaluation**  
  `evaluation_emphassess.py`

- **StressTest Evaluation**  
  `evaluation_stresstest.py`

- **TinyStress-15K Evaluation**  
  `evaluation_tinystress.py`

Use these scripts to run dataset-specific evaluation after training.

---

## Layer Analysis

For probing and analyzing Whisper encoder layers on TinyStress-15K, use:

- `layer_analysis_tinystress.py`

This script performs feature extraction across layers and runs Random Forest–based probing to understand what each layer captures.


