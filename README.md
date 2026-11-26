# Medical Transcription Specialty Classification

A multi-label Natural Language Processing (NLP) project that predicts the medical specialty tags associated with a medical transcription. The project compares a classical TF-IDF baseline with frozen and fine-tuned domain-specific Transformer models, then combines model probabilities using a validation-selected late-fusion approach.

> **Scope:** This project predicts specialty labels found in the dataset. It is an academic text-classification experiment, not a clinical decision-support system and not a tool for diagnosing patients.

## Project objective

Given the text of a medical transcription, predict one or more associated medical specialties. The task is treated as **multi-label classification** because the same transcription text can be associated with multiple specialties in the source data.

## Dataset

The repository includes `mtsamples.csv`.

- Original records: 4,999
- Specialty classes: 40
- Missing transcription rows are removed during preprocessing.
- Identical transcription texts are grouped, and all associated specialty labels are retained.
- Unique transcription texts used by the notebook: 2,357
- Average number of specialty labels per unique transcription: 2.106

The model uses `transcription` as its input and `medical_specialty` as its target. Other columns are retained for inspection but are not used as model inputs, helping avoid label leakage from fields that may directly reveal the specialty.

## Methods

The notebook evaluates the following approaches:

1. **TF-IDF + One-vs-Rest Logistic Regression** — classical machine-learning baseline.
2. **Frozen BioBERT** — BioBERT generates fixed contextual text embeddings; a Logistic Regression classifier is trained on those embeddings.
3. **Frozen ClinicalBERT** — ClinicalBERT generates fixed contextual text embeddings; a Logistic Regression classifier is trained on those embeddings.
4. **Fine-tuned BioBERT** — the pretrained encoder is fine-tuned for the 40-label classification task.
5. **Fine-tuned ClinicalBERT** — the pretrained encoder is fine-tuned for the 40-label classification task.
6. **Late-fusion model** — combines TF-IDF probabilities with the average probabilities from the fine-tuned BioBERT and ClinicalBERT models. The blend weight and classification threshold are selected using validation data.

### Transformer configuration

- BioBERT checkpoint: `dmis-lab/biobert-base-cased-v1.1`
- ClinicalBERT checkpoint: `emilyalsentzer/Bio_ClinicalBERT`
- Maximum input length: 384 tokens
- Encoder learning rate: `2e-5`
- Classification-head learning rate: `5e-4`
- Maximum training epochs: 30
- Early-stopping patience: 5
- Random seed: 42

The data is split by **unique transcription text** into training, validation, and test partitions (80% / 10% / 10%) using iterative multi-label stratification. This prevents identical transcription text from appearing in more than one split.

## Results

The following are the saved test results from the completed notebook run. The fusion model was selected using validation performance.

| Model | Test Micro-F1 | Test Macro-F1 | Test Weighted-F1 |
|---|---:|---:|---:|
| **Fusion (TF-IDF + fine-tuned LMs)** | **0.8778** | **0.7427** | **0.8693** |
| ClinicalBERT (fine-tuned) | 0.8686 | 0.7147 | 0.8602 |
| BioBERT (fine-tuned) | 0.8634 | 0.7352 | 0.8497 |
| TF-IDF + Logistic Regression | 0.8355 | 0.6635 | 0.8281 |
| BioBERT (frozen) | 0.8232 | 0.7275 | 0.8185 |
| ClinicalBERT (frozen) | 0.8023 | 0.6458 | 0.8009 |

Additional fusion-model test metrics:

- Micro precision: 0.8743
- Micro recall: 0.8813
- Subset accuracy: 0.6352
- Hamming loss: 0.0131
- Hit@1: 0.9571
- Hit@3: 1.0000
- Bootstrap 95% confidence interval for Micro-F1: [0.855, 0.903]

These results are from one saved experimental run and split. The dataset is imbalanced and some specialties have very limited examples, so per-specialty results should be interpreted cautiously.

## Repository contents

```text
Medical Transcription Classification/
├── Medical_Transcription_Classification_Final.ipynb
├── mtsamples.csv
├── README.md
└── requirements.txt
```

## Run the notebook in Google Colab

1. Open `Medical_Transcription_Classification_Final.ipynb` in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU** (or another available GPU).
3. Upload `mtsamples.csv` to the Colab Files panel. The notebook searches `/content` for a file matching `mtsamples*.csv`.
4. Run the notebook cells from top to bottom. The setup cell installs the required Hugging Face and scikit-learn dependencies.
5. The notebook downloads the public BioBERT and ClinicalBERT checkpoints from Hugging Face when needed. An internet connection is required for the first run.
6. The notebook trains and evaluates the models, displays comparisons and error analysis, and saves generated artifacts under `/content/final_artifacts`.

### Install dependencies manually

If setting up a compatible Python environment outside Colab, run:

```bash
pip install -r requirements.txt
```

Install PyTorch separately using the build appropriate for your operating system and CUDA version. Google Colab normally provides PyTorch preinstalled.

## Reproducibility notes

- The notebook contains the code and saved outputs from the completed experiment.
- The dataset is included in this repository as `mtsamples.csv`.
- Fine-tuned model weights are **not** included. Running the notebook retrains the models and downloads the base pretrained checkpoints.
- GPU availability is strongly recommended for transformer fine-tuning. CPU execution may be considerably slower.
- The random seed is set to 42, but exact results can vary with hardware, library versions, and runtime conditions.

## Limitations

- The source dataset is relatively small and has substantial class imbalance.
- Rare specialties have limited examples, making their individual precision, recall, and F1 scores less stable.
- Some transcriptions are associated with overlapping specialties.
- The reported results come from a single data split and seed.
- Predictions reproduce dataset specialty tags; they should not be interpreted as medical diagnoses or clinical recommendations.

## Acknowledgements

This project uses the MTSamples medical transcription dataset and publicly available pretrained language models from Hugging Face: BioBERT and ClinicalBERT.
