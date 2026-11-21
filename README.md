# HaluEval Hallucination Detection

## Project question

How accurately can lightweight text-classification models detect hallucinated LLM responses in the HaluEval general-query dataset?

## Data Setup

The project uses the HaluEval general-query dataset. The downloaded file contains 4,507 examples. The relevant fields are `user_query`, `chatgpt_response`, and `hallucination_label`.

Label `0` means no hallucination and label `1` means hallucination. The data was split into 70% training, 15% validation, and 15% test sets using stratification and `random_state=42`.

### Download the dataset

The raw JSON file is not committed to GitHub. Each teammate should download it locally:

```bash
mkdir -p data/raw
curl -L https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/general_data.json \
  -o data/raw/general_data.json
```

To inspect the raw data and create the processed splits, run:

```bash
python3 src/inspect_data.py
python3 src/create_split.py
```

## Planned models

- Majority-class baseline
- TF-IDF with logistic regression
- TF-IDF with linear SVM

## Team

1. Project integration and experiment pipeline
2. Data and preprocessing
3. Modeling and evaluation

## Planned evaluation

- Accuracy
- Precision
- Recall
- F1 score
- ROC-AUC
- Confusion matrix
- False-positive and false-negative analysis