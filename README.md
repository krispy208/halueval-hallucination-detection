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
## Modeling and evaluation

### Run

From the repository root:
```bash
gh repo clone krispy208/halueval-hallucination-detection          # private repo: run "gh auth login" once first
cd halueval-hallucination-detection
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.train
```
That one command downloads HaluEval, runs `src/create_split.py`, trains, tunes and evaluates every model, and writes everything to `results/`. It takes about a minute on a laptop CPU.

Optional flags:
- `--embeddings` also runs the sentence-embedding model (a GPU is faster).
- `--subsets general` runs only the general subset.

### Data

Raw data is not committed (see `.gitignore`); it is downloaded automatically from the public HaluEval repository.
- **General (primary):** the official split in `data/processed/` (created by `src/create_split.py`; recreated automatically if missing).
- **QA (secondary experiment):** built in `src/data_utils.py` (seed 42, 70/15/15). Each question gives two rows (right answer → 0, hallucinated answer → 1), and both rows always stay in the same split.
- **Leakage check:** loading fails if the same (query, response) pair appears in two splits.

### Protocol

Every model is fitted on train. The hyper-parameter with the best hallucination-class F1 on validation is chosen, and only that model is evaluated, once, on test. TF-IDF is fitted inside a scikit-learn `Pipeline` on training text only.

### Models

| Model | Description |
|---|---|
| `majority` | Always predicts the most common class |
| `length_only` | Logistic regression on response length only (superficial-cue check) |
| `tfidf_logreg` | TF-IDF (1–2 grams) + logistic regression |
| `tfidf_svm` | TF-IDF + linear SVM |
| `tfidf_nb` | TF-IDF + Complement Naive Bayes |
| `embed_logreg` | MiniLM sentence embeddings + logistic regression (optional, `--embeddings`) |

Each model is run on two inputs: the response only, and the query + response.

### Outputs (`results/`)

| File | Contents |
|---|---|
| `summary.txt`, `metrics_test.csv`, `metrics_test.tex` | Main results table (the `.tex` file is ready for the report) |
| `figures/model_comparison_{general,qa}.png` | Model comparison chart |
| `figures/confusion_matrix_{general,qa}.png` | Confusion matrix of the best model (chosen on validation) |
| `top_features_{general,qa}.csv` | Strongest n-grams of TF-IDF + logistic regression |
| `f1_by_length_{general,qa}.csv` | F1 by response-length tercile |
| `error_examples_{general,qa}.txt` / `.csv` | The 10 most confident missed hallucinations and false alarms |
| `predictions_test_{general,qa}.csv` | Every test example with each model's prediction and score |
| `tuning_log.csv`, `run_config.json` | Every hyper-parameter tried, plus the seed, split source and package versions |

`results/` is committed after the final run, so teammates can use it without re-running.

### Files

`src/data_utils.py` (data loading and splits) · `src/models.py` (models) · `src/evaluate.py` (metrics and figures) · `src/analysis.py` (length buckets and error examples) · `src/train.py` (runs everything)
