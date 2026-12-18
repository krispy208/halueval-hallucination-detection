# HaluEval Hallucination Detection

CS 653 (Data Mining) class project, San Diego State University, Fall 2026.
Team: James Duong, Kyle Turner, Devashish Palate.

## Project question

How accurately can lightweight text-classification models detect hallucinated LLM responses in the HaluEval general-query dataset?

Each example is a user query plus a ChatGPT response, labeled **1 = hallucinated** or **0 = not hallucinated**. We compare two baselines and three TF-IDF classifiers, using either the response alone or the query and the response together.

## Main results (test set)

| Data | Best model | F1 | Recall | ROC-AUC |
|---|---|---|---|---|
| General-query (677 test responses, 123 hallucinated) | TF-IDF + Complement Naive Bayes (query + response) | 0.4160 | 0.4228 | 0.7373 |
| General-query | Majority baseline | 0.0000 (accuracy 0.8183) | 0.0000 | – |
| QA subset (3,000 test rows) | Response-length baseline | 0.9457 | 0.9460 | 0.9759 |

The full table is in `results/summary.txt` (LaTeX version: `results/metrics_test.tex`).

## How to run

Requires Python 3.9 or later.

```bash
git clone https://github.com/krispy208/halueval-hallucination-detection.git
cd halueval-hallucination-detection
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.train
```

If you received the project as a zip file, unzip it, open a terminal in the unzipped folder, and start from the `python3 -m venv .venv` line.

`python -m src.train` runs the whole experiment in about one minute on a laptop CPU. It:
1. downloads the HaluEval data into `data/raw/` if it is not there yet;
2. reads the official split in `data/processed/` (and runs `src/create_split.py` if it is missing);
3. trains every model, chooses each model's hyperparameter on the validation set, and evaluates the chosen model once on the test set;
4. saves all results to `results/` and the figures to `results/figures/`.

Always run it from the project folder as `python -m src.train` (not `python src/train.py`).

Other commands:

```bash
python3 src/inspect_data.py          # dataset statistics and EDA figures (needs data/raw/general_data.json)
python3 src/create_split.py          # recreate the 70/15/15 split in data/processed/
python -m src.train --subsets general   # run only the general-query subset
```

Optional embedding model (downloads PyTorch, so it is slow to install):

```bash
pip install -r requirements-optional.txt
python -m src.train --embeddings
```

## Data

- **Source:** HaluEval, https://github.com/RUCAIBox/HaluEval (MIT license).
- **General-query subset (primary):** `general_data.json`, 4,507 ChatGPT responses labeled by human annotators; 815 (18.1%) are hallucinated.
- **QA subset (secondary):** `qa_data.json`, 10,000 HotpotQA questions, each with a correct and a hallucinated answer. Each question becomes two rows (20,000 rows), and both rows of a question are always kept in the same split.
- **Split:** 70% train / 15% validation / 15% test, stratified by label, `random_state=42` (train 3,154 / validation 676 / test 677).
- `data/processed/` (the split) is included in the repository. `data/raw/` is not, because the code downloads it automatically.
- The raw HaluEval `ID` field is not unique (two records have the ID "ID"), so row position is used as the identifier.

## Methods

| Model | Description |
|---|---|
| Majority | Always predicts the most common class |
| Length only | Logistic regression on the response length (log word and character counts) |
| TF-IDF + Logistic Regression | Word unigrams and bigrams, balanced class weights |
| TF-IDF + Linear SVM | Same features, balanced class weights |
| TF-IDF + Complement Naive Bayes | Same features, designed for imbalanced text |
| Sentence embeddings + Logistic Regression | Optional (`--embeddings`) |

- **Inputs:** response only, and query + response (`QUERY: ... RESPONSE: ...`).
- **Hyperparameters:** `C` for logistic regression and the SVM, `alpha` for Naive Bayes. Every value is trained on the training set, the value with the best hallucination-class F1 on the validation set is kept, and only that model is evaluated on the test set. All values tried are in `results/tuning_log.csv`.
- **Leakage prevention:** TF-IDF is fitted on training text only (inside the scikit-learn Pipeline), and loading stops if the same query-response pair appears in two splits.
- **Metrics:** accuracy, precision, recall and F1 for the hallucination class, macro-F1, ROC-AUC, PR-AUC, and confusion matrices.

## Project structure

```
src/
  inspect_data.py    dataset statistics and EDA figures
  create_split.py    stratified 70/15/15 split -> data/processed/
  data_utils.py      loads the splits, builds the QA split, leakage check
  models.py          the five models (plus the optional embedding model)
  evaluate.py        metrics and figures
  analysis.py        F1 by response length, error examples
  train.py           runs everything (python -m src.train)
data/
  processed/         train.csv, validation.csv, test.csv
  raw/               HaluEval JSON files (downloaded automatically)
results/
  summary.txt, metrics_test.csv, metrics_test.tex   main results table
  tuning_log.csv                                    validation F1 for every hyperparameter value
  predictions_test_*.csv                            every test example with each model's prediction
  top_features_*.csv                                strongest n-grams of logistic regression
  f1_by_length_*.csv                                F1 by response length
  error_examples_*.txt / .csv                       most confident errors
  run_config.json                                   seed, split source, package versions
  figures/                                          label balance, response lengths, model comparison, confusion matrices
```

## Reproducibility

The results in `results/` were produced with Python 3.9.6, scikit-learn 1.6.1 and pandas 2.3.3 (see `results/run_config.json`), with seed 42. Newer scikit-learn versions give identical general-query results; one QA row can differ by one or two examples because of solver differences.

## References and third-party software

- J. Li, X. Cheng, W. X. Zhao, J.-Y. Nie, and J.-R. Wen, "HaluEval: A large-scale hallucination evaluation benchmark for large language models," EMNLP 2023. Data: https://github.com/RUCAIBox/HaluEval
- F. Pedregosa et al., "Scikit-learn: Machine learning in Python," JMLR 12, 2011.
- W. McKinney, "Data structures for statistical computing in Python," Proc. SciPy 2010 (pandas).
- C. R. Harris et al., "Array programming with NumPy," Nature 585, 2020.
- J. D. Hunter, "Matplotlib: A 2D graphics environment," Computing in Science & Engineering 9(3), 2007.
- N. Reimers and I. Gurevych, "Sentence-BERT," EMNLP-IJCNLP 2019 (optional embedding model).
