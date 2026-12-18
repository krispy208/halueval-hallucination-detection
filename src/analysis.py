"""Extra analysis on the saved test predictions: F1 by response length and error examples."""
import os

import pandas as pd
from sklearn.metrics import f1_score

LENGTH_MODELS = ["length_only", "tfidf_logreg", "tfidf_svm", "tfidf_nb"]


def f1_by_length(preds, mode="query+response"):
    """F1 of each model on short, medium and long responses (three equal-sized groups)."""
    p = preds.copy()
    p["length_bucket"] = pd.qcut(p["resp_words"], q=3, labels=["short", "medium", "long"], duplicates="drop")
    rows = []
    for bucket, g in p.groupby("length_bucket", observed=True):
        row = {"bucket": bucket, "n": len(g), "min_words": g["resp_words"].min(),
               "max_words": g["resp_words"].max(), "halluc_rate": round(g["label"].mean(), 3)}
        for m in LENGTH_MODELS:
            col = f"pred_{m}_{mode}"
            if col in g:
                row[f"f1_{m}"] = round(f1_score(g["label"], g[col], zero_division=0), 3)
        rows.append(row)
    return pd.DataFrame(rows)


def error_examples(preds, model="tfidf_logreg", mode="query+response", n=10):
    """The n most confident missed hallucinations and the n most confident false alarms."""
    pred, score = preds[f"pred_{model}_{mode}"], preds[f"score_{model}_{mode}"]
    base = preds.assign(score=score)[["id", "label", "score", "resp_words", "query", "response"]]
    fn = base[(preds["label"] == 1) & (pred == 0)].sort_values("score").head(n).assign(error="false_negative")
    fp = base[(preds["label"] == 0) & (pred == 1)].sort_values("score", ascending=False).head(n).assign(error="false_positive")
    return pd.concat([fn, fp], ignore_index=True)[["error", "id", "label", "score", "resp_words", "query", "response"]]


def write_error_text(errors, subset, model, mode, path):
    """Write the error examples as readable text."""
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"HaluEval-{subset}: most confident errors of {model} ({mode})\n\n")
        for kind, title in [("false_negative", "MISSED HALLUCINATIONS (true = hallucinated, predicted = OK)"),
                            ("false_positive", "FALSE ALARMS (true = OK, predicted = hallucinated)")]:
            f.write("=" * 90 + f"\n{title}\n" + "=" * 90 + "\n\n")
            for _, r in errors[errors["error"] == kind].iterrows():
                f.write(f"[{r['id']}] score={r['score']:+.3f}  words={r['resp_words']}\n")
                f.write(f"Q: {r['query']}\nA: {r['response']}\n\n" + "-" * 90 + "\n\n")


def run_analysis(subsets, out_dir="results", model="tfidf_logreg", mode="query+response"):
    """Create f1_by_length_*.csv and error_examples_*.csv/.txt in results/."""
    for subset in subsets:
        preds = pd.read_csv(os.path.join(out_dir, f"predictions_test_{subset}.csv"), keep_default_na=False)
        f1_by_length(preds, mode).to_csv(os.path.join(out_dir, f"f1_by_length_{subset}.csv"), index=False)
        if f"pred_{model}_{mode}" in preds:
            errors = error_examples(preds, model, mode)
            errors.to_csv(os.path.join(out_dir, f"error_examples_{subset}.csv"), index=False)
            write_error_text(errors, subset, model, mode, os.path.join(out_dir, f"error_examples_{subset}.txt"))
