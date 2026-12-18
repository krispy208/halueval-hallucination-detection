"""Train, tune and evaluate all models on HaluEval.

Run from the repository root:   python -m src.train
Protocol for every model: fit on train -> pick the hyperparameter with the best
hallucination-class F1 on validation -> evaluate that model once on test.
All outputs are written to results/ (figures in results/figures/).
"""
import argparse
import json
import os
import platform
import time

import numpy as np
import pandas as pd
import sklearn

from src.analysis import run_analysis
from src.data_utils import SEED, build_text, load_splits, response_length
from src.evaluate import compute_metrics, plot_confusion, plot_model_comparison
from src.models import CORE_MODELS, MODELS, scores

INPUT_MODES = ["response", "query+response"]


def tune_and_test(name, X_tr, y_tr, X_va, y_va, X_te, y_te, tuning_log, tag):
    """Try every hyperparameter value, keep the best on validation, then score it once on test."""
    builder, grid, pname = MODELS[name]
    best = None
    for p in grid:
        pipe = builder(p).fit(X_tr, y_tr)
        val = compute_metrics(y_va, pipe.predict(X_va), scores(pipe, X_va))
        tuning_log.append({**tag, "model": name, "param": pname, "value": p, "val_f1": val["f1"],
                           "val_pr_auc": val["pr_auc"]})
        if best is None or val["f1"] > best[1]["f1"]:
            best = (p, val, pipe)
    p, val, pipe = best
    t0 = time.perf_counter()
    pred, score = pipe.predict(X_te), scores(pipe, X_te)
    test = compute_metrics(y_te, pred, score)
    test["predict_ms_per_1k"] = (time.perf_counter() - t0) / len(X_te) * 1e6
    return pipe, p, pname, val, test, pred, score


def top_features(pipe, k=25):
    """The k n-grams with the largest positive and negative logistic-regression weights."""
    vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    names, coef = np.array(vec.get_feature_names_out()), clf.coef_[0]
    order = np.argsort(coef)
    return pd.DataFrame({
        "hallucinated_ngram": names[order[::-1][:k]], "hallucinated_weight": coef[order[::-1][:k]].round(3),
        "not_halluc_ngram": names[order[:k]], "not_halluc_weight": coef[order[:k]].round(3),
    })


def run(subsets, inputs, models, out_dir="results"):
    """Run every model on every subset and input setting, and save all results."""
    os.makedirs(out_dir, exist_ok=True)
    rows, tuning_log, sources = [], [], {}

    for subset in subsets:
        splits, sources[subset] = load_splits(subset)
        tr, va, te = splits["train"], splits["val"], splits["test"]
        y_tr, y_va, y_te = (d["label"].values for d in (tr, va, te))
        preds = te[["id", "query", "response", "label"]].copy()
        preds["resp_words"] = response_length(te)

        for mode in inputs:
            X_tr, X_va, X_te = (build_text(d, mode) for d in (tr, va, te))
            for name in models:
                tag = {"subset": subset, "input": mode}
                print(f"  -> {subset:7s} | {mode:14s} | {name}")
                pipe, p, pname, val, test, pred, score = tune_and_test(
                    name, X_tr, y_tr, X_va, y_va, X_te, y_te, tuning_log, tag)
                rows.append({**tag, "model": name, "best_param": f"{pname}={p}",
                             "val_f1": round(val["f1"], 4), **{k: (round(v, 4) if isinstance(v, float) else v)
                                                               for k, v in test.items()}})
                preds[f"pred_{name}_{mode}"] = pred
                preds[f"score_{name}_{mode}"] = np.round(score, 4)
                if name == "tfidf_logreg" and mode == "query+response":
                    top_features(pipe).to_csv(os.path.join(out_dir, f"top_features_{subset}.csv"), index=False)

        preds.to_csv(os.path.join(out_dir, f"predictions_test_{subset}.csv"), index=False)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "metrics_test.csv"), index=False)
    pd.DataFrame(tuning_log).to_csv(os.path.join(out_dir, "tuning_log.csv"), index=False)

    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    for subset in subsets:
        d = df[df["subset"] == subset]
        # Confusion matrix of the best learned model, chosen by validation F1 (not test).
        cand = d[~d["model"].isin(["majority", "length_only"])]
        best = (cand if len(cand) else d).sort_values("val_f1", ascending=False).iloc[0]
        p = pd.read_csv(os.path.join(out_dir, f"predictions_test_{subset}.csv"))
        plot_confusion(p["label"], p[f"pred_{best['model']}_{best['input']}"],
                       f"{subset}: {best['model']} ({best['input']})",
                       os.path.join(fig_dir, f"confusion_matrix_{subset}.png"))
        plot_model_comparison(df, subset, os.path.join(fig_dir, f"model_comparison_{subset}.png"))

    run_analysis(subsets, out_dir)
    cols = ["subset", "input", "model", "best_param", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    df[cols].to_latex(os.path.join(out_dir, "metrics_test.tex"), index=False, float_format="%.3f")
    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write(df[cols].to_string(index=False) + "\n")

    config = {"seed": SEED, "split_source": sources, "subsets": subsets, "inputs": inputs, "models": models,
              "grids": {m: MODELS[m][1] for m in models}, "selection": "best validation F1 (hallucination class)",
              "python": platform.python_version(), "sklearn": sklearn.__version__, "pandas": pd.__version__}
    with open(os.path.join(out_dir, "run_config.json"), "w") as f:
        json.dump(config, f, indent=2)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsets", nargs="+", default=["general", "qa"], choices=["general", "qa"])
    ap.add_argument("--inputs", nargs="+", default=INPUT_MODES, choices=INPUT_MODES)
    ap.add_argument("--embeddings", action="store_true", help="also run the optional embedding model")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    models = CORE_MODELS + (["embed_logreg"] if a.embeddings else [])
    df = run(a.subsets, a.inputs, models, a.out)
    cols = ["subset", "input", "model", "best_param", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    print("\n" + df[cols].to_string(index=False))
