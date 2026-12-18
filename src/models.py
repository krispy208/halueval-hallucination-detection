"""Model definitions.

Each model is a scikit-learn Pipeline that takes raw text, so all models share the same
training and evaluation code. MODELS maps a name to (builder, values to try, parameter name);
the builder creates the pipeline for one hyperparameter value.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

SEED = 42


class LengthFeatures(BaseEstimator, TransformerMixin):
    """Features for the length baseline: log word count and log character count of the response."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        resp = [x.split(" RESPONSE: ", 1)[-1] for x in X]
        return np.array([[np.log1p(len(r.split())), np.log1p(len(r))] for r in resp])


# Cache so trying several C values does not re-encode the same texts.
_EMB_CACHE, _EMB_MODELS = {}, {}


class SentenceEmbedder(BaseEstimator, TransformerMixin):
    """Optional: sentence-transformer embeddings (needs the sentence-transformers package)."""

    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2", batch_size=64):
        self.model_name = model_name
        self.batch_size = batch_size

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        key = (self.model_name, hash(tuple(X)))
        if key not in _EMB_CACHE:
            if self.model_name not in _EMB_MODELS:
                from sentence_transformers import SentenceTransformer
                _EMB_MODELS[self.model_name] = SentenceTransformer(self.model_name)
            _EMB_CACHE[key] = _EMB_MODELS[self.model_name].encode(
                list(X), batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=True)
        return _EMB_CACHE[key]


def _tfidf():
    """TF-IDF on words and word pairs; it is fitted on training text only (inside the Pipeline)."""
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True, lowercase=True)


# class_weight="balanced" gives the rare hallucination class more weight during training.
# C = inverse regularization strength (smaller = stronger); alpha = Naive Bayes smoothing.
MODELS = {
    "majority": (
        lambda _: Pipeline([("clf", DummyClassifier(strategy="most_frequent"))]),
        [None], "none"),
    "length_only": (
        lambda C: Pipeline([("len", LengthFeatures()), ("scale", StandardScaler()),
                            ("clf", LogisticRegression(C=C, class_weight="balanced", max_iter=2000))]),
        [0.01, 0.1, 1, 10], "C"),
    "tfidf_logreg": (
        lambda C: Pipeline([("tfidf", _tfidf()),
                            ("clf", LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=SEED))]),
        [0.1, 0.3, 1, 3, 10, 30], "C"),
    "tfidf_svm": (
        lambda C: Pipeline([("tfidf", _tfidf()),
                            ("clf", LinearSVC(C=C, class_weight="balanced", random_state=SEED))]),
        [0.01, 0.03, 0.1, 0.3, 1, 3], "C"),
    "tfidf_nb": (
        lambda a: Pipeline([("tfidf", _tfidf()), ("clf", ComplementNB(alpha=a))]),
        [0.01, 0.03, 0.1, 0.3, 1.0], "alpha"),
    "embed_logreg": (
        lambda C: Pipeline([("emb", SentenceEmbedder()),
                            ("clf", LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=SEED))]),
        [0.1, 1, 10], "C"),
}

CORE_MODELS = ["majority", "length_only", "tfidf_logreg", "tfidf_svm", "tfidf_nb"]


def scores(pipe, X):
    """Score used for ROC-AUC / PR-AUC: probability if available, otherwise the SVM margin."""
    if hasattr(pipe, "predict_proba"):
        try:
            return pipe.predict_proba(X)[:, 1]
        except (AttributeError, IndexError):
            pass
    return pipe.decision_function(X)
