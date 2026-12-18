"""Data loading for HaluEval.

- general subset: reads the team split in data/processed/ (made by src/create_split.py).
- qa subset: builds a 70/15/15 split in which both answers to a question stay together.
Every split is returned as a DataFrame with columns id, query, response, label (1 = hallucinated).
"""
import json
import os
import urllib.request

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
RAW_URL = "https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/{name}.json"
RAW_FILES = {"general": "general_data", "qa": "qa_data"}
SPLITS = ("train", "val", "test")
COLUMNS = ["id", "query", "response", "label"]


def _read_json_records(path):
    """Read a HaluEval file (JSON Lines, or a plain JSON list)."""
    with open(path, encoding="utf-8") as f:
        text = f.read().strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def load_raw(subset, raw_dir="data/raw"):
    """Return the raw records, downloading the file from the HaluEval GitHub repo if needed."""
    os.makedirs(raw_dir, exist_ok=True)
    path = os.path.join(raw_dir, f"{RAW_FILES[subset]}.json")
    if not os.path.exists(path):
        print(f"Downloading HaluEval '{subset}' data ...")
        urllib.request.urlretrieve(RAW_URL.format(name=RAW_FILES[subset]), path)
    return _read_json_records(path)


def raw_to_frame(subset, records):
    """Convert raw records to rows. Each QA question gives two rows: right answer (0) and hallucinated answer (1)."""
    if subset == "general":
        df = pd.DataFrame({
            # Raw HaluEval "ID" is not unique, so row position is used as the id.
            "id": [f"gen{i}" for i in range(len(records))],
            "query": [r["user_query"] for r in records],
            "response": [r["chatgpt_response"] for r in records],
            "label": [1 if str(r["hallucination"]).strip().lower() == "yes" else 0 for r in records],
        })
        df["group"] = df["id"]
        return df

    rows = []
    # 'group' = question number, so both answers of a question can be kept in the same split.
    for i, r in enumerate(records):
        rows.append({"id": f"qa{i}_right", "query": r["question"], "response": r["right_answer"], "label": 0, "group": i})
        rows.append({"id": f"qa{i}_hallu", "query": r["question"], "response": r["hallucinated_answer"], "label": 1, "group": i})
    return pd.DataFrame(rows)


def make_temp_split(subset, raw_dir="data/raw", seed=SEED):
    """70/15/15 split: stratified by label (general) or by question group (qa)."""
    df = raw_to_frame(subset, load_raw(subset, raw_dir))
    if subset == "general":
        train, rest = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=seed)
        val, test = train_test_split(rest, test_size=0.50, stratify=rest["label"], random_state=seed)
    else:
        # Split question ids, not rows, so no question appears in two splits.
        groups = df["group"].unique()
        g_train, g_rest = train_test_split(groups, test_size=0.30, random_state=seed)
        g_val, g_test = train_test_split(g_rest, test_size=0.50, random_state=seed)
        train, val, test = (df[df["group"].isin(g)] for g in (g_train, g_val, g_test))
    return {name: part[COLUMNS].reset_index(drop=True) for name, part in zip(SPLITS, (train, val, test))}


PROCESSED_DIR = "data/processed"
PROCESSED_FILES = {"train": "train.csv", "val": "validation.csv", "test": "test.csv"}
TEAM_COLUMNS = {"user_query": "query", "chatgpt_response": "response"}


# The official general split comes from the team's src/create_split.py (data/processed/).
def _load_team_general_split(raw_dir="data/raw"):
    """Read data/processed/*.csv; if missing, download the raw data and run create_split.py first."""
    # Always make sure the raw file exists, so src/inspect_data.py and src/create_split.py also work.
    load_raw("general", raw_dir)
    paths = {s: os.path.join(PROCESSED_DIR, f) for s, f in PROCESSED_FILES.items()}
    if not all(os.path.exists(p) for p in paths.values()):
        if not os.path.exists(os.path.join("src", "create_split.py")):
            return None
        import subprocess, sys
        print("data/processed/ not found -> running src/create_split.py ...")
        subprocess.run([sys.executable, os.path.join("src", "create_split.py")], check=True,
                       stdout=subprocess.DEVNULL)
    splits = {}
    for s, p in paths.items():
        df = pd.read_csv(p, keep_default_na=False).rename(columns=TEAM_COLUMNS)
        df.insert(0, "id", [f"{s}{i}" for i in range(len(df))])
        splits[s] = df[COLUMNS]
    return splits


def load_splits(subset, split_dir="data/splits", raw_dir="data/raw"):
    """Return ({'train', 'val', 'test'} DataFrames, description of where the split came from)."""
    splits = _load_team_general_split(raw_dir) if subset == "general" else None
    if splits is not None:
        source = "official team split (data/processed/, src/create_split.py)"
    elif subset == "qa":
        splits = make_temp_split(subset, raw_dir)
        source = "split built by src/data_utils.py (seed 42, 70/15/15, grouped by question)"
    else:
        splits = make_temp_split(subset, raw_dir)
        source = "TEMPORARY split (src/create_split.py not found) - use the team split for final runs"

    for s, df in splits.items():
        missing = set(COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"{subset}_{s} is missing columns: {missing}")
        df["label"] = df["label"].astype(int)
        df["query"] = df["query"].astype(str)
        df["response"] = df["response"].astype(str)

    _check_no_leakage(splits)
    print(f"[{subset}] {source}")
    for s, df in splits.items():
        print(f"   {s:5s}: {len(df):6,d} rows | hallucinated = {df['label'].mean():.1%}")
    return splits, source


def _check_no_leakage(splits):
    """Stop if the same (query, response) pair appears in two different splits."""
    keys = {s: set(zip(df["query"], df["response"])) for s, df in splits.items()}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap = keys[a] & keys[b]
        assert not overlap, f"{len(overlap)} identical (query, response) pairs appear in both {a} and {b}!"


def build_text(df, input_mode):
    """Classifier input: the response only, or 'QUERY: ... RESPONSE: ...'."""
    if input_mode == "response":
        return df["response"].tolist()
    if input_mode == "query+response":
        return ("QUERY: " + df["query"] + " RESPONSE: " + df["response"]).tolist()
    raise ValueError(f"Unknown input_mode: {input_mode}")


def response_length(df):
    """Number of words in each response."""
    return np.array([len(r.split()) for r in df["response"]])
