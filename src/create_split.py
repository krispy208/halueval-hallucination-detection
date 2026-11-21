"""
Create stratified train / validation / test splits for HaluEval.

Reads data/raw/general_data.json, renames the hallucination field, encodes a
numeric target, and writes CSVs under data/processed/. Does not train models.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# Resolve project paths relative to this file so the script works from any cwd.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "general_data.json"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Columns retained in the saved splits.
KEEP_COLUMNS = [
    "user_query",
    "chatgpt_response",
    "hallucination_label",
    "label",
]

RANDOM_STATE = 42


def print_split_summary(name: str, split_df: pd.DataFrame) -> None:
    """Print row count and class distribution for one split."""
    print(f"{name} rows: {len(split_df)}")
    print(f"{name} class distribution (label):")
    print(split_df["label"].value_counts().sort_index())
    print(f"{name} class percentages (label):")
    print((split_df["label"].value_counts(normalize=True).sort_index() * 100).round(2))
    print()


def main() -> None:
    # 7. Create data/processed if it does not exist.
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Load the HaluEval general-query JSON (newline-delimited records).
    df = pd.read_json(DATA_PATH, lines=True)

    # Rename the raw hallucination field to hallucination_label.
    df = df.rename(columns={"hallucination": "hallucination_label"})

    # Normalize label text, then map Yes -> 1 and No -> 0.
    df["hallucination_label"] = df["hallucination_label"].astype(str).str.strip().str.lower()
    label_map = {"yes": 1, "no": 0}
    unknown = sorted(set(df["hallucination_label"]) - set(label_map))
    if unknown:
        raise ValueError(f"Unexpected hallucination_label values: {unknown}")

    # 1. Convert hallucination_label to a numeric target column named label.
    df["label"] = df["hallucination_label"].map(label_map).astype(int)

    # Keep only the columns required for modeling / evaluation.
    df = df[KEEP_COLUMNS].copy()

    # 2–3. Stratified 70% / 15% / 15% split with random_state=42.
    # First carve out the 70% training set; the remaining 30% is split in half.
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=df["label"],
    )
    validation_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=temp_df["label"],
    )

    # 5. Save the three splits.
    train_path = PROCESSED_DIR / "train.csv"
    validation_path = PROCESSED_DIR / "validation.csv"
    test_path = PROCESSED_DIR / "test.csv"

    train_df.to_csv(train_path, index=False)
    validation_df.to_csv(validation_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"Saved training split to {train_path}")
    print(f"Saved validation split to {validation_path}")
    print(f"Saved test split to {test_path}")
    print()

    # 6. Print row counts and class distributions for each split.
    print_split_summary("train", train_df)
    print_split_summary("validation", validation_df)
    print_split_summary("test", test_df)


if __name__ == "__main__":
    main()
