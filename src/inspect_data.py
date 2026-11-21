"""
Exploratory inspection of the HaluEval general-query dataset.

Loads raw JSON, prints basic structure and label balance stats, and
saves simple diagnostic plots under results/figures/.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# Resolve project paths relative to this file so the script works from any cwd.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "general_data.json"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"


def main() -> None:
    # Ensure the figures directory exists before we save plots.
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load the HaluEval general-query JSON (newline-delimited records).
    df = pd.read_json(DATA_PATH, lines=True)

    # Align with project naming: treat the raw "hallucination" field as the label.
    if "hallucination" in df.columns and "hallucination_label" not in df.columns:
        df = df.rename(columns={"hallucination": "hallucination_label"})

    # 2. Print the number of rows and columns.
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")
    print()

    # 3. Print the column names.
    print("Column names:")
    print(list(df.columns))
    print()

    # 4. Print the first three records.
    print("First three records:")
    print(df.head(3).to_string())
    print()

    # 5. Print missing-value counts for every column.
    print("Missing-value counts:")
    print(df.isna().sum())
    print()

    # 6. Print the number of duplicate rows.
    # Convert list-valued cells (e.g. hallucination_spans) to strings so they are hashable.
    n_duplicates = int(df.astype(str).duplicated().sum())
    print(f"Duplicate rows: {n_duplicates}")
    print()

    # 7. Print value counts and percentages for hallucination_label.
    label_counts = df["hallucination_label"].value_counts(dropna=False)
    label_pcts = df["hallucination_label"].value_counts(normalize=True, dropna=False) * 100
    print("hallucination_label value counts:")
    print(label_counts)
    print()
    print("hallucination_label percentages:")
    print(label_pcts.round(2))
    print()

    # 8. Create a response_length column (word count of chatgpt_response).
    df["response_length"] = (
        df["chatgpt_response"]
        .fillna("")
        .astype(str)
        .str.split()
        .str.len()
    )

    # 9. Print summary statistics for response_length.
    print("response_length summary statistics:")
    print(df["response_length"].describe())
    print()

    # 10. Save a label-balance bar plot.
    fig, ax = plt.subplots(figsize=(6, 4))
    label_counts.plot(kind="bar", ax=ax, color=["steelblue", "salmon"])
    ax.set_title("Hallucination Label Balance")
    ax.set_xlabel("hallucination_label")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    label_balance_path = FIGURES_DIR / "label_balance.png"
    fig.savefig(label_balance_path, dpi=150)
    plt.close(fig)
    print(f"Saved label-balance plot to {label_balance_path}")

    # 11. Save a response-length histogram.
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df["response_length"], bins=40, color="steelblue", edgecolor="white")
    ax.set_title("ChatGPT Response Length Distribution")
    ax.set_xlabel("response_length (words)")
    ax.set_ylabel("Frequency")
    fig.tight_layout()
    response_lengths_path = FIGURES_DIR / "response_lengths.png"
    fig.savefig(response_lengths_path, dpi=150)
    plt.close(fig)
    print(f"Saved response-length histogram to {response_lengths_path}")


if __name__ == "__main__":
    main()
