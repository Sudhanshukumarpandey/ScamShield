import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocessing import TextPreprocessor
from src.train import SEED


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "processed" / "cleaned_messages.csv"
SPLIT_DIR = ROOT / "data" / "processed"


def make_splits(source: Path = SOURCE, output_dir: Path = SPLIT_DIR) -> dict[str, int]:
    """Build a reproducible 70/15/15 split of the existing SMS dataset."""
    messages = pd.read_csv(source, keep_default_na=False)
    preprocessor = TextPreprocessor(use_stemming=True)
    if not preprocessor.use_stemming:
        raise RuntimeError("Install NLTK to match the existing predictor's preprocessing.")

    messages["processed_message"] = messages["message"].map(preprocessor.preprocess)
    keys = messages["processed_message"]
    # Exclude ambiguous inputs whose identical processed text has conflicting labels.
    label_counts = messages.groupby("processed_message")["label_encoded"].transform("nunique")
    messages = messages.loc[keys.ne("") & label_counts.eq(1)].drop_duplicates("processed_message")

    train, remainder = train_test_split(
        messages, test_size=0.30, stratify=messages["label_encoded"], random_state=SEED
    )
    validation, test = train_test_split(
        remainder, test_size=0.50, stratify=remainder["label_encoded"], random_state=SEED
    )
    splits = {"train": train, "val": validation, "test": test}
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        rows.to_csv(output_dir / f"{name}.csv", index=False, lineterminator="\n")
    return {name: len(rows) for name, rows in splits.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the ScamShield SMS baseline splits.")
    parser.add_argument("--output-dir", type=Path, default=SPLIT_DIR)
    args = parser.parse_args()
    print(make_splits(output_dir=args.output_dir))
