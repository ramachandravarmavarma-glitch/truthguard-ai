import os
# Attempt to import pandas; fall back to polars if pandas is unavailable (e.g., on Python 3.13 without wheels)
try:
    import pandas as pd
except Exception:
    import polars as pd  # type: ignore
from typing import Tuple, List

ALLOWED_LABELS = {"0": 0, "1": 1, "real": 0, "fake": 1, "true": 0, "false": 1}

def _is_string_dtype(series) -> bool:
    try:
        return series.dtype == 'object' or str(series.dtype).startswith('string') or str(series.dtype).startswith('str')
    except Exception:
        return False


def _detect_text_column(df: pd.DataFrame) -> str:
    """Return the first column that looks like text content.
    Preference order: 'text', 'content', 'headline', 'title'."""
    for col in ["text", "content", "headline", "title"]:
        if col in df.columns:
            return col
    # fallback to first string/object column
    for col in df.columns:
        if _is_string_dtype(df[col]):
            return col
    raise ValueError("No suitable text column found in dataset")

def _detect_label_column(df: pd.DataFrame) -> str:
    """Return the column that appears to contain labels.
    Preference order: 'label', 'class', 'target'."""
    for col in ["label", "class", "target"]:
        if col in df.columns:
            return col
    raise ValueError("No label column found in dataset")

def _normalize_label(value) -> int:
    """Normalize various label representations to 0 (real) or 1 (fake)."""
    if pd.isna(value):
        raise ValueError("Missing label value")
    s = str(value).strip().lower()
    if s in ALLOWED_LABELS:
        return ALLOWED_LABELS[s]
    raise ValueError(f"Unrecognized label: {value}")

def load_and_clean_dataset(csv_path: str) -> pd.DataFrame:
    """Load a CSV dataset, validate, combine title+text if needed, and return a cleaned DataFrame.

    The returned DataFrame has exactly two columns:
    - 'text'   : cleaned combined text string
    - 'label'  : integer 0 (real) or 1 (fake)
    """
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")
    df = pd.read_csv(csv_path)

    # Basic validation
    if df.empty:
        raise ValueError("Dataset is empty")

    # Detect columns
    text_col = _detect_text_column(df)
    label_col = _detect_label_column(df)

    # Combine title and text if both exist and are different
    if "title" in df.columns and text_col != "title":
        df["combined"] = df["title"].astype(str) + " " + df[text_col].astype(str)
        text_series = df["combined"]
    else:
        text_series = df[text_col]

    # Clean text (basic stripping) – heavy cleaning is done later in preprocessing
    cleaned_text = text_series.fillna("").astype(str)

    # Normalize labels
    df["norm_label"] = df[label_col].apply(_normalize_label)

    # Drop rows with empty text after cleaning
    mask = cleaned_text.str.strip().ne("")
    cleaned_text = cleaned_text[mask]
    labels = df.loc[mask, "norm_label"]

    # Remove duplicates based on text content
    final_df = pd.DataFrame({"text": cleaned_text, "label": labels})
    final_df.drop_duplicates(subset=["text"], inplace=True)
    final_df.reset_index(drop=True, inplace=True)
    return final_df

def dataset_statistics(df: pd.DataFrame) -> dict:
    """Return basic statistics about a cleaned dataset."""
    total = len(df)
    real = (df["label"] == 0).sum()
    fake = (df["label"] == 1).sum()
    avg_len = df["text"].apply(lambda x: len(x.split())).mean()
    return {
        "total_records": total,
        "real_records": int(real),
        "fake_records": int(fake),
        "average_word_count": float(avg_len),
    }
