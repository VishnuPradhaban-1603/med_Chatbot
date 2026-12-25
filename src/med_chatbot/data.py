"""File locations and data loading."""
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT = Path(__file__).resolve().parents[2]
MODEL_FILE = PROJECT / "models" / "symptom_model.pth"


def load_class_names():
    """Condition names, in the order of the model's outputs."""
    return (PROJECT / "data" / "class_names.txt").read_text().split("\n")[:24]


def load_advice():
    return json.loads((PROJECT / "data" / "advice.json").read_text())


def load_split():
    """Return (train, test). The saved model depends on this exact split."""
    df = pd.read_csv(PROJECT / "data" / "symptom2disease.csv")[["label", "text"]].drop_duplicates()
    return train_test_split(df, test_size=0.15, random_state=42)
