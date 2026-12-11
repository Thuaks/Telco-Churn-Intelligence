"""Loading and splitting. The one place that decides what the model may see."""
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C


def load_customers(path=C.DATA_CSV) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run scripts/generate_data.py first.")
    df = pd.read_csv(path, encoding="utf-8")
    missing = set(C.FEATURES + [C.ID_COL, C.TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset lacks columns: {sorted(missing)}")
    return df


def split(df: pd.DataFrame):
    """80/20 stratified split. The test part is touched once, at the very end."""
    return train_test_split(df, test_size=0.20, random_state=C.SEED, stratify=df[C.TARGET])
