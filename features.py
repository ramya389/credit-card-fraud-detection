import numpy as np
import pandas as pd

V_COLS = [f"V{i}" for i in range(1, 29)]
FEATURES = V_COLS + ["Amount_log", "Hour"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Raw columns (Time, V1..V28, Amount) -> model features."""
    out = df.copy()
    out["Amount_log"] = np.log1p(out["Amount"])
    out["Hour"] = (out["Time"] // 3600) % 24
    return out[FEATURES]
