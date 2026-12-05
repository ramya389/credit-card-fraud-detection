"""Generate a synthetic dataset with the same columns as Kaggle's creditcard.csv.
Only for testing the pipeline when you don't have the real data yet."""
import sys
import numpy as np
import pandas as pd

def make(n=60_000, fraud_rate=0.0035, seed=42, out="data/creditcard.csv"):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < fraud_rate).astype(int)
    X = rng.normal(size=(n, 28))
    shift = rng.normal(0, 1.5, size=28) * (rng.random(28) < 0.4)
    X[y == 1] += shift                      # fraud differs on some features
    df = pd.DataFrame(X, columns=[f"V{i}" for i in range(1, 29)])
    df.insert(0, "Time", np.sort(rng.uniform(0, 172_800, n)))
    df["Amount"] = np.where(y == 1, rng.lognormal(4.5, 1.4, n), rng.lognormal(3.5, 1.3, n)).round(2)
    df["Class"] = y
    df.to_csv(out, index=False)
    print(f"Wrote {out}: {n:,} rows, {y.sum()} frauds")

if __name__ == "__main__":
    make(out=sys.argv[1] if len(sys.argv) > 1 else "data/creditcard.csv")
