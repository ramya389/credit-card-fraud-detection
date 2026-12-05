"""Train and compare Logistic Regression, Random Forest and XGBoost for fraud detection.

Usage:
    python train.py --csv data/creditcard.csv
"""
import argparse
import json
import sqlite3
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.db import build_database, run_query, load_queries
from src.features import add_features

ROOT = Path(__file__).resolve().parent
SEED = 42


def get_models(pos_weight: float) -> dict:
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED)),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, class_weight="balanced_subsample",
            n_jobs=-1, random_state=SEED),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric="aucpr",
            n_jobs=-1, random_state=SEED),
    }


def best_threshold(y, proba, fn_cost, fp_cost):
    """Pick the probability cutoff that minimises business cost on validation data."""
    ts = np.unique(np.quantile(proba, np.linspace(0.5, 0.9999, 400)))
    costs = []
    for t in ts:
        pred = proba >= t
        fn = np.sum((y == 1) & ~pred)
        fp = np.sum((y == 0) & pred)
        costs.append(fn * fn_cost + fp * fp_cost)
    return float(ts[int(np.argmin(costs))])


def metrics(y, proba, t):
    pred = (proba >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(t), 4),
        "precision": round(precision_score(y, pred, zero_division=0), 4),
        "recall": round(recall_score(y, pred), 4),
        "f1": round(f1_score(y, pred), 4),
        "pr_auc": round(average_precision_score(y, proba), 4),
        "roc_auc": round(roc_auc_score(y, proba), 4),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def main(args):
    db = str(ROOT / "data" / "fraud.db")
    if args.csv:
        build_database(args.csv, db)

    # ---- SQL-driven EDA ----
    for name in ["class_balance", "fraud_by_hour", "fraud_by_amount_bucket", "amount_stats_by_class"]:
        df = run_query(db, name)
        print(f"\n[SQL] {name}\n{df.to_string(index=False)}")
        df.to_csv(ROOT / "reports" / f"eda_{name}.csv", index=False)

    # ---- Load data via SQL ----
    with sqlite3.connect(db) as con:
        raw = pd.read_sql_query(load_queries()["training_data"], con)
    X, y = add_features(raw), raw["Class"].values

    # Stratified split: train / validation (model + threshold selection) / test (final report)
    X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    X_tr, X_val, y_tr, y_val = train_test_split(X_tmp, y_tmp, test_size=0.2, stratify=y_tmp, random_state=SEED)
    pos_weight = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    print(f"\nTrain {len(y_tr):,} | Val {len(y_val):,} | Test {len(y_test):,} | fraud rate {y.mean():.4%}")

    # ---- Train + select on validation ----
    fitted, val_scores = {}, {}
    for name, model in get_models(pos_weight).items():
        model.fit(X_tr, y_tr)
        fitted[name] = model
        val_scores[name] = average_precision_score(y_val, model.predict_proba(X_val)[:, 1])
        print(f"  {name:20s} val PR-AUC = {val_scores[name]:.4f}")
    best = max(val_scores, key=val_scores.get)
    print(f"\nBest model on validation PR-AUC: {best}")

    # ---- Final evaluation on held-out test set ----
    results = {}
    plt.figure(figsize=(7, 5))
    for name, model in fitted.items():
        val_p = model.predict_proba(X_val)[:, 1]
        t = best_threshold(y_val, val_p, args.fn_cost, args.fp_cost)
        test_p = model.predict_proba(X_test)[:, 1]
        results[name] = {"default_0.5": metrics(y_test, test_p, 0.5),
                         "cost_tuned": metrics(y_test, test_p, t)}
        p, r, _ = precision_recall_curve(y_test, test_p)
        plt.plot(r, p, label=f"{name} (AP={results[name]['cost_tuned']['pr_auc']:.3f})")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall curves (test set)")
    plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(ROOT / "reports" / "pr_curves.png", dpi=130); plt.close()

    print("\n=== TEST RESULTS (cost-tuned threshold) ===")
    print(pd.DataFrame({k: v["cost_tuned"] for k, v in results.items()}).T.to_string())
    print("\n=== TEST RESULTS (default 0.5 threshold) ===")
    print(pd.DataFrame({k: v["default_0.5"] for k, v in results.items()}).T.to_string())

    # ---- Feature importance of the best tree model ----
    tree = fitted["XGBoost"] if best == "XGBoost" else fitted["Random Forest"]
    imp = pd.Series(tree.feature_importances_, index=X.columns).sort_values(ascending=False).head(15)
    imp.iloc[::-1].plot.barh(figsize=(6, 5), title="Top features"); plt.tight_layout()
    plt.savefig(ROOT / "reports" / "feature_importance.png", dpi=130); plt.close()

    # ---- Save best model + threshold ----
    t_best = results[best]["cost_tuned"]["threshold"]
    joblib.dump({"model": fitted[best], "threshold": t_best, "name": best}, ROOT / "models" / "best_model.joblib")
    (ROOT / "reports" / "results.json").write_text(json.dumps({"best": best, "results": results}, indent=2))
    print(f"\nSaved models/best_model.joblib ({best}, threshold={t_best})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="path to creditcard.csv (loaded into SQLite). Omit to reuse existing DB.")
    ap.add_argument("--fn-cost", type=float, default=100.0, help="cost of a missed fraud")
    ap.add_argument("--fp-cost", type=float, default=5.0, help="cost of a false alarm")
    main(ap.parse_args())
