"""
CS 441 Final Project - Step 2: evaluate the Kaggle-trained models on the
SELF-COLLECTED real-world set (eval_realworld.csv).

This is the actual final evaluation required by the assignment: the test data
is curated by the student from real online narratives, not a prepared ML
dataset. Train = Kaggle (allowed). Test = this hand-coded set.

Run (after you fill eval_coding_template.csv and save it as eval_realworld.csv):
    python3 02_eval_realworld.py
"""

import json
import pickle
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix,
)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
MODELS = ROOT / "models"
EVAL = ROOT / "eval_realworld.csv"

meta = json.loads((MODELS / "reduced_meta.json").read_text())
COST_FN, COST_FP = meta["cost_fn"], meta["cost_fp"]
FEATURES = meta["reduced_features"]


def load_eval():
    if not EVAL.exists():
        sys.exit(f"Missing {EVAL}. Fill eval_coding_template.csv, save it as "
                 f"eval_realworld.csv, then rerun.")
    df = pd.read_csv(EVAL)
    df = df[~df["source_url"].astype(str).str.contains("EXAMPLE", na=False)]
    if "tenure_months" in df.columns:
        df = df.rename(columns={"tenure_months": "tenure"})
    for c in ["tenure", "MonthlyCharges"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["Contract", "InternetService", "TechSupport"]:
        df[c] = df[c].replace("", np.nan)
    df = df[df["Churn"].isin(["Yes", "No"])].copy()
    df["y"] = (df["Churn"] == "Yes").astype(int)
    return df


def ev(name, y, pred, proba):
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    auc = np.nan
    if proba is not None and len(set(y)) == 2:
        auc = roc_auc_score(y, proba)
    return {
        "model": name,
        "n": len(y),
        "churn_rate": float(np.mean(y)),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": auc,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "business_cost": fn * COST_FN + fp * COST_FP,
    }


def main():
    df = load_eval()
    print(f"loaded {len(df)} coded cases | churn rate {df['y'].mean():.3f} "
          f"({int(df['y'].sum())} churn / {int((1-df['y']).sum())} stay)")
    if len(df) < 20:
        print("WARNING: fewer than 20 cases. Collect more for a meaningful eval.")

    X = df[FEATURES]
    y = df["y"].values

    rows = []
    for key, label in [("logreg_balanced", "LogReg (balanced)"),
                        ("tree_balanced", "DecisionTree (balanced)")]:
        with open(MODELS / f"reduced_{key}.pkl", "rb") as f:
            pipe = pickle.load(f)
        proba = pipe.predict_proba(X)[:, 1]
        pred = (proba >= 0.5).astype(int)
        rows.append(ev(label + " @0.50", y, pred, proba))
        # also a recall-oriented threshold
        pred55 = (proba >= 0.40).astype(int)
        rows.append(ev(label + " @0.40", y, pred55, proba))

    res = pd.DataFrame(rows).set_index("model")
    res.round(4).to_csv(OUT / "realworld_metrics.csv")
    print("\n== Real-world self-collected evaluation ==")
    print(res.round(3).to_string())
    print("\nsaved -> out/realworld_metrics.csv")

    # Compare Kaggle-internal (reduced) vs real-world for the balanced LR
    try:
        kag = pd.read_csv(OUT / "kaggle_metrics_reduced.csv").set_index("model")
        klr = kag.loc["LogReg (balanced)"]
        rlr = res.loc["LogReg (balanced) @0.50"]
        comp = pd.DataFrame({
            "Kaggle test (reduced)": [klr["recall"], klr["precision"], klr["f1"], klr["roc_auc"]],
            "Real-world (self-collected)": [rlr["recall"], rlr["precision"], rlr["f1"], rlr["roc_auc"]],
        }, index=["recall", "precision", "f1", "roc_auc"])
        comp.round(3).to_csv(OUT / "shift_comparison.csv")
        ax = comp.plot(kind="bar", figsize=(7, 4.5),
                       color=["#2563eb", "#dc2626"])
        ax.set_title("Balanced LogReg: Kaggle test vs self-collected real-world")
        ax.set_ylim(0, 1)
        ax.set_ylabel("score")
        plt.xticks(rotation=0)
        plt.tight_layout()
        plt.savefig(OUT / "shift_comparison.png", dpi=130)
        print("saved -> out/shift_comparison.png (distribution-shift story)")
    except Exception as e:
        print("comparison skipped:", e)


if __name__ == "__main__":
    main()
