"""
CS 441 Final Project - Telco Customer Churn
Step 1: Train + evaluate on the Kaggle IBM Telco set.

Training on Kaggle is allowed by the assignment ("You may use any resource for
training"). The FINAL evaluation set is NOT this Kaggle test split -- that comes
later from self-collected real-world data (see 02_eval_realworld.py).

This script:
  - cleans the Telco data
  - trains a trivial baseline, logistic regression, and a depth-limited
    decision tree (each with and without class weighting)
  - reports accuracy / precision / recall / F1 / ROC-AUC / confusion matrix /
    business cost on a held-out stratified 20% Kaggle test split
  - does 5-fold CV for tree-depth tuning
  - dumps interpretability artifacts (LR coefficients, tree rules)
  - trains + pickles REDUCED-feature pipelines (5 transferable features) so the
    same models can later be scored on the self-collected set
"""

import json
import pickle
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")  # quiet spurious matmul/convergence noise

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve,
)

RANDOM_STATE = 441
COST_FN = 500   # cost of a missed churner (false negative)
COST_FP = 50    # cost of a false alarm (false positive)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "telco_churn.csv"
OUT = ROOT / "out"
MODELS = ROOT / "models"
OUT.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

# Features that can realistically be hand-coded from a real-world churn
# narrative (ISP / home-service review or forum post).
REDUCED_FEATURES = ["tenure", "MonthlyCharges", "Contract",
                    "InternetService", "TechSupport"]
REDUCED_NUM = ["tenure", "MonthlyCharges"]
REDUCED_CAT = ["Contract", "InternetService", "TechSupport"]


def load_clean():
    df = pd.read_csv(DATA)
    # TotalCharges has blank strings for tenure==0 customers.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    df = df.drop(columns=["customerID"])
    df["y"] = (df["Churn"] == "Yes").astype(int)
    df = df.drop(columns=["Churn"])
    return df


def make_preprocessor(num_cols, cat_cols):
    num = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("oh", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", num, num_cols),
        ("cat", cat, cat_cols),
    ])


def metrics_row(name, y_true, y_pred, y_proba):
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    cost = fn * COST_FN + fp * COST_FP
    return {
        "model": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba) if y_proba is not None else np.nan,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "business_cost": cost,
    }


def build_models(preprocessor):
    return {
        "Trivial (always No)": Pipeline([
            ("prep", preprocessor),
            ("clf", DummyClassifier(strategy="most_frequent")),
        ]),
        "LogReg": Pipeline([
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ]),
        "LogReg (balanced)": Pipeline([
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                       random_state=RANDOM_STATE)),
        ]),
        "DecisionTree (d=5)": Pipeline([
            ("prep", preprocessor),
            ("clf", DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE)),
        ]),
        "DecisionTree (d=5, balanced)": Pipeline([
            ("prep", preprocessor),
            ("clf", DecisionTreeClassifier(max_depth=5, class_weight="balanced",
                                           random_state=RANDOM_STATE)),
        ]),
    }


def proba_of(pipe, X):
    try:
        return pipe.predict_proba(X)[:, 1]
    except Exception:
        return None


def run_block(df, feat_cols, num_cols, cat_cols, tag):
    X = df[feat_cols]
    y = df["y"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)

    print(f"\n==== {tag} | train {X_tr.shape} test {X_te.shape} "
          f"| train churn {y_tr.mean():.3f} test churn {y_te.mean():.3f} ====")

    pre = make_preprocessor(num_cols, cat_cols)
    models = build_models(pre)

    rows = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    for name, pipe in models.items():
        # 5-fold CV recall on the TRAIN split (model selection signal)
        try:
            cv_recall = cross_val_score(pipe, X_tr, y_tr, cv=cv,
                                        scoring="recall").mean()
        except Exception:
            cv_recall = np.nan
        pipe.fit(X_tr, y_tr)
        y_pred = pipe.predict(X_te)
        y_proba = proba_of(pipe, X_te)
        row = metrics_row(name, y_te, y_pred, y_proba)
        row["cv_recall_train"] = cv_recall
        rows.append(row)

    res = pd.DataFrame(rows).set_index("model")
    cols = ["accuracy", "precision", "recall", "f1", "roc_auc",
            "cv_recall_train", "tn", "fp", "fn", "tp", "business_cost"]
    res = res[cols]
    res_path = OUT / f"kaggle_metrics_{tag}.csv"
    res.round(4).to_csv(res_path)
    print(res.round(4).to_string())
    print("saved:", res_path)
    return models, (X_tr, X_te, y_tr, y_te)


def tune_tree_depth(df, feat_cols, num_cols, cat_cols, tag):
    X = df[feat_cols]
    y = df["y"]
    X_tr, _, y_tr, _ = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    depths = [2, 3, 4, 5, 6, 8, 10, None]
    out = []
    for d in depths:
        pipe = Pipeline([
            ("prep", make_preprocessor(num_cols, cat_cols)),
            ("clf", DecisionTreeClassifier(max_depth=d, class_weight="balanced",
                                           random_state=RANDOM_STATE)),
        ])
        f1 = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="f1").mean()
        rec = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="recall").mean()
        out.append({"max_depth": str(d), "cv_f1": f1, "cv_recall": rec})
    tt = pd.DataFrame(out)
    tt.round(4).to_csv(OUT / f"tree_depth_tuning_{tag}.csv", index=False)
    print(f"\n-- tree depth tuning ({tag}, balanced) --")
    print(tt.round(4).to_string(index=False))
    return tt


def threshold_analysis(pipe, X_te, y_te, tag):
    proba = proba_of(pipe, X_te)
    if proba is None:
        return
    ts = np.linspace(0.05, 0.95, 19)
    recs, precs, f1s, costs = [], [], [], []
    for t in ts:
        pred = (proba >= t).astype(int)
        recs.append(recall_score(y_te, pred, zero_division=0))
        precs.append(precision_score(y_te, pred, zero_division=0))
        f1s.append(f1_score(y_te, pred, zero_division=0))
        cm = confusion_matrix(y_te, pred)
        tn, fp, fn, tp = cm.ravel()
        costs.append(fn * COST_FN + fp * COST_FP)
    df_t = pd.DataFrame({"threshold": ts, "recall": recs, "precision": precs,
                         "f1": f1s, "business_cost": costs})
    df_t.round(4).to_csv(OUT / f"threshold_analysis_{tag}.csv", index=False)

    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(ts, recs, "-o", label="recall", color="#2563eb")
    ax1.plot(ts, precs, "-s", label="precision", color="#dc2626")
    ax1.plot(ts, f1s, "-^", label="F1", color="#059669")
    ax1.axhline(0.70, ls="--", color="#2563eb", alpha=0.4)
    ax1.axhline(0.50, ls="--", color="#dc2626", alpha=0.4)
    ax1.set_xlabel("decision threshold")
    ax1.set_ylabel("score")
    ax1.set_ylim(0, 1)
    ax2 = ax1.twinx()
    ax2.plot(ts, costs, "-x", label="business cost", color="#9333ea", alpha=0.6)
    ax2.set_ylabel("business cost ($)")
    ax1.legend(loc="lower left")
    ax1.set_title(f"Threshold vs recall/precision/F1/cost ({tag})")
    fig.tight_layout()
    fig.savefig(OUT / f"threshold_analysis_{tag}.png", dpi=130)
    plt.close(fig)

    # smallest threshold reaching recall>=0.70 with precision>=0.50
    ok = df_t[(df_t.recall >= 0.70) & (df_t.precision >= 0.50)]
    best_cost = df_t.loc[df_t.business_cost.idxmin()]
    print(f"\n-- threshold analysis ({tag}) --")
    if len(ok):
        r = ok.iloc[0]
        print(f"meets recall>=.70 & precision>=.50 at t={r.threshold:.2f} "
              f"(recall {r.recall:.3f}, precision {r.precision:.3f})")
    else:
        print("no threshold meets recall>=.70 AND precision>=.50 jointly")
    print(f"min business cost ${best_cost.business_cost:.0f} at "
          f"t={best_cost.threshold:.2f} "
          f"(recall {best_cost.recall:.3f}, precision {best_cost.precision:.3f})")


def interpretability_full(models_full, X_tr):
    # LR coefficients (balanced version)
    pipe = models_full["LogReg (balanced)"]
    pre = pipe.named_steps["prep"]
    clf = pipe.named_steps["clf"]
    names = pre.get_feature_names_out()
    coefs = clf.coef_[0]
    cdf = pd.DataFrame({"feature": names, "coef": coefs})
    cdf["abs"] = cdf.coef.abs()
    cdf = cdf.sort_values("abs", ascending=False)
    cdf.round(4).to_csv(OUT / "lr_coefficients_full.csv", index=False)

    top = cdf.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#dc2626" if c > 0 else "#2563eb" for c in top.coef]
    ax.barh(top.feature, top.coef, color=colors)
    ax.set_title("Logistic regression: top churn drivers (red=raises churn)")
    ax.axvline(0, color="k", lw=0.8)
    fig.tight_layout()
    fig.savefig(OUT / "lr_coefficients_full.png", dpi=130)
    plt.close(fig)
    print("\n-- top LR churn drivers (full) --")
    print(cdf.head(10)[["feature", "coef"]].round(3).to_string(index=False))

    # Decision tree readable rules (reduced, depth 4 for readability)
    tpipe = models_full["DecisionTree (d=5, balanced)"]
    pre_t = tpipe.named_steps["prep"]
    names_t = pre_t.get_feature_names_out()
    rules = export_text(tpipe.named_steps["clf"],
                        feature_names=list(names_t), max_depth=4)
    (OUT / "tree_rules_full.txt").write_text(rules)
    print("saved tree rules -> out/tree_rules_full.txt")


def save_reduced_pipelines(df):
    """Fit reduced-feature LR + tree on the FULL Kaggle data (all 7043 rows,
    since the real-world set is the held-out test) and pickle for step 2."""
    X = df[REDUCED_FEATURES]
    y = df["y"]
    out = {}
    specs = {
        "logreg_balanced": LogisticRegression(max_iter=2000,
                                              class_weight="balanced",
                                              random_state=RANDOM_STATE),
        "tree_balanced": DecisionTreeClassifier(max_depth=5,
                                               class_weight="balanced",
                                               random_state=RANDOM_STATE),
    }
    for key, clf in specs.items():
        pipe = Pipeline([
            ("prep", make_preprocessor(REDUCED_NUM, REDUCED_CAT)),
            ("clf", clf),
        ])
        pipe.fit(X, y)
        with open(MODELS / f"reduced_{key}.pkl", "wb") as f:
            pickle.dump(pipe, f)
    meta = {
        "reduced_features": REDUCED_FEATURES,
        "num": REDUCED_NUM, "cat": REDUCED_CAT,
        "cost_fn": COST_FN, "cost_fp": COST_FP,
        "train_churn_rate": float(y.mean()),
        "train_rows": int(len(y)),
    }
    (MODELS / "reduced_meta.json").write_text(json.dumps(meta, indent=2))
    print("\nsaved reduced pipelines -> models/reduced_logreg_balanced.pkl, "
          "models/reduced_tree_balanced.pkl")


def main():
    df = load_clean()
    full_features = [c for c in df.columns if c != "y"]
    full_num = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
    full_cat = [c for c in full_features if c not in full_num]

    # FULL feature block (matches the proposal's internal numbers)
    models_full, (Xtr_f, Xte_f, ytr_f, yte_f) = run_block(
        df, full_features, full_num, full_cat, "full")
    # REDUCED, transferable block
    models_red, (Xtr_r, Xte_r, ytr_r, yte_r) = run_block(
        df, REDUCED_FEATURES, REDUCED_NUM, REDUCED_CAT, "reduced")

    tune_tree_depth(df, full_features, full_num, full_cat, "full")
    threshold_analysis(models_full["LogReg (balanced)"], Xte_f, yte_f, "full")
    threshold_analysis(models_red["LogReg (balanced)"], Xte_r, yte_r, "reduced")

    interpretability_full(models_full, Xtr_f)
    save_reduced_pipelines(df)

    print("\nDONE. Artifacts in", OUT)


if __name__ == "__main__":
    main()
