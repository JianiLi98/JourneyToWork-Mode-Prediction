# Random Forest for all feature and topk
# (ALL features by default; 
# --k for Top-K logical features)
# Python 3.9 compatible; supports --fast to shrink the grid

from typing import Optional
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)

# ---------- paths (assume this file sits in project "code/" root) ----------
HERE = Path(__file__).resolve().parent
ENC_FILE   = HERE / "person_demographics_travelmode_encoded.csv"
CODEBOOK   = HERE / "encoding_codebook.json"
SCORES_CSV = HERE / "feature_scores.csv"   # used only if --k is supplied
OUT_DIR    = HERE / "rf_model_outputs"
OUT_DIR.mkdir(exist_ok=True)

# ---------- constants ----------
RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET = "main_journey_mode_le"

# ---------- helpers ----------
def load_label_map(cb_json: dict, target: str):
    if "label" not in cb_json or target not in cb_json["label"]:
        return None, None
    mapping = cb_json["label"][target]["mapping"]  # name -> int
    name2int = dict(mapping)
    int2name = {v: k for k, v in mapping.items()}
    return name2int, int2name

def load_topk_list(k: int) -> list:
    scores = pd.read_csv(SCORES_CSV)
    if "feature" not in scores.columns:
        raise ValueError("feature_scores.csv must have a 'feature' column.")
    k = min(k, scores.shape[0])
    return scores.head(k)["feature"].tolist()

def expand_topk_to_columns(df: pd.DataFrame, cb_json: dict, topk_features: list) -> list:
    selected_cols = []
    one_hot = cb_json.get("one_hot", {}) or {}
    multi   = cb_json.get("multilabel", {}) or {}

    def add_if_present(cols):
        for c in cols:
            if c in df.columns and c not in selected_cols:
                selected_cols.append(c)

    for feat in topk_features:
        if feat in one_hot:
            add_if_present(one_hot[feat].get("dummy_columns", []))
        elif feat in multi:
            add_if_present(multi[feat].get("dummy_columns", []))
        elif feat in df.columns:
            add_if_present([feat])

    if "num_to_office" in selected_cols and "num_wfh" in selected_cols:
        selected_cols.remove("num_wfh")

    return [c for c in selected_cols if c != TARGET]

# ---------- main ----------
def main(k: Optional[int] = None, fast: bool = False):
    # 1) load data
    if not ENC_FILE.exists() or not CODEBOOK.exists():
        raise FileNotFoundError("Encoded CSV or codebook not found in the code/ folder.")
    df = pd.read_csv(ENC_FILE, low_memory=False)
    with open(CODEBOOK, "r", encoding="utf-8") as f:
        codebook = json.load(f)
    if TARGET not in df.columns:
        raise ValueError(f"Target '{TARGET}' not found in encoded CSV.")
    y = df[TARGET].astype(int)

    # 2) feature set
    if k is None:
        X = df.drop(columns=[TARGET]).copy()
        tag = ""
    else:
        if not SCORES_CSV.exists():
            raise FileNotFoundError("feature_scores.csv not found. Run feature selection first.")
        topk_features = load_topk_list(k)
        model_cols = expand_topk_to_columns(df, codebook, topk_features)
        if len(model_cols) == 0:
            raise ValueError("Top-K expansion produced 0 columns. Check codebook/scores.")
        X = df[model_cols].copy()
        tag = f"_topk{k}"

    # clean columns
    leak = [c for c in X.columns if c.startswith("mainmode_") or c.endswith("_mode") or c.startswith("leg_")]
    X.drop(columns=leak, errors="ignore", inplace=True)
    id_cols = ["persid","personid","person_id","hhid","householdid","household_id","journeyid","tripid","jid","id"]
    X.drop(columns=[c for c in id_cols if c in X.columns], errors="ignore", inplace=True)
    nonnum = X.select_dtypes(exclude=["number"]).columns.tolist()
    if nonnum:
        X.drop(columns=nonnum, errors="ignore", inplace=True)
    X.fillna(0, inplace=True)

    # split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    # 3) Random Forest + grid
    base = RandomForestClassifier(
        n_estimators=300,
        criterion="gini",
        class_weight="balanced",
        max_features="sqrt",
        bootstrap=True,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    if fast:
        param_grid = {
            "n_estimators": [300],
            "max_depth": [None, 14],
            "min_samples_leaf": [1, 2],
            "min_samples_split": [2, 5],
            "max_features": ["sqrt"],
        }
    else:
        param_grid = {
            "n_estimators": [300, 600],
            "max_depth": [None, 12, 20],
            "min_samples_leaf": [1, 2, 5],
            "min_samples_split": [2, 5, 10],
            "max_features": ["sqrt", "log2"],
        }

    scoring = {"accuracy": "accuracy", "f1_macro": "f1_macro", "f1_weighted": "f1_weighted"}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    search = GridSearchCV(
        estimator=base, param_grid=param_grid, scoring=scoring,
        refit="f1_weighted", cv=cv, n_jobs=-1, verbose=1
    )
    search.fit(X_train, y_train)
    best_rf = search.best_estimator_

    name2int, int2name = load_label_map(codebook, TARGET)

    print(f"\nRandomForest{tag} — columns used: {X.shape[1]}")
    print("Best params:", search.best_params_)
    print("CV best (weighted-F1):", round(search.best_score_, 4))

    # 4) evaluation
    y_pred = best_rf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1m = f1_score(y_test, y_pred, average="macro")
    f1w = f1_score(y_test, y_pred, average="weighted")
    print("\nTEST metrics")
    print("Accuracy    :", round(acc, 3))
    print("Macro-F1    :", round(f1m, 3))
    print("Weighted-F1 :", round(f1w, 3))

    if int2name is not None:
        print("\nClassification report (with class names):")
        print(classification_report(pd.Series(y_test).map(int2name), pd.Series(y_pred).map(int2name), digits=3))
    else:
        print("\nClassification report:")
        print(classification_report(y_test, y_pred, digits=3))

    # 5) confusion matrix
    labels_order = sorted(y_train.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels_order, normalize="true")
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[int2name[i] if int2name else str(i) for i in labels_order]
    )
    fig, ax = plt.subplots(figsize=(7, 7))
    disp.plot(ax=ax, cmap="Blues", values_format=".2f", colorbar=False)
    ax.set_title(f"RF{tag} Confusion Matrix (row-normalised)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"rf{tag}_confusion_matrix.png", dpi=200)
    plt.close()

    # 6) feature importance
    importances = pd.Series(best_rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    importances.to_csv(OUT_DIR / f"rf{tag}_feature_importance.csv")
    top20 = importances.head(20)[::-1]
    plt.figure(figsize=(9, 6))
    plt.barh(top20.index, top20.values)
    plt.xlabel("Importance (mean decrease in impurity)")
    plt.title(f"RF{tag} Feature Importance (Top 20)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"rf{tag}_feature_importance_top20.png", dpi=200)
    plt.close()

    # 7) summary
    pd.DataFrame([{
        "k": (k if k is not None else "ALL"),
        "n_features_used": X.shape[1],
        "best_params": search.best_params_,
        "cv_refit_metric": "f1_weighted",
        "cv_best_score": search.best_score_,
        "test_acc": acc,
        "test_f1_macro": f1m,
        "test_f1_weighted": f1w
    }]).to_csv(OUT_DIR / f"rf{tag}_summary.csv", index=False)

    print("\nSaved outputs to:", OUT_DIR.resolve())

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Random Forest baseline (ALL features or Top-K logical features).")
    ap.add_argument("--k", type=int, default=None, help="Top-K logical features (optional). If omitted, use ALL features.")
    ap.add_argument("--fast", action="store_true", help="Smaller grid for quicker runs.")
    args = ap.parse_args()
    main(args.k, args.fast)
