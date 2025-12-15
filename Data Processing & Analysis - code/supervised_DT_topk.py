# train_decision_tree_topk.py
# Train a Decision Tree on the TOP-K features from feature_scores.csv
# - Expands grouped features (one-hot + multilabel groups) via encoding_codebook.json
# - Same CV grid + metrics as the "ALL features" DT
# - Outputs are saved with a suffix indicating K (e.g., dt_topk10_summary.csv)

import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)

# ---------- Constants (match your preprocessing outputs) ----------
RANDOM_STATE = 42
TEST_SIZE = 0.20

ENC_FILE   = Path("person_demographics_travelmode_encoded.csv")
CODEBOOK   = Path("encoding_codebook.json")
SCORES_CSV = Path("feature_scores.csv")
TARGET     = "main_journey_mode_le"

# Keep outputs consistent with other scripts for the report
OUT_DIR = Path("dt_model_outputs")
OUT_DIR.mkdir(exist_ok=True)

# ---------- Helpers ----------
def load_label_map(cb_json: dict, target=TARGET):
    """Return (name->int, int->name) from codebook['label'][target]['mapping'] if present."""
    if "label" not in cb_json or target not in cb_json["label"]:
        return None, None
    mapping = cb_json["label"][target]["mapping"]  # {class_name: int_code}
    name2int = dict(mapping)
    int2name = {v: k for k, v in mapping.items()}
    return name2int, int2name

def expand_topk_to_columns(df: pd.DataFrame, cb_json: dict, topk_features: list):
    """
    Map fused-score feature names -> actual model columns:
      - One-hot group in codebook["one_hot"] -> add all its dummy columns.
      - Multilabel group in codebook["multilabel"] -> add its dummy columns.
      - Otherwise, treat it as a plain column (if present).
    De-duplicate and preserve order.
    """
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
            continue
        if feat in multi:
            add_if_present(multi[feat].get("dummy_columns", []))
            continue
        if feat in df.columns:
            add_if_present([feat])
        # else: silently skip (robust to stale names)

    # Simple redundancy rule: if both exist, drop num_wfh (linear with num_to_office)
    if "num_to_office" in selected_cols and "num_wfh" in selected_cols:
        selected_cols.remove("num_wfh")

    # Never include target by accident
    selected_cols = [c for c in selected_cols if c != TARGET]
    return selected_cols

def load_topk_list(k: int):
    """Load top-k logical features from feature_scores.csv (column 'feature')."""
    scores = pd.read_csv(SCORES_CSV)
    if "feature" not in scores.columns:
        raise ValueError("feature_scores.csv must have a 'feature' column.")
    k = min(k, scores.shape[0])
    return scores.head(k)["feature"].tolist()

# ---------- Main ----------
def main(k: int):
    # 1) Load encoded data and codebook
    if not ENC_FILE.exists():
        raise FileNotFoundError(f"Missing {ENC_FILE}. Run preprocessing first.")
    if not CODEBOOK.exists():
        raise FileNotFoundError(f"Missing {CODEBOOK}. Run preprocessing first.")
    if not SCORES_CSV.exists():
        raise FileNotFoundError(f"Missing {SCORES_CSV}. Run the feature-selection script first.")

    df = pd.read_csv(ENC_FILE, low_memory=False)
    with open(CODEBOOK, "r", encoding="utf-8") as f:
        codebook = json.load(f)
    if TARGET not in df.columns:
        raise ValueError(f"Target '{TARGET}' not found in encoded CSV.")

    # 2) Build y (encoded labels) and select columns for X
    y = df[TARGET].astype(int)

    topk_features = load_topk_list(k)  # logical/group features
    model_cols = expand_topk_to_columns(df, codebook, topk_features)
    if len(model_cols) == 0:
        raise ValueError("No model columns selected from top-k list. Check feature_scores.csv/codebook.")

    # Safety: drop obvious leakage/IDs; keep numeric; fill NaN
    leaky = [c for c in model_cols if c.startswith("mainmode_") or c.endswith("_mode") or c.startswith("leg_")]
    model_cols = [c for c in model_cols if c not in leaky]
    id_cols = ["persid", "personid", "person_id", "hhid", "householdid",
               "household_id", "journeyid", "tripid", "jid", "id"]
    model_cols = [c for c in model_cols if c not in id_cols]

    X = df[model_cols].copy()
    nonnum = X.select_dtypes(exclude=["number"]).columns.tolist()
    if nonnum:
        X = X.drop(columns=nonnum, errors="ignore")
    X = X.fillna(0)

    # 3) Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    # 4) Decision Tree + CV (entropy, class_weight balanced)
    base = DecisionTreeClassifier(
        criterion="entropy", class_weight="balanced", random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    param_grid = {
        "max_depth": [6, 10, 14],
        "min_samples_leaf": [1, 2, 5],
        "min_samples_split": [2, 5, 10],
        "max_features": [None, "sqrt"],
        "ccp_alpha": [0.0, 0.001, 0.005],
    }
    scoring = {"accuracy": "accuracy", "f1_macro": "f1_macro", "f1_weighted": "f1_weighted"}

    search = GridSearchCV(
        estimator=base, param_grid=param_grid, scoring=scoring,
        refit="f1_weighted", cv=cv, n_jobs=-1, verbose=1
    )
    search.fit(X_train, y_train)
    best_dt = search.best_estimator_

    print(f"\nTop-{k} logical features expanded to {X.shape[1]} columns.")
    print("Best params:", search.best_params_)
    print("CV best (weighted-F1):", round(search.best_score_, 4))

    # 5) Evaluate on test set
    y_pred = best_dt.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")
    f1_weighted = f1_score(y_test, y_pred, average="weighted")

    print("\nTEST metrics")
    print("Accuracy    :", round(acc, 3))
    print("Macro-F1    :", round(f1_macro, 3))
    print("Weighted-F1 :", round(f1_weighted, 3))

    # Human-readable class names if available
    name2int, int2name = load_label_map(codebook, TARGET)
    if int2name is not None:
        y_test_named = pd.Series(y_test).map(int2name)
        y_pred_named = pd.Series(y_pred).map(int2name)
        print("\nClassification report (with class names):")
        print(classification_report(y_test_named, y_pred_named, digits=3, zero_division=0))
    else:
        print("\nClassification report:")
        print(classification_report(y_test, y_pred, digits=3, zero_division=0))

    # 6) Confusion matrix (row-normalised) + save
    labels_order = sorted(y_train.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels_order, normalize="true")
    disp_labels = [int2name[i] if int2name else str(i) for i in labels_order]

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=disp_labels)
    fig, ax = plt.subplots(figsize=(7, 7))
    disp.plot(ax=ax, cmap="Blues", values_format=".2f", colorbar=False)
    ax.set_title(f"DT (Top-{k}) Confusion Matrix (row-normalised)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"dt_topk{k}_confusion_matrix.png", dpi=200)
    plt.show()

    # 7) Feature importance (top-20) + save
    importances = pd.Series(best_dt.feature_importances_, index=X.columns).sort_values(ascending=False)
    # (Optional) persist the full list for audit
    importances.to_csv(OUT_DIR / f"dt_topk{k}_feature_importance.csv")

    top20 = importances.head(20)[::-1]
    plt.figure(figsize=(9, 6))
    plt.barh(top20.index, top20.values)
    plt.xlabel("Importance (split-based)")
    plt.title(f"DT (Top-{k}) Feature Importance (Top 20)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"dt_topk{k}_feature_importance_top20.png", dpi=200)
    plt.show()

    # 8) Small interpretable tree (depth<=3) for the report
    viz_dt = DecisionTreeClassifier(
        criterion="entropy", class_weight="balanced",
        random_state=RANDOM_STATE, max_depth=3
    )
    viz_dt.fit(X_train, y_train)
    plt.figure(figsize=(16, 9))
    plot_tree(
        viz_dt,
        feature_names=list(X.columns),
        class_names=[int2name[i] if int2name else str(i) for i in labels_order],
        filled=True
    )
    plt.title(f"Decision Tree (Top-{k}, max_depth=3) — entropy (Information Gain)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"dt_topk{k}_tree_depth3.png", dpi=200)
    plt.show()

    # 9) Save summary + selections for reproducibility
    pd.DataFrame([{
        "k": k,
        "selected_groups": ", ".join(topk_features),
        "expanded_cols": len(X.columns),
        "best_params": search.best_params_,
        "cv_refit_metric": "f1_weighted",
        "cv_best_score": search.best_score_,
        "test_acc": acc,
        "test_f1_macro": f1_macro,
        "test_f1_weighted": f1_weighted
    }]).to_csv(OUT_DIR / f"dt_topk{k}_summary.csv", index=False)

    # also save the expanded column names for traceability
    pd.Series(list(X.columns), name="expanded_columns") \
      .to_csv(OUT_DIR / f"dt_topk{k}_expanded_columns.csv", index=False)

    print("\nSaved outputs to:", OUT_DIR.resolve())

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Decision Tree using Top-K fused features")
    parser.add_argument("--k", type=int, default=10, help="number of top fused-score features to use")
    args = parser.parse_args()
    main(args.k)