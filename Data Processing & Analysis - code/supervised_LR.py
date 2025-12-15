# Logistic Regression (All / Top-K)
# - Same split/CV/metrics
# - class_weight='balanced'
# - Standardise numeric (not dummy) features
# - Expand Top-K logical features using encoding_codebook.json

import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
)

# ----------------- paths & constants -----------------
ENC_FILE   = Path("person_demographics_travelmode_encoded.csv")
CODEBOOK   = Path("encoding_codebook.json")
SCORES_CSV = Path("feature_scores.csv")            # for Top-K
OUT_DIR    = Path("lr_model_outputs")
OUT_DIR.mkdir(exist_ok=True)

TARGET       = "main_journey_mode_le"
RANDOM_STATE = 42
TEST_SIZE    = 0.20

# ----------------- helpers (reuse DT logic) -----------------
def load_codebook():
    with open(CODEBOOK, "r", encoding="utf-8") as f:
        return json.load(f)

def load_topk_list(k: int):
    sc = pd.read_csv(SCORES_CSV)
    k = min(k, sc.shape[0])
    return sc.head(k)["feature"].tolist()

def expand_topk_to_columns(df: pd.DataFrame, cb_json: dict, topk_features: list):
    """Expand logical features to actual columns (one-hot groups & multilabel groups)."""
    selected_cols = []
    one_hot = cb_json.get("one_hot", {})
    multi   = cb_json.get("multilabel", {})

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

    # redundancy guard
    if "num_to_office" in selected_cols and "num_wfh" in selected_cols:
        selected_cols.remove("num_wfh")

    # drop target if slipped in
    return [c for c in selected_cols if c != TARGET]

def detect_dummy_01_cols(df: pd.DataFrame, candidate_cols: list) -> list:
    """Return columns whose non-nan values are subset of {0,1}."""
    dummies = []
    for c in candidate_cols:
        uv = set(df[c].dropna().unique().tolist())
        if len(uv) <= 2 and uv.issubset({0,1}):
            dummies.append(c)
    return dummies

def build_lr_pipeline(numeric_to_scale: list) -> Pipeline:
    pre = ColumnTransformer(
        transformers=[("num", StandardScaler(with_mean=False), numeric_to_scale)],
        remainder="passthrough", sparse_threshold=0.3, verbose_feature_names_out=False,
    )
    clf = LogisticRegression(
        penalty="l2",
        solver="lbfgs",
        class_weight="balanced",
        max_iter=1000,
        multi_class="auto",
        n_jobs=None,
        random_state=RANDOM_STATE,
    )
    return Pipeline([("pre", pre), ("clf", clf)])

def fit_and_eval(X, y, tag: str):
    """Train LR with CV; save summary + confusion matrix. X is a DataFrame already subset as needed."""
    # safety: drop leakage & ids & non-numeric leftovers
    leaky = [c for c in X.columns if c.startswith("mainmode_") or c.endswith("_mode") or c.startswith("leg_")]
    X = X.drop(columns=leaky, errors="ignore")
    id_cols = ["persid","personid","person_id","hhid","householdid","household_id","journeyid","tripid","jid","id"]
    X = X.drop(columns=[c for c in id_cols if c in X.columns], errors="ignore")

    # ensure numeric
    for c in X.columns:
        if not np.issubdtype(X[c].dtype, np.number):
            X[c] = pd.to_numeric(X[c], errors="coerce")
    X = X.fillna(0.0)

    # split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    # columns to scale = numeric that are not 0/1 dummies
    num_cands = X_train.select_dtypes(include=[np.number]).columns.tolist()
    dummy_cols = detect_dummy_01_cols(X_train, num_cands)
    numeric_to_scale = [c for c in num_cands if c not in dummy_cols]

    pipe = build_lr_pipeline(numeric_to_scale)

    # CV grid & scoring
    param_grid = {"clf__C": [0.01, 0.1, 1, 10]}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"accuracy": "accuracy", "f1_macro": "f1_macro", "f1_weighted": "f1_weighted"}

    gs = GridSearchCV(
        estimator=pipe, param_grid=param_grid, scoring=scoring,
        refit="f1_weighted", cv=cv, n_jobs=-1, verbose=1, return_train_score=False
    )
    gs.fit(X_train, y_train)
    best = gs.best_estimator_

    y_pred = best.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1m = f1_score(y_test, y_pred, average="macro")
    f1w = f1_score(y_test, y_pred, average="weighted")

    # CM (row-normalised) + save
    labels_order = sorted(y_train.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels_order, normalize="true")
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[str(i) for i in labels_order]
    )
    fig, ax = plt.subplots(figsize=(7, 7))
    disp.plot(ax=ax, cmap="Blues", values_format=".2f", colorbar=False)
    ax.set_title(f"LR{tag} Confusion Matrix (row-normalised)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    (OUT_DIR / f"lr{tag}_confusion_matrix.png").write_bytes(fig.canvas.buffer_rgba())
    plt.savefig(OUT_DIR / f"lr{tag}_confusion_matrix.png", dpi=200)
    plt.close(fig)

    # Summary row with the same columns your table code expects
    pd.DataFrame([{
        "model": "Logistic Regression",
        "features": ("All" if tag == "" else f"Top-{tag[6:]}"),  # tag like "_topk10"
        "n_columns": X_train.shape[1],
        "cv_best_wf1": gs.best_score_,
        "test_acc": acc,
        "test_f1_macro": f1m,
        "test_f1_weighted": f1w,
        "best_params": gs.best_params_,
    }]).to_csv(OUT_DIR / f"lr{tag}_summary.csv", index=False)

    print(f"\nLR{tag} — cols={X_train.shape[1]} | best={gs.best_params_} | "
          f"CV_wF1={gs.best_score_:.4f} | Test Acc={acc:.3f} MacroF1={f1m:.3f} wF1={f1w:.3f}")

def main():
    ap = argparse.ArgumentParser(description="Logistic Regression (All / Top-K) to match DT protocol")
    ap.add_argument("--k", type=int, default=None, help="Top-K logical features (optional). If omitted, use ALL.")
    args = ap.parse_args()

    if not ENC_FILE.exists(): raise FileNotFoundError(ENC_FILE)
    df = pd.read_csv(ENC_FILE, low_memory=False)
    if TARGET not in df.columns:
        raise ValueError(f"Target '{TARGET}' not found in encoded CSV.")
    y = df[TARGET].astype(int)

    if args.k is None:
        # ALL features
        X_all = df.drop(columns=[TARGET]).copy()
        fit_and_eval(X_all, y, tag="")
    else:
        if not SCORES_CSV.exists(): raise FileNotFoundError(SCORES_CSV)
        cb = load_codebook()
        topk = load_topk_list(args.k)
        cols = expand_topk_to_columns(df, cb, topk)
        if not cols:
            raise ValueError("Top-K selected no usable columns.")
        Xk = df[cols].copy()
        fit_and_eval(Xk, y, tag=f"_topk{args.k}")

if __name__ == "__main__":
    main()