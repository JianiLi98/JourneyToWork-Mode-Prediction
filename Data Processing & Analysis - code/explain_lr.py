#!/usr/bin/env python3
# explain_lr.py — Multiclass Logistic Regression interpretation (Py 3.9 safe)

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.inspection import PartialDependenceDisplay
from typing import Tuple

# ----------------- paths & constants -----------------
RANDOM_STATE = 42
TEST_SIZE    = 0.20

ENC_FILE   = Path("person_demographics_travelmode_encoded.csv")
CODEBOOK   = Path("encoding_codebook.json")
SCORES_CSV = Path("feature_scores.csv")  # optional (not required here)
TARGET     = "main_journey_mode_le"      # <- ensure matches your preprocessing
OUT_DIR    = Path("lr_model_outputs"); OUT_DIR.mkdir(exist_ok=True)

# filter extremely rare dummy columns (helps stabilise huge ORs)
MIN_POS_FOR_DUMMY = 15   # rows with value==1 required to keep a dummy; set 0 to disable

# ----------- utils -----------

def load_label_map():
    """Return dict int->pretty name for TARGET if present in codebook; else identity."""
    try:
        with open(CODEBOOK, "r", encoding="utf-8") as f:
            cb = json.load(f)
        mapping = cb.get("label", {}).get(TARGET, {}).get("mapping", {})
        # mapping is like {"active":0, "private":1, ...}
        int2name = {int(v): str(k).title() for k, v in mapping.items()}
        return int2name
    except Exception:
        return {}

def drop_leak_ids_nonnumeric(X: pd.DataFrame) -> pd.DataFrame:
    """Drop obvious leakage, id columns, ensure numeric, fillna."""
    leak_prefixes = ("mainmode_", "leg_")
    leak_suffixes = ("_mode",)
    id_cols = {"persid","personid","person_id","householdid","household_id",
               "tripid","journeyid","jid","id"}
    cols = [
        c for c in X.columns
        if (c not in id_cols)
        and (not any(c.startswith(p) for p in leak_prefixes))
        and (not any(c.endswith(s) for s in leak_suffixes))
        and (c != TARGET)
    ]
    X = X[cols].copy()
    # numeric only
    for c in X.columns:
        if not np.issubdtype(X[c].dtype, np.number):
            X[c] = pd.to_numeric(X[c], errors="coerce")
    return X.fillna(0.0)

def detect_dummy_01_cols(df: pd.DataFrame, cols: list) -> list:
    """Return columns whose non-nan values are subset of {0,1}."""
    dummies = []
    for c in cols:
        uv = set(pd.Series(df[c]).dropna().unique().tolist())
        if len(uv) <= 2 and uv.issubset({0, 1}):
            dummies.append(c)
    return dummies

def build_pipeline(X_train: pd.DataFrame) -> Pipeline:
    """Scale non-binary numeric features; leave 0/1 dummies unscaled."""
    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    dummy_cols = detect_dummy_01_cols(X_train, num_cols)
    scale_cols = [c for c in num_cols if c not in dummy_cols]

    pre = ColumnTransformer(
        transformers=[("scale", StandardScaler(with_mean=True, with_std=True), scale_cols)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    clf = LogisticRegression(
        penalty="l2",
        solver="lbfgs",
        class_weight="balanced",
        max_iter=2000,
        random_state=RANDOM_STATE,
    )
    return Pipeline([("pre", pre), ("clf", clf)])

def filter_rare_dummies(X_train: pd.DataFrame, X_test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Drop binary dummy columns with too few positives in train (stability)."""
    if MIN_POS_FOR_DUMMY <= 0:
        return X_train, X_test
    keep = []
    for c in X_train.columns:
        if X_train[c].nunique(dropna=False) <= 2 and set(X_train[c].dropna().unique()).issubset({0, 1}):
            if int(X_train[c].sum()) >= MIN_POS_FOR_DUMMY:
                keep.append(c)
        else:
            keep.append(c)
    return X_train[keep].copy(), X_test[keep].copy()

# ----------- core training & visuals -----------

def fit_lr(df: pd.DataFrame):
    """Fit LR with CV on ALL valid columns; return best estimator and splits."""
    if TARGET not in df.columns:
        raise ValueError(f"Target '{TARGET}' not found in {ENC_FILE}.")
    y = df[TARGET].astype(int)
    X = drop_leak_ids_nonnumeric(df.drop(columns=[TARGET]).copy())

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    # stability: drop ultra-rare dummies
    Xtr, Xte = filter_rare_dummies(Xtr, Xte)

    pipe = build_pipeline(Xtr)
    param_grid = {"clf__C": [0.03, 0.1, 1, 10]}  # include stronger reg (0.03) to tame huge ORs
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    gs = GridSearchCV(
        pipe, param_grid, scoring={"f1_weighted": "f1_weighted"},
        refit="f1_weighted", cv=cv, n_jobs=-1, verbose=0
    )
    gs.fit(Xtr, ytr)

    # quick CM
    y_pred = gs.best_estimator_.predict(Xte)
    labels_order = sorted(np.unique(np.r_[ytr, yte]))  # stable label order
    disp = ConfusionMatrixDisplay.from_predictions(
        yte, y_pred, labels=labels_order, normalize="true",
        cmap="Blues", values_format=".2f", colorbar=False
    )
    plt.gcf().set_size_inches(7, 7)
    plt.title("LR — Confusion Matrix (row-normalised)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "lr_confusion_matrix.png", dpi=220)
    plt.close()

    print(f"Best params: {gs.best_params_} | CV wF1={gs.best_score_:.4f}")
    return gs.best_estimator_, Xtr, ytr, Xte, yte

def recovered_feature_order(estimator: Pipeline, original_cols: list) -> list:
    """Reconstruct feature names after ColumnTransformer (scaled first, then passthrough)."""
    pre = estimator.named_steps["pre"]
    scaled_cols = []
    for name, trans, cols in pre.transformers_:
        if name == "scale":
            scaled_cols.extend(list(cols))
    remainder_cols = [c for c in original_cols if c not in scaled_cols]
    out_names = scaled_cols + remainder_cols
    return out_names

# --- COMPACT multi-panel LR odds-ratio plot (Top-10 per class) ---
def plot_lr_odds_compact(estimator, X_train, top_k: int = 10,
                         orientation: str = "h",
                         filename: str = "lr_oddsratio_compact_top10.png"):
    """
    One figure with three panels showing Top-K odds ratios (exp(beta)) per class.
    orientation: 'h' -> 1x3 wide; 'v' -> 3x1 tall.
    """
    import numpy as np, pandas as pd
    import matplotlib.pyplot as plt

    # Pull final LR and reconstruct transformed feature names
    lr = estimator.named_steps["clf"]
    classes = lr.classes_.tolist()
    coefs = lr.coef_                                # shape: (n_classes, n_features)
    feat_names = recovered_feature_order(estimator, X_train.columns.tolist())
    assert len(feat_names) == coefs.shape[1], "Feature/coef mismatch."

    # Pretty class labels from codebook if available
    int2name = load_label_map() or {}
    def class_label(c): return int2name.get(int(c), str(c)).title()

    # Layout
    if orientation == "v":
        fig, axes = plt.subplots(3, 1, figsize=(8, 12), dpi=150, constrained_layout=True)
    else:
        fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=150, constrained_layout=True)
    axes = np.ravel(axes)

    # Select Top-K by |beta| for each class first, so we can share x-limits
    top_series = []
    xmax = 0.0
    for k in range(len(classes)):
        beta_k = pd.Series(coefs[k], index=feat_names)
        idx = beta_k.abs().nlargest(top_k).index      # pandas 1.x friendly
        oratio = np.exp(beta_k.loc[idx]).sort_values()
        top_series.append(oratio)
        xmax = max(xmax, float(oratio.max()))

    # Draw panels
    def shorten(s, n=40):  # trim long feature names for neatness
        s = str(s)
        return s if len(s) <= n else s[:n-1] + "…"

    for ax, oratio, cls in zip(axes, top_series, classes):
        labels = [shorten(f) for f in oratio.index]
        ax.barh(labels, oratio.values)
        ax.axvline(1.0, ls="--", lw=1)
        ax.set_xlim(left=0, right=xmax * 1.10)
        ax.set_xlabel("Odds ratio (exp(β))")
        ax.set_title(class_label(cls))
        # annotate bars
        for yi, v in enumerate(oratio.values):
            ax.text(v, yi, f" {v:.2f}", va="center", fontsize=9)

    fig.suptitle("Logistic Regression — Top 10 Features per Class", fontsize=14)
    out = OUT_DIR / filename
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved compact LR odds-ratio figure → {out}")


def plot_odds_ratios(estimator: Pipeline, X_train: pd.DataFrame):
    """Barh plot of top|β| features per class, shown as OR = exp(β)."""
    lr = estimator.named_steps["clf"]
    classes = lr.classes_
    coefs = lr.coef_  # shape: (K, p)
    out_names = recovered_feature_order(estimator, X_train.columns.tolist())
    assert len(out_names) == coefs.shape[1], "Feature/coef mismatch."

    int2name = load_label_map()
    label_of = lambda c: int2name.get(int(c), str(c))

    # supports for dummies (helps later if you want to annotate)
    support_ones = {}
    for c in X_train.columns:
        if X_train[c].nunique(dropna=False) <= 2 and set(X_train[c].dropna().unique()).issubset({0, 1}):
            support_ones[c] = int(X_train[c].sum())

    for k, cls in enumerate(classes):
        beta = pd.Series(coefs[k], index=out_names)

        # Top 20 by |beta| (pandas 1.x safe — no key=)
        top_idx = beta.abs().nlargest(20).index
        top_beta = beta.loc[top_idx]
        oratio = np.exp(top_beta).sort_values()

        fig, ax = plt.subplots(figsize=(10, 7), dpi=150)
        ax.barh(oratio.index, oratio.values)
        ax.axvline(1.0, linestyle="--", linewidth=1)
        ax.set_xlabel("Odds ratio (exp(β))")
        ax.set_title(f"LR — Top features for class: {label_of(cls)}")
        plt.tight_layout()
        out = OUT_DIR / f"lr_oddsratio_{label_of(cls)}.png"
        plt.savefig(out, dpi=220)
        plt.close(fig)

def plot_pdp(estimator: Pipeline, X_train: pd.DataFrame, features, targets="all"):
    """1D PDPs for selected features on a multiclass LR using predict_proba."""
    feats = [f for f in features if f in X_train.columns]
    if not feats:
        print("PDP: none of the requested features found.")
        return

    lr = estimator.named_steps["clf"]
    classes = lr.classes_.tolist()
    int2name = load_label_map()
    label_of = lambda c: int2name.get(int(c), str(c))

    # normalise targets -> indices
    if targets == "all":
        target_indices = list(range(len(classes)))
    elif isinstance(targets, (int, np.integer)):
        target_indices = [int(targets)]
    elif isinstance(targets, (list, tuple)):
        target_indices = []
        for t in targets:
            if isinstance(t, (int, np.integer)):
                target_indices.append(int(t))
            else:
                target_indices.append(classes.index(t))
    else:
        target_indices = [classes.index(targets)]

    for t_idx in target_indices:
        cls_label = label_of(classes[t_idx])
        for f in feats:
            fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
            PartialDependenceDisplay.from_estimator(
                estimator,
                X_train,
                features=[f],
                target=t_idx,                    # REQUIRED for multiclass
                response_method="predict_proba", # probability of class
                kind="average",
                grid_resolution=50,
                ax=ax,
            )
            ax.set_title(f"PDP of {f} on P({cls_label})")
            plt.tight_layout()
            plt.savefig(OUT_DIR / f"lr_pdp_{f}_class{classes[t_idx]}.png", dpi=220)
            plt.close(fig)

# ----------------- main -----------------
if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning, message="X does not have valid feature names")
    df = pd.read_csv(ENC_FILE, low_memory=False)

    est, Xtr, ytr, Xte, yte = fit_lr(df)
    plot_lr_odds_compact(est, Xtr, top_k=10, orientation="h")

    # choose a couple of numeric/logical features you care about for PDP
    plot_pdp(est, Xtr, features=["persinc_median", "num_wfh"], targets="all")

    print(f"Done. Check: {OUT_DIR}/ for PNGs.")