#!/usr/bin/env python3
import json, re
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# -------- paths (adjust only if your outputs differ) --------
ROOT = Path(".")
DT_DIR = ROOT / "dt_model_outputs"
RF_DIR = ROOT / "rf_model_outputs"
LR_DIR = ROOT / "lr_model_outputs"
ZR_DIR = ROOT / "zeror_model_outputs"

OUT_TABLES = ROOT / "tables"; OUT_TABLES.mkdir(exist_ok=True)
OUT_FIGS   = ROOT / "figures"; OUT_FIGS.mkdir(exist_ok=True)

# -------- helper to read summary rows robustly --------
def _read_one(p: Path, model: str, variant: str) -> pd.DataFrame:
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    # normalise likely column names across your scripts
    rename_map = {
        "test_accuracy": "test_acc",
        "best_cv_weighted_f1": "cv_wf1",
        "best_cv_weighted_F1": "cv_wf1",
        "cv_best_score": "cv_wf1",
        "test_f1_macro": "test_f1_macro",
        "test_f1_weighted": "test_f1_weighted",
        "columns": "n_features",
        "n_features_used": "n_features",
        "n_features": "n_features"
    }
    for a, b in rename_map.items():
        if a in df.columns and b not in df.columns:
            df[b] = df[a]

    keep = ["cv_wf1", "test_acc", "test_f1_macro", "test_f1_weighted", "n_features"]
    row = {k: (df.iloc[0][k] if k in df.columns else np.nan) for k in keep}
    row.update({"model": model, "variant": variant})
    return pd.DataFrame([row])

def collect_all_variants():
    rows = []

    # ---- Decision Tree
    rows.append(_read_one(DT_DIR / "dt_summary.csv", "DT", "All"))
    rows.append(_read_one(DT_DIR / "dt_topk10_summary.csv", "DT", "Top10"))
    rows.append(_read_one(DT_DIR / "dt_topk19_summary.csv", "DT", "Top19"))

    # ---- Random Forest
    rows.append(_read_one(RF_DIR / "rf_summary.csv", "RF", "All"))
    rows.append(_read_one(RF_DIR / "rf_topk10_summary.csv", "RF", "Top10"))
    rows.append(_read_one(RF_DIR / "rf_topk19_summary.csv", "RF", "Top19"))

    # ---- Logistic Regression
    rows.append(_read_one(LR_DIR / "lr_summary.csv", "LR", "All"))
    rows.append(_read_one(LR_DIR / "lr_topk10_summary.csv", "LR", "Top10"))
    rows.append(_read_one(LR_DIR / "lr_topk19_summary.csv", "LR", "Top19"))

    out = pd.concat([r for r in rows if not r.empty], ignore_index=True)
    # tidy ordering
    cat_variant = pd.CategoricalDtype(["All", "Top10", "Top19"], ordered=True)
    out["variant"] = out["variant"].astype(cat_variant)
    out.sort_values(["variant", "model"], inplace=True)
    return out

def collect_baseline_all(all_variants_df: pd.DataFrame):
    # Zero-R
    zr = pd.DataFrame()
    p = ZR_DIR / "baseline_zeror_summary.csv"
    if p.exists():
        z = pd.read_csv(p)
        zr = pd.DataFrame([{
            "model": "Zero-R",
            "variant": "All",
            "n_features": np.nan,
            "cv_wf1": np.nan,  # not applicable
            "test_acc": z.get("test_acc", np.nan),
            "test_f1_macro": z.get("test_f1_macro", np.nan),
            "test_f1_weighted": z.get("test_f1_weighted", np.nan),
        }])
    # filter only All variants from others
    rest = all_variants_df[all_variants_df["variant"] == "All"].copy()
    both = pd.concat([zr, rest], ignore_index=True)
    order = pd.CategoricalDtype(["Zero-R", "DT", "LR", "RF"], ordered=True)
    if "model" in both.columns:
        both["model"] = both["model"].astype(order)
        both = both.sort_values(["model"])
    return both

def save_table_image(df: pd.DataFrame, out_png: Path, title: str):
    # convert floats
    fmt = {
        "cv_wf1": "{:.3f}".format,
        "test_acc": "{:.3f}".format,
        "test_f1_macro": "{:.3f}".format,
        "test_f1_weighted": "{:.3f}".format,
        "n_features": (lambda x: "" if pd.isna(x) else str(int(x)))
    }
    df_disp = df.copy()
    for c, f in fmt.items():
        if c in df_disp.columns:
            df_disp[c] = df_disp[c].apply(f)

    fig, ax = plt.subplots(figsize=(max(8, 1.2*len(df_disp.columns)), 0.6*len(df_disp)+2), dpi=150)
    ax.axis("off")
    tbl = ax.table(cellText=df_disp.values,
                   colLabels=df_disp.columns,
                   loc="center",
                   cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.3)
    ax.set_title(title, pad=12)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)

def bar_chart_metric(df: pd.DataFrame, metric: str, out_png: Path, title: str):
    pivot = df.pivot(index="variant", columns="model", values=metric)
    ax = pivot.plot(kind="bar", figsize=(9, 5))
    ax.set_ylabel(metric)
    ax.set_title(title)
    ax.legend(title="Model")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()

def heatmap_macro(df: pd.DataFrame, out_png: Path, title: str):
    import matplotlib.pyplot as plt
    data = df.pivot(index="variant", columns="model", values="test_f1_macro")
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    im = ax.imshow(data.values, aspect="auto")
    ax.set_xticks(range(len(data.columns))); ax.set_xticklabels(data.columns)
    ax.set_yticks(range(len(data.index)));   ax.set_yticklabels(data.index)
    ax.set_title(title)
    # annotate
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data.values[i, j]
            if pd.isna(val):
                txt = ""
            else:
                txt = f"{val:.3f}"
            ax.text(j, i, txt, ha="center", va="center")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()

def main():
    allv = collect_all_variants()
    # save master table (models × feature sets)
    cols = ["variant", "model", "n_features", "cv_wf1", "test_acc", "test_f1_macro", "test_f1_weighted"]
    allv = allv[cols]
    all_csv = OUT_TABLES / "comparison_models_by_features.csv"
    allv.to_csv(all_csv, index=False)
    save_table_image(allv, OUT_FIGS / "comparison_models_by_features.png",
                     "DT / LR / RF across All vs Top-K")

    # charts for clarity
    bar_chart_metric(allv, "test_f1_weighted", OUT_FIGS / "bar_weightedF1_by_variant.png",
                     "Weighted-F1 by Model × Variant")
    bar_chart_metric(allv, "test_acc", OUT_FIGS / "bar_accuracy_by_variant.png",
                     "Accuracy by Model × Variant")
    heatmap_macro(allv, OUT_FIGS / "heatmap_macroF1.png",
                  "Macro-F1 Heatmap for Models Across Feature-set Variant")

    # baseline table (Zero-R vs models for All only)
    base = collect_baseline_all(allv)
    base_csv = OUT_TABLES / "comparison_baseline_all_only.csv"
    base.to_csv(base_csv, index=False)
    save_table_image(base, OUT_FIGS / "comparison_baseline_all_only.png",
                     "Baseline (Zero-R) vs DT / LR / RF — All features")

    print("Saved:")
    print("  Tables:", all_csv, base_csv)
    print("  Figures:", *(p for p in sorted(OUT_FIGS.glob('*.png'))), sep="\n           ")

if __name__ == "__main__":
    main()