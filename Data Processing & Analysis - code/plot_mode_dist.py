#!/usr/bin/env python3
import argparse, json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

DEF_DATA   = "person_demographics_travelmode_encoded.csv"
# DEF_TARGET = "main_travel_method_le"   # <- matches your new preprocessing
DEF_TARGET = "main_journey_mode_le"   # <- matches your new preprocessing

def load_label_names(codebook_path: Path, target: str):
    try:
        with open(codebook_path, "r", encoding="utf-8") as f:
            cb = json.load(f)
        mapping = cb["label"][target]["mapping"]   # e.g. {"Active":0,"Private":1,"Public":2,"Other":3}
        int2name = {v: k for k, v in mapping.items()}
        return int2name, mapping
    except Exception:
        return None, None

def main(data_path, target, codebook_path, drop_other, outdir):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in {data_path}")

    int2name, mapping = load_label_names(codebook_path, target)
    if drop_other and mapping and "Other" in mapping:
        other_code = mapping["Other"]
        df = df[df[target] != other_code].copy()

    # counts & percentages
    counts = df[target].value_counts().sort_index()
    if int2name:
        counts.index = counts.index.map(lambda i: int2name.get(i, str(i)))
    perc = (counts / counts.sum() * 100).round(2)

    # Save a CSV summary for the report appendix
    summary = pd.DataFrame({"count": counts, "percent": perc})
    summary.to_csv(outdir / "journey_mode_distribution.csv")
    print(summary)

    # Bar chart (counts)
    plt.figure(figsize=(7,5), dpi=150)
    counts.plot(kind="bar")
    plt.title("Journey Mode — Class Counts")
    plt.ylabel("Count"); plt.xlabel("Class")
    plt.tight_layout()
    plt.savefig(outdir / "journey_mode_counts.png")
    plt.close()

    # Bar chart (percentages)
    plt.figure(figsize=(7,5), dpi=150)
    perc.plot(kind="bar")
    plt.title("Journey Mode — Percent of Total")
    plt.ylabel("Percent (%)"); plt.xlabel("Class")
    plt.tight_layout()
    plt.savefig(outdir / "journey_mode_percent.png")
    plt.close()

    # Pie chart (optional, good for the report once; bar is better for comparisons)
    plt.figure(figsize=(6,6), dpi=150)
    perc.plot(kind="pie", autopct="%1.1f%%", ylabel="")
    plt.title("Journey Mode — Share")
    plt.tight_layout()
    plt.savefig(outdir / "journey_mode_pie.png")
    plt.close()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Plot distribution of journey mode.")
    ap.add_argument("--data",   default=DEF_DATA)
    ap.add_argument("--target", default=DEF_TARGET)
    ap.add_argument("--codebook", default="encoding_codebook.json")
    ap.add_argument("--drop_other", action="store_true",
                    help="Exclude the 'Other' class to keep a 3-class view.")
    ap.add_argument("--outdir", default="figs_dist")
    args = ap.parse_args()
    main(args.data, args.target, args.codebook, args.drop_other, args.outdir)