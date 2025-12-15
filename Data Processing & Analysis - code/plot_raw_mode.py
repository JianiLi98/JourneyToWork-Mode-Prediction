#!/usr/bin/env python3
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# ---------- default paths you can change ----------
DEF_DATA   = "journey_to_work_vista_2023_2024.csv"
DEF_COLUMN = "main_journey_mode"
OUTDIR     = "figs_dist_raw"

# Your grouping (same as in preprocessing)
PUBLIC  = {'Train', 'Public Bus', 'Tram', 'School Bus'}
PRIVATE = {'Vehicle Driver', 'Vehicle Passenger', 'Taxi / Rideshare'}
ACTIVE  = {'Walking', 'Motorcycle', 'Bicycle'}

def normalise_str(s):
    if pd.isna(s): return s
    return str(s).strip()

def to_group(raw):
    if raw in PUBLIC:  return "Public"
    if raw in PRIVATE: return "Private"
    if raw in ACTIVE:  return "Active"
    return "Other"

def main(data_path, column, outdir, with_group_map: bool):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path, low_memory=False)
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in {data_path}")

    # Clean the raw labels
    s = df[column].map(normalise_str)

    # --- Raw counts/percentages ---
    counts = s.value_counts(dropna=False)
    counts.index = counts.index.fillna("Missing")
    counts = counts.sort_values(ascending=False)

    perc = (counts / counts.sum() * 100).round(2)

    # Save numeric summary
    raw_summary = pd.DataFrame({"count": counts, "percent": perc})
    raw_summary.to_csv(outdir / "raw_mode_distribution.csv")
    print("\n[Raw mode distribution]")
    print(raw_summary)

    # Plot bar chart (counts, sorted)
    plt.figure(figsize=(9,5), dpi=150)
    counts.plot(kind="bar")
    plt.title("Journey to Work Modes — Counts")
    plt.ylabel("Count"); plt.xlabel("Journey mode")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(outdir / "raw_mode_counts.png")
    plt.close()

    # Plot percent bar chart
    plt.figure(figsize=(9,5), dpi=150)
    perc.plot(kind="bar")
    plt.title("Raw Journey Modes — Percent of Total")
    plt.ylabel("Percent (%)"); plt.xlabel("Raw mode")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(outdir / "raw_mode_percent.png")
    plt.close()

    if with_group_map:
        # Map raw -> grouped classes and show a crosstab (audit of the grouping)
        df_map = pd.DataFrame({
            "raw_mode": s,
            "grouped": s.map(to_group)
        })
        ct = pd.crosstab(df_map["raw_mode"], df_map["grouped"])
        ct.to_csv(outdir / "raw_to_grouped_crosstab.csv")

        # Also show the grouped distribution (for comparison)
        g_counts = df_map["grouped"].value_counts().reindex(["Active","Private","Public","Other"]).fillna(0).astype(int)
        g_perc   = (g_counts / g_counts.sum() * 100).round(2)
        pd.DataFrame({"count": g_counts, "percent": g_perc}).to_csv(outdir / "grouped_distribution_from_raw.csv")

        plt.figure(figsize=(6,4), dpi=150)
        g_counts.plot(kind="bar")
        plt.title("Grouped Modes (derived from raw) — Counts")
        plt.ylabel("Count"); plt.xlabel("Grouped class")
        plt.xticks(rotation=0)
        plt.tight_layout()
        plt.savefig(outdir / "grouped_from_raw_counts.png")
        plt.close()

        # Stacked bar to show contribution of raw modes to each grouped class
        # (columns = grouped classes, rows = raw modes)
        ct_norm_col = ct.div(ct.sum(axis=0), axis=1)  # column-normalised
        ax = ct_norm_col.plot(kind="bar", stacked=True, figsize=(10,6), dpi=150)
        ax.set_ylabel("Share within grouped class")
        ax.set_title("How raw modes contribute to grouped classes (column-normalised)")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(outdir / "raw_to_grouped_stacked.png")
        plt.close()

        print("\n[Saved mapping audit files]")
        print(" - raw_to_grouped_crosstab.csv")
        print(" - grouped_distribution_from_raw.csv")
        print(" - raw_to_grouped_stacked.png")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Plot distribution of RAW journey modes (pre-grouping).")
    ap.add_argument("--data",   default=DEF_DATA, help="CSV that contains the raw mode column")
    ap.add_argument("--column", default=DEF_COLUMN, help="Raw mode column name (default: main_journey_mode)")
    ap.add_argument("--outdir", default=OUTDIR, help="Output folder")
    ap.add_argument("--with_group_map", action="store_true",
                    help="Also produce grouped distribution + crosstab from the raw data")
    args = ap.parse_args()
    main(args.data, args.column, args.outdir, args.with_group_map)