import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
import json

# ==========================
# 0) Read
# ==========================
person_cols = [
    "persid",
    "agegroup", "sex", "relationship",
    "fulltimework", "parttimework", "casualwork", "anywork",
    "studying", "mainact", "emptype", "activities",
    "anzsco1", "anzsco2", "anzsic1", "anzsic2",
    "persinc",
    "carlicence", "mbikelicence", "otherlicence", "nolicence",
    "anywfh", "wfhmon", "wfhtue", "wfhwed", "wfhthu", "wfhfri", "wfhsat", "wfhsun",
    "homesubregion_ASGS", "homeregion_ASGS"
]
work_cols = ["persid", "main_journey_mode"]

df_person = pd.read_csv("person_vista_2023_2024.csv", usecols=person_cols, dtype=str)
df_work   = pd.read_csv("journey_to_work_vista_2023_2024.csv", usecols=work_cols, dtype=str)

# ==========================
# 1) Merge trip + person
# ==========================
merged = pd.merge(df_person, df_work, on="persid", how="inner")

# ==========================
# 2) Deduplicate to person-level
# ==========================
merged = (
    merged.groupby("persid", as_index=False)
    .apply(lambda g: g.mode().iloc[0])
    .reset_index(drop=True)
)

# Target population: in work force
merged = merged[merged["emptype"] != "Not in Work Force"]

# ==========================
# 3) Features
# ==========================
# 3.1 num_of_work
work_status_cols = ["fulltimework", "parttimework", "casualwork"]
work_status_binary = merged[work_status_cols].applymap(lambda x: 1 if x == "Yes" else 0)
merged["num_of_work"] = work_status_binary.sum(axis=1)

# ---------- NEW: build work_type (list of chosen employment types) ----------
def build_work_type(row):
    types = []
    if row.get("fulltimework") == "Yes":
        types.append("fulltimework")
    if row.get("parttimework") == "Yes":
        types.append("parttimework")
    if row.get("casualwork") == "Yes":
        types.append("casualwork")
    return types

merged["work_type"] = merged.apply(build_work_type, axis=1)
# 删除原三列（已转进 work_type 且保留 num_of_work）
merged = merged.drop(columns=work_status_cols)
# ---------------------------------------------------------------------------

# 3.2 licence_type (list) with robust parsing
def _norm_lower(x):
    return str(x).strip().lower() if pd.notna(x) else ""

valid_car_values = {
    "full licence",
    "green probationary licence",
    "learners permit",
    "red probationary licence",
}

def build_licence_type(row):
    tags = []
    carv = _norm_lower(row.get("carlicence"))
    if carv in valid_car_values:
        raw = row.get("carlicence")
        tags.append(str(raw).strip() if pd.notna(raw) and str(raw).strip() else carv.title())
    if _norm_lower(row.get("mbikelicence")) == "yes":
        tags.append("mbikelicence")
    if _norm_lower(row.get("otherlicence")) == "yes":
        tags.append("otherlicence")
    return tags

merged["licence_type"] = merged.apply(build_licence_type, axis=1)

# 3.3 Re-group travel mode into buckets
Public  = ['Train','Public Bus','Tram','School Bus']
Private = ['Vehicle Driver','Vehicle Passenger','Taxi / Rideshare']
Active  = ['Walking','Motorcycle','Bicycle']

conds = [
    merged["main_journey_mode"].isin(Public),
    merged["main_journey_mode"].isin(Private),
    merged["main_journey_mode"].isin(Active),
]
choices = ["Public", "Private", "Active"]
merged["main_journey_mode"] = np.select(conds, choices, default="Other")
print(merged["main_journey_mode"].value_counts())

# 3.4 WFH derived fields
wfh_week_cols = ["wfhmon","wfhtue","wfhwed","wfhthu","wfhfri","wfhsat","wfhsun"]
day_labels    = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]

merged["wfh_day"] = merged[wfh_week_cols].apply(
    lambda row: [d for d, v in zip(day_labels, row) if v == "Yes"], axis=1
)

merged["num_wfh"] = (
    merged[wfh_week_cols]
        .replace({"Yes": 1, "No": 0})
        .apply(pd.to_numeric, errors="coerce")
        .sum(axis=1)
        .fillna(0)
        .astype(int)
)

# drop weekly flags
merged = merged.drop(columns=wfh_week_cols)

# drop raw licence Yes/No cols
licence_cols = ["carlicence", "mbikelicence", "otherlicence", "nolicence"]
merged = merged.drop(columns=licence_cols)

# ==========================
# 4) Missing value normalisation
# ==========================
work_cols_na = ["anywork"]  # CHANGED: 原来包含三列已删除
merged[work_cols_na] = merged[work_cols_na].replace("Not applicable", np.nan)
merged["activities"] = merged["activities"].replace("No other activity", np.nan)
merged["sex"]        = merged["sex"].replace("Another term", np.nan)
merged["studying"]   = merged["studying"].replace("No Study", np.nan)

occ_cols = ["anzsco1", "anzsco2", "anzsic1", "anzsic2"]
merged[occ_cols] = merged[occ_cols].replace("Not in Work Force", np.nan)

merged["anywfh"] = merged["anywfh"].replace(["Missing", "Refused", "Missing/Refused"], np.nan)

# Persinc mapping
def _to_clean_persinc(x):
    if pd.isna(x):
        return np.nan
    s = str(x).strip().lower()
    if s.startswith("nil"):
        return 0
    if s.startswith("negative"):
        return -1
    return x

merged["persinc"] = merged["persinc"].apply(_to_clean_persinc)

# ==========================
# 5) Missingness plot
# ==========================
nan_ratio   = merged.isna().mean()
blank_ratio = (merged == "").mean()

missing_stats = pd.DataFrame({
    "NaN_ratio": nan_ratio,
    "Blank_ratio": blank_ratio
})

missing_stats.plot(kind="bar", figsize=(14,6))
plt.title("Missing Value Proportions (NaN & Blank) by Column", fontsize=14)
plt.ylabel("Proportion"); plt.xlabel("Columns")
plt.xticks(rotation=90); plt.legend(title="Missing Type")
plt.tight_layout()
plt.savefig("missing_value_proportions.png", dpi=300)
plt.show()

# Drop per your note
merged = merged.drop(columns=["studying", "activities", "anywork"])

# ==========================
# 6) persinc_median extraction
# ==========================
def extract_persinc_median(val):
    if isinstance(val, (int, float, np.integer, np.floating)):
        return float(val)
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    m = re.search(r"\(([^)]*?)\)", s)
    if not m:
        return np.nan
    inside = m.group(1)
    nums = re.findall(r"\$?\s*([\d][\d,]*)", inside)
    if len(nums) < 2:
        return np.nan
    try:
        low  = float(nums[0].replace(",", ""))
        high = float(nums[1].replace(",", ""))
        if np.isfinite(low) and np.isfinite(high) and high >= low:
            return (low + high) / 2.0
        return np.nan
    except Exception:
        return np.nan

merged["persinc_median"] = merged["persinc"].apply(extract_persinc_median)

# ==========================
# 7) Quick box plots
# ==========================
plt.figure(figsize=(12, 6))
cols_to_plot = ["persinc_median", "num_wfh", "num_of_work"]
plt.boxplot([merged[c].dropna() for c in cols_to_plot],
            labels=cols_to_plot, patch_artist=True, medianprops=dict(color="black"))
plt.title("Box Plots of Income Median, Work-from-Home Days, and Number of Work Types", fontsize=14)
plt.ylabel("Value", fontsize=12); plt.xticks(fontsize=11)
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.tight_layout(); plt.savefig("boxplot_persinc_wfh_work.png", dpi=300); plt.show()

# ==========================
# 8) AnyWFH consistency fix
# ==========================
merged["num_wfh"] = pd.to_numeric(merged["num_wfh"], errors="coerce").fillna(0).astype(int)
merged["anywfh"]  = merged["anywfh"].fillna("No")

mask_A = (merged["anywfh"] == "Yes") & (merged["num_wfh"] == 0)
merged.loc[mask_A, "anywfh"] = "No"

mask_B = (merged["anywfh"] == "No") & (merged["num_wfh"] > 0)
merged.loc[mask_B, "anywfh"] = "Yes"

# Save the cleaned wide table
merged.to_csv("person_demographics_travelmode_clean.csv", index=False, encoding="utf-8-sig")

# ==========================
# 9) Encoding pipeline
# ==========================
IN_FILE  = "person_demographics_travelmode_clean.csv"
OUT_CSV  = "person_demographics_travelmode_encoded.csv"
OUT_JSON = "encoding_codebook.json"

df = pd.read_csv(IN_FILE)

codebook = {
    "ordinal": {},
    "label": {},
    "one_hot": {},
    "multilabel": {},
    "boolean_to_int": [],
    "notes": {"source_file": IN_FILE, "generated_files": [OUT_CSV, OUT_JSON]}
}

# id columns to keep if present
id_cols = [c for c in ["persid", "hhid", "persno"] if c in df.columns]

# numeric coercion (safe)
for cand in ["persinc", "persinc_median", "num_of_work", "num_wfh", "num_to_office"]:
    if cand in df.columns:
        df[cand] = pd.to_numeric(df[cand], errors="coerce")

# 9.1 agegroup ordinal
def _age_start(s):
    if pd.isna(s): return 10**9
    m = re.search(r'(\d+)', str(s))
    return int(m.group(1)) if m else 10**9

if "agegroup" in df.columns:
    age_order = sorted(df["agegroup"].dropna().unique(), key=_age_start)
    age_map   = {lab: i for i, lab in enumerate(age_order)}
    df["agegroup_ord"] = df["agegroup"].map(age_map).astype("Int64")
    codebook["ordinal"]["agegroup_ord"] = {"source": "agegroup", "mapping": age_map}

# helpers
def _parse_list(v):
    if isinstance(v, (list, tuple, set)):
        return [str(x).strip() for x in v if str(x).strip()]
    if pd.isna(v):
        return []
    s = str(v).strip()
    if not s:
        return []
    s = s.strip("[]()")
    s = s.replace("'", "").replace('"', '')
    for sep in [";", ",", "|", "/"]:
        if sep in s:
            return [p.strip() for p in s.split(sep) if p.strip()]
    return [s] if s else []

def _safe_col(name):
    return re.sub(r"[^A-Za-z0-9]+", "_", str(name)).strip("_").lower()

# 9.2 Multilabel: wfh_day
if "wfh_day" in df.columns:
    day_lists = df["wfh_day"].apply(_parse_list)
    mlb_day = MultiLabelBinarizer(classes=["Mon","Tue","Wed","Thu","Fri","Sat","Sun"])
    wfh_ohe = pd.DataFrame(mlb_day.fit_transform(day_lists),
                           columns=[f"wfh_{c}" for c in mlb_day.classes_],
                           index=df.index)
    df = pd.concat([df, wfh_ohe], axis=1)
    codebook["multilabel"]["wfh_day"] = {
        "classes": list(mlb_day.classes_),
        "dummy_columns": list(wfh_ohe.columns)
    }

# 9.3 Multilabel: licence_type
if "licence_type" in df.columns:
    lic_lists = df["licence_type"].apply(_parse_list)
    lic_classes = sorted({item for sub in lic_lists for item in sub})
    mlb_lic = MultiLabelBinarizer(classes=lic_classes)
    lic_ohe = pd.DataFrame(mlb_lic.fit_transform(lic_lists),
                           columns=[f"lic_{_safe_col(c)}" for c in mlb_lic.classes_],
                           index=df.index)
    df = pd.concat([df, lic_ohe], axis=1)
    codebook["multilabel"]["licence_type"] = {
        "classes": list(mlb_lic.classes_),
        "dummy_columns": list(lic_ohe.columns)
    }

# ---------- NEW: Multilabel encode work_type ----------
if "work_type" in df.columns:
    # 固定类顺序，便于复现
    work_classes = ["fulltimework", "parttimework", "casualwork"]
    work_lists = df["work_type"].apply(_parse_list)
    mlb_work = MultiLabelBinarizer(classes=work_classes)
    work_ohe = pd.DataFrame(
        mlb_work.fit_transform(work_lists),
        columns=["work_fulltime", "work_parttime", "work_casual"],
        index=df.index
    )
    df = pd.concat([df, work_ohe], axis=1)
    codebook["multilabel"]["work_type"] = {
        "classes": work_classes,
        "dummy_columns": list(work_ohe.columns)
    }
# ------------------------------------------------------

# 9.4 Label-encode target
target_col = "main_journey_mode" if "main_journey_mode" in df.columns else None
if target_col:
    target_cats = sorted(df[target_col].dropna().astype(str).unique())
    tgt_map = {lab: i for i, lab in enumerate(target_cats)}
    df[target_col + "_le"] = df[target_col].astype(str).map(tgt_map).astype("Int64")
    codebook["label"][target_col + "_le"] = {"source": target_col, "mapping": tgt_map}

# 9.5 One-Hot for other object/category columns (exclude already handled)
exclude_cols = set(id_cols + [
    "persinc", "persinc_median", "num_of_work", "num_wfh", "num_to_office",
    "agegroup", "agegroup_ord",
    "wfh_day", "licence_type", "work_type",  # NEW: 排除 work_type 原字段
])
if target_col:
    exclude_cols.add(target_col)
    exclude_cols.add(target_col + "_le")

obj_cols = df.select_dtypes(include=["object","category"]).columns.tolist()
ohe_cols = [c for c in obj_cols if c not in exclude_cols]

for c in ohe_cols:
    cats = list(pd.Series(df[c].dropna().astype(str).unique()).sort_values())
    codebook["one_hot"][c] = {"categories": cats, "dummy_columns": []}

df_before = df.copy()
df = pd.get_dummies(df, columns=ohe_cols, drop_first=False)

new_cols = set(df.columns) - set(df_before.columns)
for c in ohe_cols:
    prefix = c + "_"
    dummies = sorted([col for col in new_cols if col.startswith(prefix)])
    codebook["one_hot"][c]["dummy_columns"] = dummies

# 9.6 booleans to int (if any)
bool_cols = df.select_dtypes(include=["bool"]).columns.tolist()
if bool_cols:
    df[bool_cols] = df[bool_cols].astype(int)
    codebook["boolean_to_int"] = bool_cols

# 9.7 Keep only IDs + numeric
numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
keep_cols = list(dict.fromkeys(id_cols + numeric_cols))
encoded_df = df[keep_cols].copy()

encoded_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(codebook, f, ensure_ascii=False, indent=2)

print(f"Saved CSV: {encoded_df.shape} -> {OUT_CSV}")
print(f"Saved Codebook: {OUT_JSON}")
