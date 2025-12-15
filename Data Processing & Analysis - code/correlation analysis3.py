# run_feature_selection_fixed.py
import json, math, itertools, re
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.feature_selection import mutual_info_classif, f_classif
from scipy.stats import chi2_contingency
import matplotlib.pyplot as plt

DATA_CSV = "person_demographics_travelmode_encoded.csv"
CODEBOOK = "encoding_codebook.json"
TARGET   = "main_journey_mode_le"
ID_CAND  = ["persid", "hhid", "persno"]

# -------------------- 工具 --------------------
def load():
    df = pd.read_csv(DATA_CSV)
    with open(CODEBOOK, "r", encoding="utf-8") as f:
        cb = json.load(f)
    return df, cb

def get_ids(df):
    return [c for c in ID_CAND if c in df.columns]

def is_binary(s: pd.Series):
    vals = set(pd.Series(s).dropna().unique().tolist())
    return vals.issubset({0,1}) and len(vals) <= 2

def cramers_v_corrected(ct):
    chi2, p, dof, exp = chi2_contingency(ct, correction=False)
    n = ct.values.sum()
    phi2 = chi2 / max(n, 1)
    r, k = ct.shape
    phi2_corr = max(0, phi2 - ((k-1)*(r-1))/max(n-1, 1))
    r_corr = r - ((r-1)**2)/max(n-1, 1)
    k_corr = k - ((k-1)**2)/max(n-1, 1)
    v = math.sqrt(phi2_corr / max((k_corr-1), (r_corr-1), 1e-9))
    return v, chi2, p

def partial_eta_squared(F, k, n):
    return (F*(k-1)) / max((F*(k-1) + (n - k)), 1e-9)

def group_onehot_columns(cb):
    groups = {}
    for col, info in cb.get("one_hot", {}).items():
        groups[col] = [d for d in info.get("dummy_columns", [])]
    return groups

def group_multilabel_columns(cb):
    """
    读取 multilabel 组（如 wfh_day、licence_type/license_type、work_type/employment_type）
    返回：{组名: [dummy列名...]}，统一别名到规范键。
    """
    ml = {}
    ml_info = cb.get("multilabel", {}) or {}
    for name, info in ml_info.items():
        dummies = info.get("dummy_columns", []) or []
        ml[name] = dummies

    # 兼容 licence_type / license_type
    if "licence_type" not in ml and "license_type" in ml:
        ml["licence_type"] = ml["license_type"]

    # 兼容 work_type / employment_type
    if "work_type" not in ml and "employment_type" in ml:
        ml["work_type"] = ml["employment_type"]

    return ml

def reconstruct_categorical_from_ohe(df, cb, col):
    # 把一组 one-hot 还原为单一类别（用于 chi2/CRV）
    dummies = cb["one_hot"][col]["dummy_columns"]
    dummies = [d for d in dummies if d in df.columns]
    if not dummies: return None
    sub = df[dummies].fillna(0).astype(int)
    idx = sub.values.argmax(axis=1)
    row_max = sub.values.max(axis=1)
    cats = []
    for i, m in zip(idx, row_max):
        if m <= 0:
            cats.append(np.nan)
        else:
            dcol = dummies[i]
            cats.append(dcol[len(col)+1:])
    return pd.Series(cats, index=df.index, name=col)

def minmax01(s):
    s = np.asarray(s, dtype=float)
    a, b = np.nanmin(s), np.nanmax(s)
    if not np.isfinite(a) or not np.isfinite(b) or b - a <= 1e-12:
        return np.ones_like(s)
    return (s - a) / (b - a)

# ---------- 在 codebook 不全时，自动识别 multilabel 的组 ----------
def infer_licence_multilabel_columns(df):
    """
    返回 ('licence_type', [列...])；支持：
      1) 原始 Yes/No：carlicence/mbikelicence/otherlicence/nolicence
      2) one-hot：licence_type_* / license_type_*
    """
    cols = []
    raw = [c for c in ["carlicence","mbikelicence","otherlicence","nolicence"] if c in df.columns]
    if len(raw) >= 2:
        cols.extend(raw)
    oh = [c for c in df.columns if re.match(r"^(licen[cs]e_type)_", c, re.I)]
    if len(oh) >= 2:
        cols.extend(oh)
    cols = list(dict.fromkeys(cols))
    return ("licence_type", cols) if cols else (None, [])

def infer_work_type_multilabel_columns(df):
    """
    返回 ('work_type', [列...])；支持：
      1) 二值列：fulltimework, parttimework, casualwork, anywork（出现>=2列即视为一组）
      2) one-hot：emptype_*（如有）
    """
    cols = []

    base = [c for c in ["fulltimework","parttimework","casualwork","anywork"] if c in df.columns]
    if len(base) >= 2:
        cols.extend(base)

    emptype_oh = [c for c in df.columns if c.lower().startswith("emptype_")]
    if len(emptype_oh) >= 2:
        cols.extend(emptype_oh)

    cols = list(dict.fromkeys(cols))
    return ("work_type", cols) if cols else (None, [])

# -------------------- 去冗余（精简版） --------------------
def redundancy_numeric(df, cont_cols, thr=0.90):
    if not cont_cols:
        return cont_cols, []
    corr = df[cont_cols].corr(method="pearson").abs()
    np.fill_diagonal(corr.values, 0.0)
    to_drop, reasons = set(), []
    while True:
        max_val = corr.values.max()
        if max_val <= thr: break
        i, j = np.unravel_index(np.argmax(corr.values), corr.shape)
        a, b = corr.index[i], corr.columns[j]
        va, vb = df[a].var(skipna=True), df[b].var(skipna=True)
        drop = a if va < vb else b
        to_drop.add(drop)
        reasons.append((a, b, float(max_val), drop))
        corr.drop(index=drop, columns=drop, inplace=True)
    kept = [c for c in cont_cols if c not in to_drop]
    return kept, reasons

def redundancy_categorical(df, cb, thr=0.85, max_pairs=5000):
    """
    仅对“原始类别（由 OHE 还原）”做冗余裁剪；
    multilabel（wfh_day / licence_type / work_type）不在这里互裁。
    """
    groups = group_onehot_columns(cb)
    restored = {}
    for col in groups.keys():
        s = reconstruct_categorical_from_ohe(df, cb, col)
        if s is not None:
            restored[col] = s
    cols = list(restored.keys())
    to_drop, reasons = set(), []
    pairs = list(itertools.combinations(cols, 2))
    if len(pairs) > max_pairs:
        pairs = pairs[:max_pairs]
    for a, b in pairs:
        ct = pd.crosstab(restored[a], restored[b], dropna=True)
        if ct.size == 0: 
            continue
        v, chi2, p = cramers_v_corrected(ct)
        if v > thr:
            card_a = restored[a].nunique(dropna=True)
            card_b = restored[b].nunique(dropna=True)
            miss_a = restored[a].isna().mean()
            miss_b = restored[b].isna().mean()
            drop = a if (card_a > card_b or (card_a==card_b and miss_a>=miss_b)) else b
            to_drop.add(drop)
            reasons.append((a, b, float(v), drop))
    kept = [c for c in cols if c not in to_drop]
    return kept, reasons, restored

# -------------------- 打分 --------------------
def anova_scores(df, cont_cols, y):
    if not cont_cols: 
        return pd.DataFrame(columns=["feature","F","p","ETA2"])
    X = df[cont_cols].values
    F, p = f_classif(X, y)
    k = len(np.unique(y[~pd.isna(y)])); n = len(y)
    eta2 = [partial_eta_squared(F[i], k, n) for i in range(len(cont_cols))]
    return pd.DataFrame({"feature": cont_cols, "F": F, "p": p, "ETA2": eta2})

def chi2_scores(restored_cats: dict, y_num: pd.Series):
    res = []
    y_cat = y_num.astype("Int64")
    for col, s in restored_cats.items():
        ct = pd.crosstab(s, y_cat, dropna=True)
        if ct.size == 0: continue
        v, chi2, p = cramers_v_corrected(ct)
        res.append({"feature": col, "CHI2": chi2, "CHI2_p": p, "CRAMER_V": v})
    return pd.DataFrame(res)

def mi_scores(df, cb, y):
    """ 
    - 数值列做 MI；OHE 组按原始特征聚合（max）
    - multilabel 组（wfh_day、licence_type、work_type）按组聚合（max）
    - 其余非 OHE/非 multilabel 的数值列，按列名直接作为特征
    """
    ids = get_ids(df)
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()
    num_cols = [c for c in num_cols if c not in ids + [TARGET]]

    X = df[num_cols].fillna(0)
    discrete_mask = np.array([is_binary(X[c]) for c in num_cols])
    mi_col = mutual_info_classif(X.values, y, discrete_features=discrete_mask, random_state=42)
    mi_df = pd.DataFrame({"column": num_cols, "mi": mi_col})

    # OHE 组
    onehot_groups = group_onehot_columns(cb)

    # multilabel 组（含 wfh_day、licence_type、work_type）
    multilabel_groups = group_multilabel_columns(cb)

    # 若 codebook 未给出 licence_type / work_type，则从列名推断
    if "licence_type" not in multilabel_groups:
        lic_name, lic_cols = infer_licence_multilabel_columns(df)
        if lic_name and lic_cols:
            multilabel_groups[lic_name] = lic_cols
    if "work_type" not in multilabel_groups:
        wt_name, wt_cols = infer_work_type_multilabel_columns(df)
        if wt_name and wt_cols:
            multilabel_groups[wt_name] = wt_cols

    # 列 -> 原始特征映射（OHE）
    col2orig = {}
    for orig, dummies in onehot_groups.items():
        for d in dummies:
            if d in mi_df["column"].values:
                col2orig[d] = orig

    # 列 -> 多标签组映射（wfh_day / licence_type / work_type）
    col2ml = {}
    for ml_name, dummies in multilabel_groups.items():
        for d in dummies:
            if d in mi_df["column"].values:
                col2ml[d] = ml_name

    rows = []

    # 非 OHE / 非 multilabel 的列：直接计入
    for c, v in mi_df.itertuples(index=False):
        if c in col2orig or c in col2ml:
            continue
        rows.append({"feature": c, "MI": float(v)})

    # OHE：按原始特征 max
    for orig, dummies in onehot_groups.items():
        vals = [mi_df.loc[mi_df["column"]==d, "mi"].values[0] 
                for d in dummies if d in set(mi_df["column"].values)]
        if vals:
            rows.append({"feature": orig, "MI": float(np.max(vals))})

    # multilabel（wfh_day / licence_type / work_type）：按组 max
    for ml_name, dummies in multilabel_groups.items():
        vals = [mi_df.loc[mi_df["column"]==d, "mi"].values[0] 
                for d in dummies if d in set(mi_df["column"].values)]
        if vals:
            rows.append({"feature": ml_name, "MI": float(np.max(vals))})

    return pd.DataFrame(rows)

# -------------------- 主流程 --------------------
def main(top_k=20, corr_thr=0.90, v_thr=0.85):
    df, cb = load()
    ids = get_ids(df)
    assert TARGET in df.columns, f"找不到目标列 {TARGET}"
    y = df[TARGET].astype(int)

    # --- 仅对 wfh_day 做 num_wfh 的兜底派生（不涉及 num_to_office） ---
    ml_groups = group_multilabel_columns(cb)
    wfh_cols = ml_groups.get("wfh_day", [])
    if not wfh_cols:
        wfh_cols = [c for c in df.columns if c.lower().startswith("wfh_")]
    wfh_cols = [c for c in wfh_cols if c in df.columns]
    if "num_wfh" not in df.columns and wfh_cols:
        df["num_wfh"] = df[wfh_cols].fillna(0).astype(int).sum(axis=1)

    # --- 数值列（Pearson 去冗余）---
    all_num = df.select_dtypes(include=["number"]).columns.tolist()
    all_num = [c for c in all_num if c not in ids + [TARGET]]
    # 把 wfh_* 从数值冗余比较中排除（它们用组方式进入 MI，不逐列参与）
    cont_candidates = [c for c in all_num if c not in wfh_cols]
    cont_cols = [c for c in cont_candidates if not is_binary(df[c])]
    cont_kept, num_redund = redundancy_numeric(df, cont_cols, thr=corr_thr)

    # --- 类别冗余（仅对 OHE 还原后的“原始类别”）---
    cat_kept, cat_redund, restored = redundancy_categorical(df, cb, thr=v_thr)

    # --- 三路打分 ---
    df_anova = anova_scores(df, cont_kept, y)                         # 数值/有序列
    df_chi2  = chi2_scores({k: restored[k] for k in cat_kept}, y)     # 原始类别
    df_mi    = mi_scores(df, cb, y)                                   # 数值 + OHE聚合 + multilabel聚合（含 licence_type & work_type）

    # --- 融合评分 ---
    scores = pd.merge(df_mi, 
                      df_anova[["feature","F","p","ETA2"]],
                      on="feature", how="outer")
    scores = pd.merge(scores, 
                      df_chi2[["feature","CHI2","CHI2_p","CRAMER_V"]],
                      on="feature", how="outer")

    scores["MI_n"]    = minmax01(scores["MI"].fillna(0))
    scores["ETA2_n"]  = minmax01(scores["ETA2"].fillna(0))
    scores["CRV_n"]   = minmax01(scores["CRAMER_V"].fillna(0))

    # 综合分：MI 0.5，ANOVA 0.25，Chi2 0.25；缺失则按剩余项等权
    w_MI, w_A, w_C = 0.5, 0.25, 0.25
    def fuse(row):
        parts, weights = [], []
        if np.isfinite(row["MI_n"]):    parts.append(row["MI_n"]);   weights.append(w_MI)
        if np.isfinite(row["ETA2_n"]):  parts.append(row["ETA2_n"]); weights.append(w_A)
        if np.isfinite(row["CRV_n"]):   parts.append(row["CRV_n"]);  weights.append(w_C)
        if not parts: return np.nan
        w = np.array(weights); w = w / w.sum()
        return float(np.dot(w, np.array(parts)))
    scores["score"] = scores.apply(fuse, axis=1)
    scores.sort_values("score", ascending=False, inplace=True)
    scores["rank"] = np.arange(1, len(scores)+1)

    # --- 输出与图 ---
    scores.to_csv("feature_scores.csv", index=False, encoding="utf-8-sig")

    top_k = min(top_k, len(scores))
    top = scores.head(top_k)
    plt.figure(figsize=(10,5))
    plt.bar(top["feature"], top["score"])
    plt.xticks(rotation=60, ha="right")
    plt.title(f"Top-{top_k} Features by Fused Score")
    plt.tight_layout()
    plt.savefig("topk_fused_score.png", dpi=160)
    plt.close()

    # 数值冗余后的 Pearson 热力图（可选）
    if cont_kept:
        corr = df[cont_kept].corr(method="pearson")
        plt.figure(figsize=(8,6))
        plt.imshow(corr, aspect="auto")
        plt.xticks(range(len(cont_kept)), cont_kept, rotation=60, ha="right")
        plt.yticks(range(len(cont_kept)), cont_kept)
        plt.title("Pearson Correlation (Kept Numeric Features)")
        plt.colorbar()
        plt.tight_layout()
        plt.savefig("numeric_corr_kept.png", dpi=160)
        plt.close()

    print("Done. Files:")
    print(" - feature_scores.csv")
    print(" - topk_fused_score.png")
    print(" - numeric_corr_kept.png (if any)")
    print("冗余删除（numeric示例Top5）：", num_redund[:5], " ...")
    print("冗余删除（categorical示例Top5）：", cat_redund[:5], " ...")

if __name__ == "__main__":
    main(top_k=20, corr_thr=0.90, v_thr=0.85)
