# -*- coding: utf-8 -*-
"""
Step 3: 因子评价引擎 + Step 4: 结果输出
========================================
从 factor_matrix.parquet 加载全量因子，
进行四维评价（覆盖/区分/相关/稳定），输出报告和赛道对比面板。
"""

import pandas as pd
import numpy as np
import os
from scipy import stats

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")
INPUT_FILE = os.path.join(OUTPUT_DIR, "factor_matrix.parquet")


def load_factor_matrix():
    df = pd.read_parquet(INPUT_FILE)
    # P0-1 fix: 优先使用 factor_value_num，回退到 factor_value
    if "factor_value_num" in df.columns:
        df["factor_value_num"] = df["factor_value_num"]
    else:
        df["factor_value_num"] = pd.to_numeric(df["factor_value"], errors="coerce")
    df_num = df.dropna(subset=["factor_value_num"]).copy()
    pivot = df_num.pivot_table(index="fund_code", columns="factor_name",
                               values="factor_value_num", aggfunc="first")
    sector_map = df[["fund_code", "sector"]].drop_duplicates().set_index("fund_code")["sector"]
    return pivot, sector_map, df


def evaluate_coverage(pivot):
    """覆盖率分析"""
    n = len(pivot)
    cov = pivot.notna().sum().sort_values(ascending=False)
    rows = []
    for fname, cnt in cov.items():
        pct = cnt / n * 100
        grade = "A" if pct >= 80 else ("B" if pct >= 50 else ("C" if pct >= 20 else "D"))
        rows.append({"因子": fname, "覆盖数": cnt, "覆盖率%": round(pct, 1), "评级": grade})
    return pd.DataFrame(rows)


def evaluate_discrimination(pivot, sector_map):
    """区分度：芯片 vs 通信 t检验"""
    results = []
    sectors_in_data = sorted(sector_map.unique())
    if len(sectors_in_data) < 2:
        return pd.DataFrame()

    s1, s2 = sectors_in_data[0], sectors_in_data[1]
    codes1 = sector_map[sector_map == s1].index.intersection(pivot.index)
    codes2 = sector_map[sector_map == s2].index.intersection(pivot.index)

    for col in pivot.columns:
        vals1 = pivot.loc[codes1, col].dropna()
        vals2 = pivot.loc[codes2, col].dropna()
        if len(vals1) < 3 or len(vals2) < 3:
            results.append({"因子": col, f"{s1}均值": np.nan, f"{s2}均值": np.nan,
                            "差值": np.nan, "t值": np.nan, "p值": np.nan, "显著": "-"})
            continue
        m1, m2 = vals1.mean(), vals2.mean()
        t_stat, p_val = stats.ttest_ind(vals1, vals2, equal_var=False)
        sig = "***" if p_val < 0.01 else ("**" if p_val < 0.05 else ("*" if p_val < 0.1 else ""))
        n_factors = len(pivot.columns)
        p_adj = min(p_val * n_factors, 1.0)  # P1-3: Bonferroni 校正
        results.append({"因子": col, f"{s1}均值": round(m1, 4), f"{s2}均值": round(m2, 4),
                        "差值": round(m2 - m1, 4), "t值": round(t_stat, 3),
                        "p值": round(p_val, 4), "p_adj": round(p_adj, 4), "显著": sig})
    return pd.DataFrame(results).sort_values("p值")


def evaluate_correlation(pivot):
    """相关性：因子间 Pearson 相关系数，标记冗余对"""
    corr = pivot.corr()
    redundant = []
    cols = corr.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = corr.iloc[i, j]
            if abs(r) > 0.85:
                redundant.append({"因子A": cols[i], "因子B": cols[j], "相关系数": round(r, 3)})
    return corr, pd.DataFrame(redundant)


def evaluate_stability(pivot, sector_map):
    """P1-4 fix: 截面离散度（跨基金变异系数），非时序稳定性。时序稳定性需跨期数据。"""
    cv = pivot.std() / pivot.mean().abs()
    cv = cv.sort_values()
    return pd.DataFrame({"因子": cv.index, "截面离散度_CV": cv.values})


def main():
    print("=" * 60)
    print("  Step 3+4: 因子评价 + 结果输出")
    print("=" * 60)

    pivot, sector_map, df_raw = load_factor_matrix()
    print(f"\n  加载: {len(pivot)} 只基金, {len(pivot.columns)} 个因子")

    if len(pivot) == 0:
        print("  无基金数据,跳过评价")
        return

    # 3.1 覆盖率
    print("\n[1/5] 覆盖率分析...")
    df_cov = evaluate_coverage(pivot)
    print(f"  A级(>=80%): {(df_cov['评级']=='A').sum()} 个")
    print(f"  B级(>=50%): {(df_cov['评级']=='B').sum()} 个")
    print(f"  C/D级:      {(df_cov['评级'].isin(['C','D'])).sum()} 个")

    # 3.2 区分度
    print("\n[2/5] 区分度分析...")
    df_disc = evaluate_discrimination(pivot, sector_map)
    if len(df_disc) > 0:
        sig_count = (df_disc["显著"].str.contains(r"\*")).sum()
        print(f"  显著因子: {sig_count}/{len(df_disc)}")
    else:
        sig_count = 0
        print("  区分度: 仅1个赛道,跳过")

    # 3.3 相关性
    print("\n[3/5] 相关性分析...")
    corr_mat, df_red = evaluate_correlation(pivot)
    print(f"  冗余因子对(r>0.85): {len(df_red)}")
    if len(df_red) > 0:
        for _, r in df_red.iterrows():
            print(f"    {r['因子A'][:20]} <-> {r['因子B'][:20]}  r={r['相关系数']}")

    # 3.4 稳定性
    print("\n[4/5] 截面离散度分析...")
    df_stab = evaluate_stability(pivot, sector_map)

    print(f"\n  {'='*60}")
    print(f"  评价完成: {INPUT_FILE}")
    print(f"  {'='*60}")


if __name__ == "__main__":
    main()
