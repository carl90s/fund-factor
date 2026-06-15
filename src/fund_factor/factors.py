# -*- coding: utf-8 -*-
"""
Step 2: 因子计算引擎
====================
加载缓存数据，遍历所有基金，计算 T1~T4 全部因子。
"""

import pandas as pd
import numpy as np
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE_DIR = os.path.join(PROJECT_ROOT, "cache")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

sys.path.insert(0, PROJECT_ROOT)
from fund_factor.engine.t1_nav import compute_t1_factors
from fund_factor.engine.t2_holding import compute_t2_factors, compute_t2_stock_financials
from fund_factor.engine.t3_benchmark import compute_t3_factors
from fund_factor.engine.t4_manager import compute_t4_factors
from fund_factor.sectors import get_fund_codes as load_fund_codes


def collect_factors(factors_dict: dict, code: str, sector: str, all_factors: list):
    for fname, fval in factors_dict.items():
        if fval is None:
            fval = np.nan
        all_factors.append({"fund_code": code, "sector": sector,
                            "factor_name": fname, "factor_value": fval})


def main():
    print("=" * 60)
    print("  Step 2: 因子计算引擎 (T1~T4)")
    print("=" * 60)

    codes, code_to_sector = load_fund_codes()
    nav_dir = os.path.join(CACHE_DIR, "fund_nav")
    holding_dir = os.path.join(CACHE_DIR, "fund_holding")
    industry_dir = os.path.join(CACHE_DIR, "fund_industry")
    stock_fin_dir = os.path.join(CACHE_DIR, "stock_financial")

    # 加载共享数据
    df_benchmark = pd.read_parquet(os.path.join(CACHE_DIR, "benchmark.parquet"))
    df_rf = pd.read_parquet(os.path.join(CACHE_DIR, "risk_free.parquet"))
    df_manager = pd.read_parquet(os.path.join(CACHE_DIR, "fund_manager.parquet"))
    df_rating = pd.read_parquet(os.path.join(CACHE_DIR, "fund_rating.parquet"))
    df_company = pd.read_parquet(os.path.join(CACHE_DIR, "fund_company.parquet"))

    all_factors = []
    total_valid = 0

    for i, code in enumerate(codes, 1):
        sector = code_to_sector.get(code, "未知")
        nav_file = os.path.join(nav_dir, f"{code}.parquet")
        hold_file = os.path.join(holding_dir, f"{code}.parquet")
        ind_file = os.path.join(industry_dir, f"{code}.parquet")

        if not os.path.exists(nav_file):
            continue

        df_nav = pd.read_parquet(nav_file)
        df_holding = pd.read_parquet(hold_file) if os.path.exists(hold_file) else None
        df_industry = pd.read_parquet(ind_file) if os.path.exists(ind_file) else None

        # T1
        f1 = compute_t1_factors(df_nav)
        collect_factors(f1, code, sector, all_factors)

        # T2
        f2 = compute_t2_factors(df_holding, df_industry)
        f2_fin = compute_t2_stock_financials(df_holding, stock_fin_dir)
        f2.update(f2_fin)
        collect_factors(f2, code, sector, all_factors)

        # T3
        f3 = compute_t3_factors(df_nav, df_benchmark, df_rf)
        collect_factors(f3, code, sector, all_factors)

        # T4
        f4 = compute_t4_factors(code, df_manager, df_rating, df_company)
        collect_factors(f4, code, sector, all_factors)

        all_valid = sum(1 for v in {**f1, **f2, **f3, **f4}.values()
                        if not (isinstance(v, float) and np.isnan(v)))
        total_valid += all_valid
        print(f"  [{i:>2}/{len(codes)}] {code} {sector} -> {all_valid} 个有效因子")

    # 保存 — 分两列：数值 + 文本（避免混合类型）
    if not all_factors:
        print("  无数据可保存,清空旧输出")
        # 写入空文件 + 删除旧 IC 数据,防止下游读到过期数据
        pd.DataFrame(columns=["fund_code","sector","factor_name","factor_value_str","factor_value_num"])\
          .to_parquet(os.path.join(OUTPUT_DIR, "factor_matrix.parquet"), index=False)
        for stale in ["ic_full.parquet", "factor_full_table.parquet"]:
            p = os.path.join(OUTPUT_DIR, stale)
            if os.path.exists(p): os.remove(p)
        return
    df_out = pd.DataFrame(all_factors)
    df_out["factor_value_str"] = df_out["factor_value"].astype(str)
    df_out["factor_value_num"] = pd.to_numeric(df_out["factor_value"], errors="coerce")
    df_out = df_out.drop(columns=["factor_value"])  # 删除原始混合列
    out_file = os.path.join(OUTPUT_DIR, "factor_matrix.parquet")
    df_out.to_parquet(out_file, index=False)

    print(f"\n  {'='*60}")
    print(f"  全部因子计算完成: {len(df_out)} 条记录")
    print(f"  输出: {out_file}")
    print(f"  {'='*60}")

    # 统计（使用数值列）
    df_num = df_out.dropna(subset=["factor_value_num"]).copy()
    pivot = df_num.pivot_table(index="fund_code", columns="factor_name", values="factor_value_num")
    print(f"\n  覆盖 {len(pivot)} 只基金, {len(pivot.columns)} 个因子")
    coverage = pivot.notna().sum().sort_values(ascending=False)
    for fname, cnt in coverage.items():
        pct = cnt / len(pivot) * 100
        bar = "#" * int(pct / 5)
        print(f"    {fname:<25s} {cnt:>2}/{len(pivot)} ({pct:5.1f}%) {bar}")


if __name__ == "__main__":
    main()
