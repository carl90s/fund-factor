# -*- coding: utf-8 -*-
""" T4 经理/评级因子引擎（~10个）"""

import numpy as np
import pandas as pd


def compute_t4_factors(fund_code: str, df_manager: pd.DataFrame,
                       df_rating: pd.DataFrame, df_company: pd.DataFrame) -> dict:
    factors = {}

    # ---- 基金经理 ----
    if df_manager is not None and len(df_manager) > 0:
        mgr = df_manager[df_manager["current_fund_code"] == fund_code]
        if len(mgr) > 0:
            factors["基金经理从业年限"] = mgr["tenure_days"].max() / 365.25
            factors["基金经理在管规模_亿"] = mgr["aum"].max()
            factors["基金经理最佳回报"] = mgr["best_return"].max()
        else:
            factors["基金经理从业年限"] = np.nan
            factors["基金经理在管规模_亿"] = np.nan
            factors["基金经理最佳回报"] = np.nan
    else:
        factors["基金经理从业年限"] = np.nan
        factors["基金经理在管规模_亿"] = np.nan
        factors["基金经理最佳回报"] = np.nan

    # ---- 评级 ----
    if df_rating is not None and len(df_rating) > 0:
        r = df_rating[df_rating["fund_code"] == fund_code]
        if len(r) > 0:
            # 匹配实际列名
            col_map = {c: c for c in r.columns}
            for actual_col, fname in [
                ("晨星", "晨星评级"),
                ("rating_sh", "上海证券评级"),
                ("rating_zs", "招商证券评级"),
                ("rating_ja", "济安金信评级"),
            ]:
                if actual_col in r.columns:
                    v = r[actual_col].iloc[0]
                    try:
                        factors[fname] = float(v)
                    except (ValueError, TypeError):
                        factors[fname] = np.nan
                else:
                    factors[fname] = np.nan
        else:
            for fname in ["晨星评级", "上海证券评级", "招商证券评级", "济安金信评级"]:
                factors[fname] = np.nan
    else:
        for fname in ["晨星评级", "上海证券评级", "招商证券评级", "济安金信评级"]:
            factors[fname] = np.nan

    # ---- 公司（P1-2 fix: 从 manager 匹配所属公司）----
    if df_company is not None and len(df_company) > 0 and df_manager is not None and len(df_manager) > 0:
        mgr = df_manager[df_manager["current_fund_code"] == fund_code]
        if len(mgr) > 0:
            mgr_company = mgr["company"].iloc[0]
            # 前缀匹配：manager 表简称 "中欧基金" -> company 表全称 "中欧基金管理有限公司"
            matched = df_company[df_company["company"].str.contains(mgr_company[:4], na=False, regex=False)]
            if len(matched) > 0:
                factors["基金公司管理规模_亿"] = matched["total_aum"].iloc[0]
                factors["基金公司经理数"] = matched["manager_count"].iloc[0]
                factors["基金公司产品数"] = matched["fund_count"].iloc[0]
            else:
                factors["基金公司管理规模_亿"] = np.nan
                factors["基金公司经理数"] = np.nan
                factors["基金公司产品数"] = np.nan
        else:
            factors["基金公司管理规模_亿"] = np.nan
            factors["基金公司经理数"] = np.nan
            factors["基金公司产品数"] = np.nan
    else:
        factors["基金公司管理规模_亿"] = np.nan
        factors["基金公司经理数"] = np.nan
        factors["基金公司产品数"] = np.nan

    return factors
