# -*- coding: utf-8 -*-
""" T2 持仓因子引擎（~12个）"""

import numpy as np
import pandas as pd
import os


def compute_t2_factors(df_holding: pd.DataFrame, df_industry: pd.DataFrame) -> dict:
    factors = {}

    # ---- 最新季度持仓分析 ----
    if df_holding is not None and len(df_holding) > 0:
        h = df_holding.dropna(subset=["weight"]).copy()
        if len(h) > 0:
            # 选出最新季度
            latest_q = h["quarter"].iloc[0]
            h_latest = h[h["quarter"] == latest_q]
            if len(h_latest) > 0:
                factors["前十大重仓集中度"] = h_latest["weight"].sum() / 100  # 占净值比例已是%
                factors["第一大重仓占比"] = h_latest["weight"].max() / 100
                factors["平均持仓市值_万元"] = h_latest["market_value"].mean()

        # 重仓股稳定性：相邻两季度重叠
        quarters = sorted(h["quarter"].unique(), reverse=True)
        if len(quarters) >= 2:
            q1_stocks = set(h[h["quarter"] == quarters[0]]["stock_code"].dropna())
            q2_stocks = set(h[h["quarter"] == quarters[1]]["stock_code"].dropna())
            if len(q1_stocks | q2_stocks) > 0:
                factors["重仓股稳定性"] = len(q1_stocks & q2_stocks) / max(len(q1_stocks), 1)
            else:
                factors["重仓股稳定性"] = np.nan
        else:
            factors["重仓股稳定性"] = np.nan

    # ---- 行业配置 ----
    if df_industry is not None and len(df_industry) > 0:
        ind = df_industry.dropna(subset=["weight"]).copy()
        if len(ind) > 0:
            latest_end = ind["end_date"].iloc[0]
            ind_latest = ind[ind["end_date"] == latest_end]
            if len(ind_latest) > 0:
                w = ind_latest["weight"] / 100
                factors["持仓行业HHI"] = (w ** 2).sum()
                factors["核心行业占比"] = w.max()
                # 行业偏离度：基金行业权重与均匀分布的差异
                n = len(w)
                if n > 1:
                    factors["行业偏离度"] = ((w - 1/n) ** 2).sum()
                else:
                    factors["行业偏离度"] = np.nan

    # 填充缺失
    for f in ["前十大重仓集中度", "第一大重仓占比", "平均持仓市值_万元",
              "重仓股稳定性", "持仓行业HHI", "核心行业占比", "行业偏离度"]:
        if f not in factors:
            factors[f] = np.nan

    return factors


def compute_t2_stock_financials(df_holding: pd.DataFrame, stock_fin_dir: str) -> dict:
    """从重仓股财务缓存 + 本地行情数据计算 PE/PB/ROE 中位数"""
    factors = {
        "重仓股PE中位数": np.nan, "重仓股PB中位数": np.nan,
        "重仓股ROE中位数": np.nan, "重仓股营收增速中位数": np.nan,
    }
    if df_holding is None or len(df_holding) == 0:
        return factors

    h = df_holding.dropna(subset=["stock_code"]).copy()
    if len(h) == 0:
        return factors

    latest_q = h["quarter"].iloc[0]
    h_latest = h[h["quarter"] == latest_q]
    stocks = h_latest["stock_code"].dropna().unique()

    # 从本地 data/stock_price_latest.parquet 获取最新收盘价
    import os as _os
    data_dir = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))), "data")
    price_file = _os.path.join(data_dir, "stock_price_latest.parquet")
    price_map = {}
    try:
        if _os.path.exists(price_file):
            df_p = pd.read_parquet(price_file)
            for _, row in df_p.iterrows():
                price_map[row["code"]] = row["close"]
    except Exception:
        pass

    # 持仓代码补后缀
    def add_suffix(c):
        c = str(c).zfill(6)
        return c + (".SZ" if c.startswith(("0", "3")) else ".SH")

    pe_vals, pb_vals, roe_vals, rev_growth_vals = [], [], [], []
    for code in stocks:
        fin_file = _os.path.join(stock_fin_dir, f"{code}.parquet")
        if not _os.path.exists(fin_file):
            continue
        df_fin = pd.read_parquet(fin_file)

        # 取最新报告期的财务数据（跳过标题行）
        row0 = df_fin.iloc[1] if len(df_fin) > 1 else None
        if row0 is None:
            continue

        # EPS 和 BVPS
        eps = None
        for col in ["基本每股收益", "稀释每股收益"]:
            if col in df_fin.columns:
                try:
                    eps = float(row0[col])
                    break
                except (ValueError, TypeError):
                    pass

        bvps = None
        for col in ["每股净资产", "每股净资产_最新股本"]:
            if col in df_fin.columns:
                try:
                    bvps = float(row0[col])
                    break
                except (ValueError, TypeError):
                    pass

        # ROE
        for col in df_fin.columns:
            if "ROE" in col.upper() or "净资产收益率" in col:
                try:
                    v = float(row0[col])
                    roe_vals.append(v)
                    break
                except (ValueError, TypeError):
                    pass

        # 营收增速
        for col in df_fin.columns:
            if "营业收入增长率" in col:
                try:
                    v = float(row0[col])
                    rev_growth_vals.append(v)
                    break
                except (ValueError, TypeError):
                    pass

        # PE/PB from price
        price = price_map.get(add_suffix(code))
        if price and eps and eps > 0:
            pe_vals.append(price / eps)
        if price and bvps and bvps > 0:
            pb_vals.append(price / bvps)

    factors["重仓股PE中位数"] = np.median(pe_vals) if pe_vals else np.nan
    factors["重仓股PB中位数"] = np.median(pb_vals) if pb_vals else np.nan
    factors["重仓股ROE中位数"] = np.median(roe_vals) if roe_vals else np.nan
    factors["重仓股营收增速中位数"] = np.median(rev_growth_vals) if rev_growth_vals else np.nan
    return factors
