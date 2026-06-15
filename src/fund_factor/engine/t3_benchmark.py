# -*- coding: utf-8 -*-
""" T3 基准/归因因子引擎（~18个）"""

import numpy as np
import pandas as pd

from .utils import (
    calc_daily_return, annualize_return, annualize_volatility, max_drawdown,
    sharpe_ratio, sortino_ratio, calmar_ratio,
    capm_beta, capm_alpha, tracking_error, up_capture, down_capture,
    downside_volatility, detect_bull_bear_phases, compute_phase_return,
)


def compute_t3_factors(df_nav: pd.DataFrame, df_benchmark: pd.DataFrame,
                       df_rf: pd.DataFrame) -> dict:
    factors = {}

    nav = df_nav.set_index("trade_date")["unit_nav"].dropna()
    if len(nav) < 252:
        return factors

    returns = calc_daily_return(nav).dropna()
    last_date = nav.index[-1]

    # ---- 基准对齐 ----
    benchmark = df_benchmark.set_index("trade_date")["close"].dropna()
    mkt_returns = calc_daily_return(benchmark).dropna()
    aligned_idx = returns.index.intersection(mkt_returns.index)

    # 无风险利率日化
    rf = df_rf.set_index("trade_date")["rate"].dropna()
    rf_daily = rf / 100 / 252  # 年化% -> 日化

    # ---- 相对收益 ----
    for label, years in [("1Y", 1), ("3Y", 3)]:
        w = years * 252
        if len(nav) >= w and len(benchmark) >= w:
            f_ret = (nav.iloc[-1] - nav.iloc[-w]) / nav.iloc[-w]
            b_ret = (benchmark.iloc[-1] - benchmark.iloc[-w]) / benchmark.iloc[-w]
            factors[f"相对沪深300超额_{label}"] = f_ret - b_ret
        else:
            factors[f"相对沪深300超额_{label}"] = np.nan

    # ---- 风险调整比率 ----
    if len(returns) >= 252:
        w = min(252, len(nav))
        total_ret = (nav.iloc[-1] - nav.iloc[-w]) / nav.iloc[-w]
        ann_ret = annualize_return(total_ret, w / 252)
        ann_vol = annualize_volatility(returns)
        down_vol = downside_volatility(returns)
        mdd = max_drawdown(nav)["mdd"]

        # 取最近的无风险利率
        rf_rate = rf.iloc[-1] if len(rf) > 0 else 0.0

        factors["Sharpe比率"] = sharpe_ratio(ann_ret, ann_vol, rf_rate / 100)
        factors["Sortino比率"] = sortino_ratio(ann_ret, down_vol, rf_rate / 100)
        factors["Calmar比率"] = calmar_ratio(ann_ret, mdd)
    else:
        factors["Sharpe比率"] = np.nan
        factors["Sortino比率"] = np.nan
        factors["Calmar比率"] = np.nan

    # ---- CAPM ----
    aligned = pd.concat([returns, mkt_returns], axis=1).dropna()
    aligned.columns = ["fund", "mkt"]
    if len(aligned) >= 252:
        aligned_rf = aligned.join(rf_daily.rename("rf"), how="left").fillna(0)
        factors["CAPM_Beta"] = capm_beta(returns, mkt_returns)
        factors["CAPM_Alpha_年化"] = capm_alpha(returns, mkt_returns, aligned_rf["rf"])
        factors["跟踪误差"] = tracking_error(returns, mkt_returns)

        # 信息比率
        te = factors["跟踪误差"]
        if te and te > 0:
            excess = (aligned["fund"] - aligned["mkt"]).mean() * 252
            factors["信息比率"] = excess / te
        else:
            factors["信息比率"] = np.nan

        # Treynor
        beta = factors["CAPM_Beta"]
        if beta and beta > 0:
            factors["Treynor比率"] = (ann_ret - rf_rate / 100) / beta
        else:
            factors["Treynor比率"] = np.nan
    else:
        for f in ["CAPM_Beta", "CAPM_Alpha_年化", "跟踪误差", "信息比率", "Treynor比率"]:
            factors[f] = np.nan

    # ---- 捕获率 ----
    factors["上涨捕获率"] = up_capture(returns, mkt_returns)
    factors["下跌捕获率"] = down_capture(returns, mkt_returns)

    # ---- 牛熊震荡（v2: 峰谷识别法）----
    # 用沪深300净值序列识别牛熊区间
    benchmark_nav = df_benchmark.set_index("trade_date")["close"].loc[aligned_idx]
    phases = detect_bull_bear_phases(benchmark_nav, threshold=0.20, min_days=60)
    fund_nav_aligned = nav.loc[aligned_idx]

    factors["牛市收益"] = compute_phase_return(fund_nav_aligned, phases["bull"])
    factors["熊市收益"] = compute_phase_return(fund_nav_aligned, phases["bear"])
    factors["震荡市收益"] = compute_phase_return(fund_nav_aligned, phases["shock"])

    # 附：识别到的牛熊区间数量
    factors["牛市区间数"] = len(phases["bull"])
    factors["熊市区间数"] = len(phases["bear"])

    return factors
