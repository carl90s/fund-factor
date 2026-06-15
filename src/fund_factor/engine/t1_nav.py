# -*- coding: utf-8 -*-
"""
T1 净值因子引擎（~28个）
========================
仅依赖基金净值序列。输入为单只基金的日频净值 DataFrame，
输出为该基金的全部 T1 因子值。
"""

import numpy as np
import pandas as pd

from .utils import (
    calc_daily_return, annualize_return, annualize_volatility,
    downside_volatility, max_drawdown, var_historical, cvar_historical,
    rolling_win_rate, win_rate, max_consecutive,
)


def compute_t1_factors(df_nav: pd.DataFrame) -> dict:
    """
    输入: df_nav 必须含 trade_date, unit_nav 列
    输出: 因子名->值的字典
    """
    nav = df_nav.set_index("trade_date")["unit_nav"].dropna()
    if len(nav) < 10:
        return {}

    returns = calc_daily_return(nav).dropna()
    factors = {}
    last_date = nav.index[-1]

    # ---- 收益能力 ----
    # 近1/3/5年年化
    for label, years in [("1Y", 1), ("3Y", 3), ("5Y", 5)]:
        window_days = years * 252
        if len(nav) >= window_days:
            start_val = nav.iloc[-window_days]
            end_val = nav.iloc[-1]
            total_ret = (end_val - start_val) / start_val
            factors[f"年化收益_{label}"] = annualize_return(total_ret, years)
            factors[f"累计收益_{label}"] = total_ret
        else:
            factors[f"年化收益_{label}"] = np.nan
            factors[f"累计收益_{label}"] = np.nan

    # YTD
    year_start = pd.Timestamp(f"{last_date.year}-01-01")
    if year_start in nav.index or nav.index[0] <= year_start:
        ytd_nav = nav[nav.index >= year_start]
        if len(ytd_nav) >= 1:
            factors["YTD收益"] = (ytd_nav.iloc[-1] - ytd_nav.iloc[0]) / ytd_nav.iloc[0]
        else:
            factors["YTD收益"] = np.nan
    else:
        factors["YTD收益"] = np.nan

    # 近1/3/6月收益
    for label, months in [("1M", 1), ("3M", 3), ("6M", 6)]:
        window_days = months * 21
        if len(nav) >= window_days:
            factors[f"近{label}收益"] = (nav.iloc[-1] - nav.iloc[-window_days]) / nav.iloc[-window_days]
        else:
            factors[f"近{label}收益"] = np.nan

    # 2020年以来
    d2020 = pd.Timestamp("2020-01-02")
    if nav.index[0] <= d2020:
        nav_2020 = nav[nav.index >= d2020]
        start_val = nav_2020.iloc[0]
        end_val = nav_2020.iloc[-1]
        years_2020 = (nav_2020.index[-1] - nav_2020.index[0]).days / 365.25
        factors["2020以来累计收益"] = (end_val - start_val) / start_val
        factors["2020以来年化收益"] = annualize_return(factors["2020以来累计收益"], years_2020)
    else:
        factors["2020以来累计收益"] = np.nan
        factors["2020以来年化收益"] = np.nan

    # 日均收益率
    factors["日均收益率"] = returns.mean()

    # ---- 风险控制 ----
    if len(returns) >= 252:
        factors["年化波动率"] = annualize_volatility(returns)
        factors["下行波动率"] = downside_volatility(returns)
        mdd_info = max_drawdown(nav)
        factors["最大回撤"] = mdd_info["mdd"]
        factors["最大回撤起始日"] = str(mdd_info["peak_date"].date()) if mdd_info["peak_date"] else None
        factors["最大回撤恢复天数"] = mdd_info["recovery_days"]
        factors["VaR_95"] = var_historical(returns, 0.95)
        factors["VaR_99"] = var_historical(returns, 0.99)
        factors["CVaR_95"] = cvar_historical(returns, 0.95)
    else:
        for f in ["年化波动率", "下行波动率", "最大回撤", "最大回撤起始日", "最大回撤恢复天数",
                   "VaR_95", "VaR_99", "CVaR_95"]:
            factors[f] = np.nan

    # 最大单日涨跌幅
    factors["最大单日涨幅"] = returns.max()
    factors["最大单日跌幅"] = returns.min()

    # ---- 收益稳定性 ----
    factors["正收益天数占比"] = win_rate(returns)
    # P1-1 fix: 月度复合收益
    monthly_ret = returns.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    factors["月胜率"] = (monthly_ret > 0).sum() / max(len(monthly_ret), 1)
    if len(returns) >= 504:  # 2年
        factors["滚动1年胜率"] = rolling_win_rate(returns, 252)
    else:
        factors["滚动1年胜率"] = np.nan

    q_ret = returns.resample("QE").sum()
    if len(q_ret) >= 8:
        factors["季胜率"] = (q_ret > 0).sum() / len(q_ret)
    else:
        factors["季胜率"] = np.nan

    factors["连续上涨最大天数"] = max_consecutive(returns, True)
    factors["连续下跌最大天数"] = max_consecutive(returns, False)

    return factors
