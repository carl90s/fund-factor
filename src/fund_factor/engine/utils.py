# -*- coding: utf-8 -*-
"""
公共工具函数
============
日收益率、年化、滚动窗口、回撤、VaR 等底层计算函数。
所有因子引擎共享此模块。
"""

import numpy as np
import pandas as pd


def calc_daily_return(nav: pd.Series) -> pd.Series:
    """计算日收益率: r_t = (nav_t - nav_{t-1}) / nav_{t-1}"""
    return nav.pct_change()


def annualize_return(total_return: float, years: float) -> float:
    """将累计收益率年化: (1+R)^(1/years) - 1"""
    if years <= 0 or total_return <= -1:
        return np.nan
    return (1 + total_return) ** (1 / years) - 1


def annualize_volatility(daily_returns: pd.Series) -> float:
    """年化波动率: std(日收益) * sqrt(252)"""
    return daily_returns.std() * np.sqrt(252)


def downside_volatility(daily_returns: pd.Series, target: float = 0.0) -> float:
    """下行波动率: std(日收益<target) * sqrt(252)"""
    downside = daily_returns[daily_returns < target]
    if len(downside) < 2:
        return np.nan
    return downside.std() * np.sqrt(252)


def max_drawdown(nav: pd.Series):
    """
    最大回撤及起止信息。
    返回 dict: mdd, peak_date, trough_date, recovery_date (or None if 未修复)
    """
    running_max = nav.expanding().max()
    drawdown = (nav - running_max) / running_max
    mdd = drawdown.min()
    trough_idx = drawdown.idxmin()
    peak_idx = running_max.loc[:trough_idx].idxmax()

    result = {
        "mdd": mdd,
        "peak_date": peak_idx,
        "trough_date": trough_idx,
        "recovery_date": None,
        "recovery_days": None,
    }

    # 修复时间：低点之后净值首次>=前高的日期
    after_trough = nav.loc[trough_idx:]
    peak_value = nav.loc[peak_idx]
    recovered = after_trough[after_trough >= peak_value]
    if len(recovered) > 0:
        result["recovery_date"] = recovered.index[0]
        result["recovery_days"] = (recovered.index[0] - trough_idx).days

    return result


def var_historical(daily_returns: pd.Series, confidence: float = 0.95) -> float:
    """VaR 历史模拟法：取日收益的分位数"""
    return daily_returns.quantile(1 - confidence)


def cvar_historical(daily_returns: pd.Series, confidence: float = 0.95) -> float:
    """CVaR：日收益 <= VaR 部分的均值"""
    var_val = var_historical(daily_returns, confidence)
    tail = daily_returns[daily_returns <= var_val]
    if len(tail) == 0:
        return np.nan
    return tail.mean()


def rolling_stat(daily_returns: pd.Series, window_days: int, func) -> pd.Series:
    """滚动窗口统计"""
    return daily_returns.rolling(window=window_days, min_periods=window_days).apply(func)


def win_rate(daily_returns: pd.Series) -> float:
    """胜率：日收益>0的天数占比"""
    return (daily_returns > 0).sum() / len(daily_returns)


def rolling_win_rate(daily_returns: pd.Series, window_days: int) -> float:
    """滚动胜率：滚动窗口累计收益>0的窗口占比"""
    cum_ret = daily_returns.rolling(window=window_days, min_periods=window_days).sum()
    return (cum_ret > 0).sum() / len(cum_ret)


def max_consecutive(daily_returns: pd.Series, positive: bool = True) -> int:
    """最大连续上涨/下跌天数。若无满足条件的天数，返回0"""
    cond = daily_returns > 0 if positive else daily_returns < 0
    if cond.sum() == 0:
        return 0
    streaks = cond.astype(int).groupby((cond != cond.shift()).cumsum()).cumsum()
    return int(streaks.max())


def sharpe_ratio(annual_return: float, annual_vol: float, rf: float = 0.0) -> float:
    """Sharpe 比率"""
    if annual_vol == 0:
        return np.nan
    return (annual_return - rf) / annual_vol


def sortino_ratio(annual_return: float, down_vol: float, rf: float = 0.0) -> float:
    """Sortino 比率"""
    if down_vol == 0 or np.isnan(down_vol):
        return np.nan
    return (annual_return - rf) / down_vol


def calmar_ratio(annual_return: float, mdd: float) -> float:
    """Calmar 比率"""
    if mdd == 0 or np.isnan(mdd):
        return np.nan
    return annual_return / abs(mdd)


def capm_beta(fund_returns: pd.Series, mkt_returns: pd.Series) -> float:
    """CAPM Beta"""
    aligned = pd.concat([fund_returns, mkt_returns], axis=1).dropna()
    if len(aligned) < 60:
        return np.nan
    return np.cov(aligned.iloc[:, 0], aligned.iloc[:, 1])[0][1] / np.var(aligned.iloc[:, 1])


def capm_alpha(fund_returns: pd.Series, mkt_returns: pd.Series, rf_daily: pd.Series = None) -> float:
    """CAPM Alpha (年化)"""
    aligned = pd.concat([fund_returns, mkt_returns], axis=1)
    aligned.columns = ["fund", "mkt"]
    if rf_daily is not None:
        aligned = aligned.join(rf_daily.rename("rf"))
    else:
        aligned["rf"] = 0.0
    aligned = aligned.dropna()
    if len(aligned) < 60:
        return np.nan

    excess_fund = aligned["fund"] - aligned["rf"]
    excess_mkt = aligned["mkt"] - aligned["rf"]
    beta = np.cov(excess_fund, excess_mkt)[0][1] / np.var(excess_mkt)
    alpha_daily = excess_fund.mean() - beta * excess_mkt.mean()
    return alpha_daily * 252


def tracking_error(fund_returns: pd.Series, mkt_returns: pd.Series) -> float:
    """跟踪误差"""
    aligned = pd.concat([fund_returns, mkt_returns], axis=1).dropna()
    return (aligned.iloc[:, 0] - aligned.iloc[:, 1]).std() * np.sqrt(252)


def up_capture(fund_returns: pd.Series, mkt_returns: pd.Series) -> float:
    """上涨捕获率"""
    aligned = pd.concat([fund_returns, mkt_returns], axis=1).dropna()
    aligned.columns = ["fund", "mkt"]
    up = aligned[aligned["mkt"] > 0]
    if len(up) < 5:
        return np.nan
    return up["fund"].sum() / up["mkt"].sum()


def down_capture(fund_returns: pd.Series, mkt_returns: pd.Series) -> float:
    """下跌捕获率"""
    aligned = pd.concat([fund_returns, mkt_returns], axis=1).dropna()
    aligned.columns = ["fund", "mkt"]
    down = aligned[aligned["mkt"] < 0]
    if len(down) < 5:
        return np.nan
    return down["fund"].sum() / abs(down["mkt"].sum())


def detect_bull_bear_phases(mkt_nav: pd.Series, threshold: float = 0.20, min_days: int = 60):
    """
    基于沪深300净值序列识别牛熊市区间。

    算法:
      1. 找到局部高点和低点（用rolling window避免噪音）
      2. 高点到低点跌幅 >= threshold → 熊市区间
      3. 低点到高点涨幅 >= threshold → 牛市区间
      4. 其余 → 震荡区间

    参数:
      mkt_nav: 市场净值序列 (index=date, values=price)
      threshold: 牛熊判定阈值 (默认20%)
      min_days: 最小持续天数，过滤短期波动

    返回:
      dict: {"bull": [(start, end), ...], "bear": [...], "shock": [...]}
    """
    # 用 60 天窗口平滑，找局部极值
    window = 60
    rolling_max = mkt_nav.rolling(window=window, center=True).max()
    rolling_min = mkt_nav.rolling(window=window, center=True).min()

    # 找转折点：局部高点和低点
    peaks = []
    troughs = []
    for i in range(window, len(mkt_nav) - window):
        dt = mkt_nav.index[i]
        if mkt_nav.iloc[i] == rolling_max.iloc[i]:
            peaks.append((dt, mkt_nav.iloc[i]))
        if mkt_nav.iloc[i] == rolling_min.iloc[i]:
            troughs.append((dt, mkt_nav.iloc[i]))

    if len(peaks) < 2 or len(troughs) < 2:
        return {"bull": [], "bear": [], "shock": [(mkt_nav.index[0], mkt_nav.index[-1], 0.0)]}

    # 合并峰谷序列，按时序排列
    turning_points = [(dt, val, "peak") for dt, val in peaks] + \
                     [(dt, val, "trough") for dt, val in troughs]
    turning_points.sort()

    # 过滤：同类型连续出现时只保留极值
    filtered = [turning_points[0]]
    for tp in turning_points[1:]:
        if tp[2] == filtered[-1][2]:
            # 同类型：peaks 取更高，troughs 取更低
            if (tp[2] == "peak" and tp[1] > filtered[-1][1]) or \
               (tp[2] == "trough" and tp[1] < filtered[-1][1]):
                filtered[-1] = tp
        else:
            filtered.append(tp)

    # 划分牛熊区间
    phases = {"bull": [], "bear": [], "shock": []}
    i = 0
    while i < len(filtered) - 1:
        start_dt, start_val, start_type = filtered[i]
        end_dt, end_val, end_type = filtered[i + 1]
        change = (end_val - start_val) / start_val

        if start_type == "peak" and end_type == "trough" and change <= -threshold:
            # 峰→谷，跌幅超阈值 = 熊市
            if (end_dt - start_dt).days >= min_days:
                phases["bear"].append((start_dt, end_dt, change))
        elif start_type == "trough" and end_type == "peak" and change >= threshold:
            # 谷→峰，涨幅超阈值 = 牛市
            if (end_dt - start_dt).days >= min_days:
                phases["bull"].append((start_dt, end_dt, change))
        else:
            # 震荡
            if (end_dt - start_dt).days >= min_days:
                phases["shock"].append((start_dt, end_dt, change))
        i += 1

    return phases


def compute_phase_return(fund_nav: pd.Series, phases: list) -> float:
    """
    计算基金在给定区间列表中的总累计收益。
    将所有同类型区间拼接：用最早期初净值和最晚期末净值计算。
    """
    if not phases:
        return np.nan

    all_dates = fund_nav.index
    # 收集所有属于该类型区间的交易日
    in_phase = pd.Series(False, index=all_dates)
    for start_dt, end_dt, _ in phases:
        in_phase[(all_dates >= start_dt) & (all_dates <= end_dt)] = True

    phase_nav = fund_nav[in_phase]
    if len(phase_nav) < 2:
        return np.nan

    return (phase_nav.iloc[-1] - phase_nav.iloc[0]) / phase_nav.iloc[0]
