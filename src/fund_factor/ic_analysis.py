# -*- coding: utf-8 -*-
"""
全量因子 IC 分析 + 综合报告
============================
按月频调仓，计算所有可历史回滚因子的 IC/IR/月胜率，
按赛道独立计算，输出完整分析报告。
"""

import pandas as pd
import numpy as np
import json
import os
from scipy import stats

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE_DIR = os.path.join(PROJECT_ROOT, "cache")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")

import sys
sys.path.insert(0, PROJECT_ROOT)
from fund_factor.engine import (
    calc_daily_return, annualize_return, annualize_volatility,
    downside_volatility, max_drawdown, var_historical, cvar_historical,
    win_rate, rolling_win_rate, max_consecutive, sortino_ratio,
    calmar_ratio,
)


_nav_cache = None

def load_fund_nav(code):
    """加载单只基金净值 (使用内存缓存)"""
    global _nav_cache
    if _nav_cache is None:
        _nav_cache = {}
        nav_dir = os.path.join(CACHE_DIR, "fund_nav")
        if os.path.exists(nav_dir):
            for f in os.listdir(nav_dir):
                if f.endswith(".parquet"):
                    c = f.replace(".parquet", "")
                    try:
                        _nav_cache[c] = pd.read_parquet(os.path.join(nav_dir, f)).set_index("trade_date")["unit_nav"].dropna()
                    except: pass
    return _nav_cache.get(code)


def load_benchmark():
    bm = pd.read_parquet(os.path.join(CACHE_DIR, "benchmark.parquet"))
    return bm.set_index("trade_date")["close"].dropna()


def load_rf():
    rf = pd.read_parquet(os.path.join(CACHE_DIR, "risk_free.parquet"))
    rf = rf.set_index("trade_date")["rate"].dropna() / 100 / 252  # 日化
    return rf


def compute_all_factors(nav, bm_nav, rf_daily, t):
    """在时点 t 计算全部可滚动因子"""
    nav = nav[nav.index <= t]
    if len(nav) < 10:
        return {}
    r = calc_daily_return(nav).dropna()
    f = {}

    # ---- 收益 ----
    for label, days in [("1M", 21), ("3M", 63), ("6M", 126)]:
        if len(nav) >= days:
            f[f"近{label}收益"] = (nav.iloc[-1] - nav.iloc[-days]) / nav.iloc[-days]
    for label, years in [("1Y", 1), ("3Y", 3), ("5Y", 5)]:
        w = years * 252
        if len(nav) >= w:
            ret = (nav.iloc[-1] - nav.iloc[-w]) / nav.iloc[-w]
            f[f"年化收益_{label}"] = annualize_return(ret, years)
            f[f"累计收益_{label}"] = ret
    if nav.index[0] <= pd.Timestamp("2020-01-02"):
        n20 = nav[nav.index >= "2020-01-02"]
        if len(n20) > 1:
            yrs = (n20.index[-1] - n20.index[0]).days / 365.25
            cum = (n20.iloc[-1] - n20.iloc[0]) / n20.iloc[0]
            f["2020以来累计收益"] = cum
            f["2020以来年化收益"] = annualize_return(cum, yrs)

    f["日均收益率"] = r.mean()

    # ---- 风险 ----
    if len(r) >= 252:
        f["年化波动率"] = annualize_volatility(r)
        f["下行波动率"] = downside_volatility(r)
        mdd = max_drawdown(nav)
        f["最大回撤"] = mdd["mdd"]
        f["VaR_95"] = var_historical(r, 0.95)
        f["VaR_99"] = var_historical(r, 0.99)
        f["CVaR_95"] = cvar_historical(r, 0.95)
    f["最大单日涨幅"] = r.max()
    f["最大单日跌幅"] = r.min()

    # ---- 稳定性 ----
    f["正收益天数占比"] = win_rate(r)
    monthly = r.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    f["月胜率"] = (monthly > 0).sum() / max(len(monthly), 1)
    if len(r) >= 504:
        f["滚动1年胜率"] = rolling_win_rate(r, 252)
    f["连续上涨最大天数"] = max_consecutive(r, True)
    f["连续下跌最大天数"] = max_consecutive(r, False)

    # ---- 相对基准 ----
    bm = bm_nav[bm_nav.index <= t]
    if len(bm) >= 252 and len(nav) >= 252:
        bm_r = calc_daily_return(bm).dropna()
        aligned = pd.concat([r, bm_r], axis=1).dropna()
        aligned.columns = ["fund", "mkt"]
        if len(aligned) >= 252:
            # 超额
            for label, years in [("1Y", 1), ("3Y", 3)]:
                w = years * 252
                if len(nav) >= w and len(bm) >= w:
                    fr = (nav.iloc[-1] - nav.iloc[-w]) / nav.iloc[-w]
                    br = (bm.iloc[-1] - bm.iloc[-w]) / bm.iloc[-w]
                    f[f"相对沪深300超额_{label}"] = fr - br

            # Sharpe/Sortino/Calmar
            w = min(252, len(nav))
            ann_r = annualize_return((nav.iloc[-1] - nav.iloc[-w]) / nav.iloc[-w], w / 252)
            ann_v = annualize_volatility(r)
            dv = downside_volatility(r)
            md = max_drawdown(nav)["mdd"]
            rf_at_t = rf_daily[rf_daily.index <= t].iloc[-1] * 252 if len(rf_daily) > 0 else 0
            f["Sharpe比率"] = (ann_r - rf_at_t) / ann_v if ann_v != 0 else np.nan
            f["Sortino比率"] = (ann_r - rf_at_t) / dv if dv and dv != 0 else np.nan
            f["Calmar比率"] = ann_r / abs(md) if md and md != 0 else np.nan

            # Beta/Alpha
            aligned_rf = aligned.join(rf_daily.rename("rf"), how="left").fillna(0)
            excess_f = aligned["fund"] - aligned_rf["rf"]
            excess_m = aligned["mkt"] - aligned_rf["rf"]
            cov = np.cov(excess_f, excess_m)
            beta = cov[0][1] / np.var(excess_m) if np.var(excess_m) > 0 else np.nan
            f["CAPM_Beta"] = beta
            f["CAPM_Alpha_年化"] = (excess_f.mean() - beta * excess_m.mean()) * 252 if not np.isnan(beta) else np.nan
            te = (aligned["fund"] - aligned["mkt"]).std() * np.sqrt(252)
            f["跟踪误差"] = te
            f["信息比率"] = (aligned["fund"] - aligned["mkt"]).mean() * 252 / te if te > 0 else np.nan
            f["Treynor比率"] = (ann_r - rf_at_t) / beta if beta and beta > 0 else np.nan

            # 捕获率
            up = aligned[aligned["mkt"] > 0]
            down = aligned[aligned["mkt"] < 0]
            f["上涨捕获率"] = up["fund"].sum() / up["mkt"].sum() if len(up) >= 5 else np.nan
            f["下跌捕获率"] = down["fund"].sum() / abs(down["mkt"].sum()) if len(down) >= 5 else np.nan

    return f


def run_full_ic():
    print("=" * 60)
    print("  全量因子 IC 分析")
    print("=" * 60)

    from fund_factor.sectors import generate_fund_list
    sec_cfg = generate_fund_list()

    all_nav = {}
    code_to_sector = {}
    for sname, cfg in sec_cfg.items():
        for code in cfg["a_only_codes"]:
            nav = load_fund_nav(code)
            if nav is not None and len(nav) > 20:
                all_nav[code] = nav
                code_to_sector[code] = sname

    bm_nav = load_benchmark()
    rf_daily = load_rf()

    # 月频时点
    all_dates = sorted(set().union(*[set(nav.index) for nav in all_nav.values()]))
    month_ends = pd.Series(all_dates, index=all_dates).resample("ME").last().dropna()
    month_ends = [d for d in month_ends if d >= pd.Timestamp("2021-01-01") and d <= pd.Timestamp("2026-05-31")]

    # 收集所有出现的因子名
    all_factor_names = set()
    raw_ics = {}  # {factor_name: {sector: [ic_values]}}

    for ti, t in enumerate(month_ends):
        valid = {}
        for code, nav in all_nav.items():
            factors = compute_all_factors(nav, bm_nav, rf_daily, t)
            if not factors:
                continue
            next_m_end = t + pd.DateOffset(months=1)
            fwd_nav = nav[nav.index <= next_m_end]
            if len(fwd_nav) < 2 or t not in nav.index:
                continue
            fwd_ret = (fwd_nav.iloc[-1] - nav.loc[t]) / nav.loc[t]
            valid[code] = {"factors": factors, "fwd_ret": fwd_ret}

        for sname in sec_cfg:
            s_codes = [c for c in valid if code_to_sector.get(c) == sname]
            if len(s_codes) < 5:
                continue

            # 收集该赛道所有因子的值
            fac_vals = {fn: ([], []) for fn in set().union(*[set(valid[c]["factors"].keys()) for c in s_codes])}
            for c in s_codes:
                for fn, fv in valid[c]["factors"].items():
                    fac_vals[fn][0].append(fv)
                    fac_vals[fn][1].append(valid[c]["fwd_ret"])

            for fn, (vals, rets) in fac_vals.items():
                if len(vals) < 5:
                    continue
                ic, _ = stats.spearmanr(vals, rets)
                if np.isnan(ic):
                    continue
                all_factor_names.add(fn)
                if fn not in raw_ics:
                    raw_ics[fn] = {}
                if sname not in raw_ics[fn]:
                    raw_ics[fn][sname] = []
                raw_ics[fn][sname].append(ic)

    # 汇总统计
    results = []
    for fn in sorted(all_factor_names):
        for sname in sec_cfg:
            ics = raw_ics.get(fn, {}).get(sname, [])
            if len(ics) < 5:
                continue
            ic_mean = np.mean(ics)
            ic_std = np.std(ics)
            ic_ir = ic_mean / ic_std if ic_std > 0 else 0
            monthly_win = sum(1 for x in ics if x > 0) / len(ics)
            results.append({
                "因子": fn, "赛道": sname, "截面数": len(ics),
                "IC均值": round(ic_mean, 4), "IC_IR": round(ic_ir, 3),
                "月胜率": round(monthly_win, 3),
                "IC>0": int(sum(1 for x in ics if x > 0)),
                "IC<0": int(sum(1 for x in ics if x < 0)),
            })

    df = pd.DataFrame(results)
    df.to_parquet(os.path.join(OUTPUT_DIR, "ic_full.parquet"), index=False)
    return df, raw_ics, all_factor_names


def generate_report(df_ic, raw_ics, all_factor_names):
    """生成完整 Markdown 报告"""
    lines = []
    lines.append("# 全量因子 IC 分析报告\n")
    lines.append(f"> 生成日期: {pd.Timestamp.now().strftime('%Y-%m-%d')}")
    lines.append("> 方法: 月频调仓，赛道内 Spearman 秩相关")
    lines.append(f"> 截面: 2021-01 ~ 2026-05，65 个月度截面")
    lines.append("> 基金: 芯片半导体 22只 + 通信5G 13只 = 35只\n")

    # 读取静态因子矩阵获取因子分组和覆盖率
    fm = pd.read_parquet(os.path.join(OUTPUT_DIR, "factor_matrix.parquet"))
    pivot = fm.pivot_table(index="fund_code", columns="factor_name",
                           values="factor_value_num", aggfunc="first")
    static_coverage = pivot.notna().sum()
    static_count = len(pivot)

    # 按 T1~T4 分组
    t1_factors = [f for f in all_factor_names if any(
        k in f for k in ["收益", "波动", "回撤", "VaR", "CVaR", "涨幅", "跌幅", "胜率", "连续", "日均", "月胜", "季胜", "滚动"])]
    t2_factors = [f for f in all_factor_names if any(
        k in f for k in ["重仓", "行业", "HHI", "PE", "PB", "ROE", "营收", "集中度", "市值", "偏离"])]
    t3_factors = [f for f in all_factor_names if any(
        k in f for k in ["Sharpe", "Sortino", "Calmar", "CAPM", "Beta", "Alpha", "Treynor",
                         "跟踪", "信息比", "捕获", "超额", "牛", "熊", "震荡", "区间"])]
    t4_factors = [f for f in all_factor_names if any(
        k in f for k in ["经理", "公司", "晨星", "上海证券", "招商证券", "济安"])]
    combined = set(t1_factors + t2_factors + t3_factors + t4_factors)
    other = [f for f in all_factor_names if f not in combined]

    sections = [
        ("T1 净值因子（可滚动，月度 IC 可用）", t1_factors),
        ("T2 持仓因子（季频更新，IC 仅季末截面有效）", t2_factors),
        ("T3 基准/归因因子（可滚动）", t3_factors),
        ("T4 经理/评级因子（时点数据，不适用月度 IC）", t4_factors),
    ]

    for title, factor_list in sections:
        lines.append(f"\n## {title}\n")
        if not factor_list:
            lines.append("\n*(此类因子未纳入月度 IC 计算)*\n")
            continue

        for fn in sorted(factor_list):
            lines.append(f"\n### {fn}\n")

            cov_val = static_coverage.get(fn, 0)
            cov_pct = cov_val / static_count * 100 if static_count > 0 else 0
            lines.append(f"- **静态覆盖率**: {int(cov_val)}/{static_count} ({cov_pct:.0f}%)")

            # IC 数据
            has_ic = False
            for sname in ["芯片半导体", "通信5G"]:
                sub = df_ic[(df_ic["因子"] == fn) & (df_ic["赛道"] == sname)]
                if len(sub) == 0:
                    continue
                has_ic = True
                r = sub.iloc[0]
                lines.append(f"- **{sname}** | 截面数: {int(r['截面数'])} | IC均值: {r['IC均值']:+.4f} | "
                           f"IC_IR: {r['IC_IR']:+.3f} | 月胜率: {r['月胜率']:.1%} | "
                           f"多: {int(r['IC>0'])} 空: {int(r['IC<0'])}")

            if not has_ic:
                lines.append("- **IC**: 不适用（见下方说明）")

            # 计算逻辑说明
            logic = get_factor_logic(fn)
            lines.append(f"- **计算逻辑**: {logic}")

    # 不可计算因子
    lines.append("\n## 不可计算因子说明\n")
    static_factors = set(pivot.columns)
    ic_factors = set(all_factor_names)
    missing = static_factors - ic_factors
    for fn in sorted(missing):
        lines.append(f"- **{fn}**: {get_missing_reason(fn)}")

    report = "\n".join(lines)
    print(f"\n  IC分析完成")


def get_factor_logic(fn):
    logic_map = {
        "近1M收益": "过去21个交易日净值变化率",
        "近3M收益": "过去63个交易日净值变化率",
        "近6M收益": "过去126个交易日净值变化率",
        "年化收益_1Y": "(1+近252日累计收益)^(1/1)-1",
        "年化收益_3Y": "(1+近756日累计收益)^(1/3)-1",
        "年化收益_5Y": "(1+近1260日累计收益)^(1/5)-1",
        "累计收益_1Y": "过去252日累计收益率",
        "累计收益_3Y": "过去756日累计收益率",
        "累计收益_5Y": "过去1260日累计收益率",
        "2020以来累计收益": "自2020-01-02起累计收益",
        "2020以来年化收益": "自2020-01-02起年化收益",
        "日均收益率": "所有日收益率的算术均值",
        "年化波动率": "std(日收益)*sqrt(252)",
        "下行波动率": "std(日收益<0)*sqrt(252)",
        "最大回撤": "max(1-净值/历史前高)",
        "VaR_95": "日收益率5%分位数（历史模拟法）",
        "VaR_99": "日收益率1%分位数",
        "CVaR_95": "日收益率≤VaR_95的均值",
        "最大单日涨幅": "max(日收益率)",
        "最大单日跌幅": "min(日收益率)",
        "正收益天数占比": "日收益>0的天数/总天数",
        "月胜率": "月度复合收益>0的月数/总月数",
        "滚动1年胜率": "滚动252日累计>0的窗口占比",
        "连续上涨最大天数": "日收益>0的最长连续天数",
        "连续下跌最大天数": "日收益<0的最长连续天数",
        "Sharpe比率": "(年化收益-无风险利率)/年化波动率",
        "Sortino比率": "(年化收益-无风险利率)/下行波动率",
        "Calmar比率": "年化收益/|最大回撤|",
        "CAPM_Beta": "Cov(R_fund,R_mkt)/Var(R_mkt)",
        "CAPM_Alpha_年化": "[mean(R_fund-Rf)-Beta*mean(R_mkt-Rf)]*252",
        "跟踪误差": "std(R_fund-R_mkt)*sqrt(252)",
        "信息比率": "mean(R_fund-R_mkt)*252/跟踪误差",
        "Treynor比率": "(年化收益-Rf)/Beta",
        "上涨捕获率": "市场上涨时基金累计收益/市场累计收益",
        "下跌捕获率": "市场下跌时基金累计收益/|市场累计收益|",
        "相对沪深300超额_1Y": "基金近1年收益-沪深300近1年收益",
        "相对沪深300超额_3Y": "基金近3年收益-沪深300近3年收益",
    }
    return logic_map.get(fn, "详见因子体系.xlsx 原始定义")


def get_missing_reason(fn):
    reasons = {
        "最大回撤起始日": "日期型因子，不参与 IC 计算",
        "最大回撤恢复天数": "需修复日期匹配",
        "牛市收益": "全市场统一划分，非月度滚动可算",
        "熊市收益": "全市场统一划分，非月度滚动可算",
        "震荡市收益": "全市场统一划分，非月度滚动可算",
        "牛市区间数": "全市场统一划分",
        "熊市区间数": "全市场统一划分",
        "前十大重仓集中度": "持仓数据季频，仅在季末截面有效，IC截面数不足",
        "第一大重仓占比": "同上",
        "平均持仓市值_万元": "同上",
        "重仓股稳定性": "同上",
        "持仓行业HHI": "同上",
        "核心行业占比": "同上",
        "行业偏离度": "同上",
        "重仓股PE中位数": "同上，且 PE 由最新财报 EPS 反推",
        "重仓股PB中位数": "同上",
        "重仓股ROE中位数": "同上",
        "重仓股营收增速中位数": "同上",
        "基金经理从业年限": "时点数据，月度间无变化或仅事件驱动变化",
        "基金经理在管规模_亿": "同上",
        "基金经理最佳回报": "同上",
        "基金公司管理规模_亿": "同上",
        "基金公司经理数": "同上",
        "基金公司产品数": "同上",
        "晨星评级": "评级数据半年度/年度更新",
        "上海证券评级": "同上",
        "招商证券评级": "同上",
        "济安金信评级": "同上",
    }
    return reasons.get(fn, "未纳入月度IC分析")


if __name__ == "__main__":
    df_ic, raw_ics, all_factors = run_full_ic()
    generate_report(df_ic, raw_ics, all_factors)
    print(f"\n  全量 IC 数据的 {len(df_ic)} 条")
