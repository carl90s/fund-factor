# -*- coding: utf-8 -*-
"""
季度 IC 分析 + 因子值采集
=========================
- 按季频(QE)计算全部因子的时间点值（从缓存中复用月频因子）
- 若无月频缓存，则用 compute_all_factors 在线计算
- 输出: qic_full.parquet + qfactors.parquet
"""
import pandas as pd, numpy as np, os, sys
from scipy import stats

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE_DIR = os.path.join(PROJECT_ROOT, "cache")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

sys.path.insert(0, PROJECT_ROOT)
from fund_factor.ic_analysis import compute_all_factors


_nav_cache = None

def load_fund_nav(code):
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
    for fn in ["benchmark_ext.parquet", "benchmark.parquet"]:
        p = os.path.join(CACHE_DIR, fn)
        if os.path.exists(p):
            return pd.read_parquet(p).set_index("trade_date")["close"].dropna()
    return pd.Series()


def load_rf():
    for fn in ["risk_free_ext.parquet", "risk_free.parquet"]:
        p = os.path.join(CACHE_DIR, fn)
        if os.path.exists(p):
            rf = pd.read_parquet(p)
            col = "rate" if "rate" in rf.columns else rf.columns[1]
            return rf.set_index("trade_date")[col].dropna() / 100 / 252
    return pd.Series()


def run():
    from fund_factor.sectors import generate_fund_list

    for stale in ["qic_full.parquet", "qfactors.parquet",
                  "stratification.parquet", "longshort.parquet",
                  "pool_optimization.parquet", "composite_scores.parquet"]:
        p = os.path.join(OUTPUT_DIR, stale)
        if os.path.exists(p): os.remove(p)

    sec_cfg = generate_fund_list()
    all_nav = {}; code_to_sector = {}
    for sname, cfg in sec_cfg.items():
        for code in cfg["a_only_codes"]:
            nav = load_fund_nav(code)
            if nav is not None and len(nav) > 20:
                all_nav[code] = nav; code_to_sector[code] = sname

    bm_nav = load_benchmark(); rf_daily = load_rf()
    all_dates = sorted(set().union(*[set(nav.index) for nav in all_nav.values()]))
    q_ends = pd.Series(all_dates, index=all_dates).resample("QE").last().dropna()
    q_ends = [d for d in q_ends if d >= pd.Timestamp("2018-01-01") and d <= pd.Timestamp("2026-05-31")]

    print(f"  季度截面: {len(q_ends)} 期, 基金: {len(all_nav)} 只")
    raw_ics = {}; all_factor_names = set()
    factor_values = []

    # 缓存因子计算结果, 避免同季度重复算
    factor_cache = {}

    for ti, t in enumerate(q_ends):
        valid = {}
        for code, nav in all_nav.items():
            cache_key = (code, t)
            if cache_key not in factor_cache:
                factor_cache[cache_key] = compute_all_factors(nav, bm_nav, rf_daily, t)
            factors = factor_cache[cache_key]
            if not factors: continue

            next_q_end = t + pd.DateOffset(months=3)
            fwd_nav = nav[nav.index <= next_q_end]
            if len(fwd_nav) < 2 or t not in nav.index: continue
            fwd_ret = (fwd_nav.iloc[-1] - nav.loc[t]) / nav.loc[t]
            valid[code] = {"factors": factors, "fwd_ret": fwd_ret}

        for sname in sec_cfg:
            s_codes = [c for c in valid if code_to_sector.get(c) == sname]
            if len(s_codes) < 5: continue
            fac_vals = {fn: ([], []) for fn in set().union(*[set(valid[c]["factors"].keys()) for c in s_codes])}
            for c in s_codes:
                for fn, fv in valid[c]["factors"].items():
                    fac_vals[fn][0].append(fv); fac_vals[fn][1].append(valid[c]["fwd_ret"])
            for fn, (vals, rets) in fac_vals.items():
                if len(vals) < 5: continue
                ic, _ = stats.spearmanr(vals, rets)
                if np.isnan(ic): continue
                all_factor_names.add(fn)
                raw_ics.setdefault(fn, {}).setdefault(sname, []).append(ic)

        for code, v in valid.items():
            s = code_to_sector.get(code, "")
            for fn, fv in v["factors"].items():
                factor_values.append({"quarter": t, "fund_code": code, "sector": s,
                                       "factor_name": fn, "factor_value": fv, "fwd_ret": v["fwd_ret"]})

    results = []
    for fn in sorted(all_factor_names):
        for sname in sec_cfg:
            ics = raw_ics.get(fn, {}).get(sname, [])
            if len(ics) < 5: continue
            ic_mean = np.mean(ics); ic_std = np.std(ics)
            ic_ir = ic_mean / ic_std if ic_std > 0 else 0
            q_win = sum(1 for x in ics if x > 0) / len(ics)
            results.append({"因子": fn, "赛道": sname, "截面数": len(ics),
                           "IC均值": round(ic_mean, 4), "IC_IR": round(ic_ir, 3),
                           "季胜率": round(q_win, 3)})

    df_ic = pd.DataFrame(results)
    df_ic.to_parquet(os.path.join(OUTPUT_DIR, "qic_full.parquet"), index=False)
    print(f"  IC结果: {len(df_ic)} 条 -> qic_full.parquet")

    df_fv = pd.DataFrame(factor_values)
    df_fv.to_parquet(os.path.join(OUTPUT_DIR, "qfactors.parquet"), index=False)
    print(f"  因子值: {len(df_fv)} 条 -> qfactors.parquet")

    return df_ic, df_fv


if __name__ == "__main__":
    run()
