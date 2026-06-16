# -*- coding: utf-8 -*-
"""
因子分层分析 + 多空净值
=======================
- 每季度按因子值5等分(默认) → 各组下季度平均收益
- 多空组合: 顶层组 - 底层组, 跟踪累计净值
- 输出: stratification.parquet (分层汇总) + longshort.parquet (多空时序)
"""
import pandas as pd, numpy as np, os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def run(n_layers=5):
    """主入口: 分层 + 多空"""
    fv_path = os.path.join(OUTPUT_DIR, "qfactors.parquet")
    if not os.path.exists(fv_path):
        print("  请先运行 quarterly_ic.run()")
        return None, None

    df = pd.read_parquet(fv_path)
    print(f"  因子值数据: {len(df)} 条, {df['quarter'].nunique()} 期, {df['fund_code'].nunique()} 只基金")

    # 每季度每因子分组
    results = []
    longshort_records = []

    for q, gq in df.groupby("quarter"):
        for fn, gf in gq.groupby("factor_name"):
            vals = gf["factor_value"].dropna()
            if len(vals) < n_layers:
                continue
            # 5等分 (每个组尽量等量)
            gf = gf.dropna(subset=["factor_value", "fwd_ret"]).copy()
            gf["layer"] = pd.qcut(gf["factor_value"], n_layers, labels=False, duplicates="drop")
            if gf["layer"].nunique() < n_layers:
                continue

            layer_ret = gf.groupby("layer")["fwd_ret"].mean()
            top_ret = layer_ret.get(n_layers - 1, np.nan)
            bot_ret = layer_ret.get(0, np.nan)
            ls_ret = top_ret - bot_ret if not np.isnan(top_ret) and not np.isnan(bot_ret) else np.nan

            row = {"quarter": q, "factor_name": fn, "ls_ret": ls_ret, "n_funds": len(gf)}
            for lv in range(n_layers):
                row[f"L{lv+1}_ret"] = layer_ret.get(lv, np.nan)
                row[f"L{lv+1}_n"] = int((gf["layer"] == lv).sum())
            results.append(row)
            longshort_records.append({"quarter": q, "factor_name": fn, "ls_ret": ls_ret})

    df_strat = pd.DataFrame(results)
    df_strat.to_parquet(os.path.join(OUTPUT_DIR, "stratification.parquet"), index=False)

    df_ls = pd.DataFrame(longshort_records)
    df_ls.to_parquet(os.path.join(OUTPUT_DIR, "longshort.parquet"), index=False)

    # 汇总: 每个因子平均多空收益
    summary = df_strat.groupby("factor_name").agg(
        平均多空收益=("ls_ret", "mean"),
        多空胜率=("ls_ret", lambda x: (x > 0).mean()),
        样本期数=("quarter", "nunique"),
    ).sort_values("平均多空收益", ascending=False)

    print(f"\n  分层结果: {len(df_strat)} 条 -> stratification.parquet")
    print(f"  多空数据: {len(df_ls)} 条 -> longshort.parquet")

    # 打印TOP因子
    print("\n  === 多空收益 Top 10 ===")
    for i, (fn, r) in enumerate(summary.head(10).iterrows()):
        print(f"  {i+1:>2}. {fn[:30]:30s} ls={r['平均多空收益']:+.4f}  win={r['多空胜率']:.1%}  n={int(r['样本期数'])}")

    return df_strat, df_ls


def build_longshort_nav():
    """构建多空累计净值 (所有因子的多空收益率时序平均)"""
    ls_path = os.path.join(OUTPUT_DIR, "longshort.parquet")
    if not os.path.exists(ls_path):
        return None
    df = pd.read_parquet(ls_path)
    # 每期所有因子多空收益平均
    agg = df.groupby("quarter")["ls_ret"].mean().sort_index()
    nav = (1 + agg).cumprod()
    return nav


if __name__ == "__main__":
    run()
