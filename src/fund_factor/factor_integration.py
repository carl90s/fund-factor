# -*- coding: utf-8 -*-
"""
因子整合 + 入池优化
===================
1. 筛选: |IC|>=0.03 且 |IC_IR|>=0.3
2. 三种整合方式:
   a) 简单平均 (z-score标准化后等权)
   b) ICIR加权 (|IC_IR|归一化后加权)
   c) LightGBM (时间切分 6:2:2)
3. 入池数量优化: 选Top N, 最大化下季度Top1/3命中率
"""
import pandas as pd, numpy as np, os, warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def _load_qic():
    p = os.path.join(OUTPUT_DIR, "qic_full.parquet")
    return pd.read_parquet(p) if os.path.exists(p) else None


def _load_qfactors():
    p = os.path.join(OUTPUT_DIR, "qfactors.parquet")
    return pd.read_parquet(p) if os.path.exists(p) else None


def filter_factors(ic_threshold=0.03, ir_threshold=0.3):
    """筛选满足 |IC|>=ic_threshold 且 |IC_IR|>=ir_threshold 的因子"""
    ic = _load_qic()
    if ic is None: return []
    # 取每个因子-赛道组合中IC均值绝对值最大的
    ic["abs_ic"] = ic["IC均值"].abs()
    ic["abs_ir"] = ic["IC_IR"].abs()
    passed = ic[(ic["abs_ic"] >= ic_threshold) & (ic["abs_ir"] >= ir_threshold)]
    factors = sorted(passed["因子"].unique())
    print(f"  因子筛选: {len(ic)} -> {len(factors)} 个 (|IC|>={ic_threshold}, |IR|>={ir_threshold})")
    if len(factors) == 0:
        print("  !! 无因子通过筛选, 降低阈值重试")
    return factors


def _prepare_panel(df_fv, factors):
    """准备面板 + sector映射, quarter x fund_code, 每列一个因子"""
    sub = df_fv[df_fv["factor_name"].isin(factors)].copy()
    if sub.empty: return pd.DataFrame(), pd.Series(), pd.Series()
    panel = sub.pivot_table(index=["quarter", "fund_code"],
                            columns="factor_name", values="factor_value",
                            aggfunc="first")
    panel = panel.groupby(level="fund_code").ffill().fillna(0)
    targets = sub.groupby(["quarter", "fund_code"])["fwd_ret"].first()
    # fund → sector 映射 (取每只基金第一条记录的sector)
    fund_sector = sub.groupby("fund_code")["sector"].first()
    return panel, targets, fund_sector


def method_simple_avg(panel):
    """方式1: z-score标准化后等权平均"""
    z = (panel - panel.mean()) / (panel.std() + 1e-10)
    return z.mean(axis=1)


def method_icir_weighted(panel, factors):
    """方式2: ICIR绝对值加权"""
    ic = _load_qic()
    if ic is None: return method_simple_avg(panel)
    # 每个因子取所有赛道中最大|IC_IR|
    weights = {}
    for fn in factors:
        sub = ic[ic["因子"] == fn]
        weights[fn] = sub["IC_IR"].abs().max() if len(sub) > 0 else 0
    total_w = sum(weights.values())
    if total_w == 0: return method_simple_avg(panel)
    z = (panel - panel.mean()) / (panel.std() + 1e-10)
    w_sum = pd.Series(0, index=z.index)
    for fn in factors:
        if fn in z.columns:
            w_sum += z[fn] * weights.get(fn, 0) / total_w
    return w_sum


def method_lgbm(panel, targets, factors):
    """方式3: LightGBM 时间切分(6:2:2), 预测下季度Top1/3概率"""
    try:
        import lightgbm as lgb
    except ImportError:
        print("  !! lightgbm 未安装, pip install lightgbm")
        return None, None

    if panel.empty or len(targets) == 0:
        return None, None

    # 对齐
    aligned = panel.join(targets.rename("target"), how="inner")
    if len(aligned) < 30:
        print(f"  !! 样本不足({len(aligned)}), 跳过LGBM")
        return None, None

    # 按时间排序
    aligned = aligned.reset_index().sort_values("quarter")
    quarters = sorted(aligned["quarter"].unique())
    n = len(quarters)
    if n < 5:
        print(f"  !! 季度数不足({n}), 跳过LGBM")
        return None, None

    train_end = int(n * 0.6)
    val_end = int(n * 0.8)
    train_qs = quarters[:train_end]
    val_qs = quarters[train_end:val_end]
    test_qs = quarters[val_end:]

    train_df = aligned[aligned["quarter"].isin(train_qs)]
    val_df = aligned[aligned["quarter"].isin(val_qs)]
    test_df = aligned[aligned["quarter"].isin(test_qs)]

    # 目标: 是否在当季度所有基金中排前1/3
    def make_label(df):
        thresh = df["target"].quantile(2/3)
        return (df["target"] >= thresh).astype(int)

    y_train = make_label(train_df)
    y_val = make_label(val_df)
    y_test = make_label(test_df)

    X_train = train_df[factors].values
    X_val = val_df[factors].values
    X_test = test_df[factors].values

    model = lgb.LGBMClassifier(n_estimators=100, max_depth=4, num_leaves=15,
                                min_child_samples=max(5, len(X_train)//50),
                                random_state=42, verbose=-1)
    model.fit(X_train, y_train,
              eval_set=[(X_val, y_val)],
              eval_metric="auc",
              callbacks=[lgb.early_stopping(10), lgb.log_evaluation(0)])

    # 全量预测 — 重建 MultiIndex
    X_all = aligned[factors].values
    pred_idx = pd.MultiIndex.from_frame(aligned[["quarter", "fund_code"]])
    preds = pd.Series(model.predict_proba(X_all)[:, 1], index=pred_idx)
    aligned_targets = pd.Series(aligned["target"].values, index=pred_idx)

    print(f"  LGBM: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    if model.best_score_:
        print(f"  LGBM best_iter={model.best_iteration_}, val_auc={model.best_score_['valid_0']['auc']:.4f}")

    return preds, model, aligned_targets


def optimize_pool_size(scores, targets, fund_sector=None, max_n=30):
    """
    入池优化: 按score排序选Top N, 计算下季度Top1/3命中率
    返回最优N及对应命中率
    """
    if scores is None or len(scores) == 0:
        return None

    aligned = pd.concat([scores.rename("score"), targets.rename("target")], axis=1).dropna()
    if len(aligned) < 10:
        return None
    if fund_sector is not None and len(fund_sector) > 0:
        aligned["sector"] = aligned.index.get_level_values("fund_code").map(fund_sector)
        sectors = aligned["sector"].dropna().unique()
    else:
        aligned["sector"] = "all"; sectors = ["all"]

    quarters = aligned.index.get_level_values(0).unique()
    results = []
    for q in quarters:
        q_data = aligned.xs(q, level=0)
        if len(q_data) < 3: continue
        for sec in sectors:
            sec_data = q_data[q_data["sector"] == sec]
            if len(sec_data) < 3: continue
            thresh = sec_data["target"].quantile(2/3)
            actual_top = sec_data["target"] >= thresh
            sorted_idx = sec_data["score"].sort_values(ascending=False).index
            for n in range(1, min(max_n, len(sec_data)) + 1):
                hit_rate = actual_top.loc[sorted_idx[:n]].mean()
                results.append({"quarter": q, "sector": sec, "n": n, "hit_rate": hit_rate, "total": len(sec_data)})
    if not results:
        return None

    df_opt = pd.DataFrame(results)
    avg_by_n = df_opt.groupby(["quarter", "n"])["hit_rate"].mean().reset_index().groupby("n")["hit_rate"].agg(["mean", "std", "count"]).reset_index()
    avg_by_n = avg_by_n[avg_by_n["count"] >= 3]  # 至少3期

    if avg_by_n.empty:
        return None

    best = avg_by_n.loc[avg_by_n["mean"].idxmax()]
    pct = best["mean"]; stdv = best["std"]; nn = int(best["n"])
    print(f"  最优入池: N={nn}, 命中率={pct:.1%} (±{stdv:.2f}) [赛道内平均]")

    return {"optimal_n": int(best["n"]), "hit_rate": float(best["mean"]),
            "by_n": avg_by_n}


def run(ic_threshold=0.03, ir_threshold=0.3):
    """主入口"""
    print("=" * 60)
    print("  因子整合与入池优化")
    print("=" * 60)

    factors = filter_factors(ic_threshold, ir_threshold)
    if not factors:
        return {}

    df_fv = _load_qfactors()
    if df_fv is None:
        print("  qfactors.parquet 不存在, 先运行 quarterly_ic.run()")
        return {}

    panel, targets, fund_sector = _prepare_panel(df_fv, factors)
    if panel.empty:
        print("  面板数据为空")
        return {}

    results = {}

    # 方式1: 简单平均
    print("\n  [1/3] 简单平均...")
    s1 = method_simple_avg(panel)
    opt1 = optimize_pool_size(s1, targets, fund_sector)
    results["simple_avg"] = {"scores": s1, "opt": opt1}

    # 方式2: ICIR加权
    print("\n  [2/3] ICIR加权...")
    s2 = method_icir_weighted(panel, factors)
    opt2 = optimize_pool_size(s2, targets, fund_sector)
    results["icir_weighted"] = {"scores": s2, "opt": opt2}

    # 方式3: LightGBM
    print("\n  [3/3] LightGBM...")
    s3, model, lgbm_targets = method_lgbm(panel, targets, factors)
    opt3 = optimize_pool_size(s3, lgbm_targets, fund_sector) if s3 is not None else None
    results["lgbm"] = {"scores": s3, "opt": opt3, "model": model}

    # 汇总
    print("\n  === 入池优化汇总 ===")
    print(f"  {'方式':<16} {'最优N':>6} {'命中率':>8}")
    print(f"  {'-'*32}")
    for name, label in [("simple_avg", "简单平均"), ("icir_weighted", "ICIR加权"), ("lgbm", "LightGBM")]:
        opt = results[name]["opt"]
        if opt:
            print(f"  {label:<16} {opt['optimal_n']:>6} {opt['hit_rate']:>8.1%}")
        else:
            print(f"  {label:<16} {'N/A':>6} {'N/A':>8}")

    # 保存综合分 + 入池曲线
    all_scores = []
    opt_curves = []
    for name, res in results.items():
        s = res["scores"]
        if s is not None and len(s) > 0:
            df_s = s.reset_index()
            df_s["method"] = name
            all_scores.append(df_s)
        opt = res.get("opt")
        if opt and "by_n" in opt:
            opt_curves.append(opt["by_n"].copy().assign(method=name))
    if all_scores:
        df_all = pd.concat(all_scores)
        df_all.to_parquet(os.path.join(OUTPUT_DIR, "composite_scores.parquet"), index=False)
        print(f"\n  综合分已保存: composite_scores.parquet")
    if opt_curves:
        df_opt = pd.concat(opt_curves)
        df_opt.to_parquet(os.path.join(OUTPUT_DIR, "pool_optimization.parquet"), index=False)
        print(f"  入池曲线已保存: pool_optimization.parquet")

    return results


if __name__ == "__main__":
    run()
