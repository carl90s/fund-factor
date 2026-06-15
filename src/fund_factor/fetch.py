# -*- coding: utf-8 -*-
"""
Step 1: 数据获取
===============
Step 1.1: 基金筛选 → 最终名单确认

从 AKShare 拉取全市场基金，按赛道关键词筛选，过滤后输出最终基金名单。

赛道定义：
  - 芯片半导体：半导体、芯片、集成电路
  - 通信5G：    通信、5G、信息产业

过滤规则：
  - 仅保留主动权益型：股票型、混合型-偏股、混合型-灵活、混合型-平衡
  - 排除：ETF、ETF联接、指数基金、C类份额
  - 排除名称含"联接""指数"的基金

输出：
  - sector_funds.json：两赛道的基金代码列表
  - 终端打印最终名单供人工确认
"""

import akshare as ak
import pandas as pd
import json
import os
import sys
import time


# ============================================================
# 配置（从 sectors_config.json 加载）
# ============================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "sector_funds.json")
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
from fund_factor.sectors import load_config, generate_fund_list
CONFIG = load_config()
SECTORS = {s["name"]: {"keywords": s["keywords"]} for s in CONFIG["sectors"]}
EQUITY_TYPES = CONFIG["fund_filter"]["types"]
EXCLUDE_KEYWORDS = CONFIG["fund_filter"]["exclude_keywords"]


# ============================================================
# 1. 拉取全市场基金列表
# ============================================================
def fetch_all_funds() -> pd.DataFrame:
    """从 AKShare 拉取全市场基金名称与类型"""
    print("[1/4] 拉取全市场基金列表...")
    df = ak.fund_name_em()
    print(f"      全市场基金总数: {len(df)}")
    print(f"      列名: {list(df.columns)}")
    return df


# ============================================================
# 2. 赛道关键词匹配
# ============================================================
def filter_by_sector(df: pd.DataFrame, sector_name: str, cfg: dict) -> pd.DataFrame:
    """按赛道关键词匹配 + 过滤"""
    # 仅保留主动权益型
    df_equity = df[df["基金类型"].isin(EQUITY_TYPES)].copy()
    print(f"\n[2/4] 筛选赛道「{sector_name}」")
    print(f"      主动权益基金池: {len(df_equity)} 只")

    # 关键词匹配
    mask = pd.Series(False, index=df_equity.index)
    for kw in cfg["keywords"]:
        mask = mask | df_equity["基金简称"].str.contains(kw, na=False)
    matched = df_equity[mask].copy()

    # 排除 ETF/联接/指数
    for ex in EXCLUDE_KEYWORDS:
        matched = matched[~matched["基金简称"].str.contains(ex, na=False)]

    print(f"      关键词匹配后: {len(matched)} 只（已排除 ETF/联接/指数）")
    return matched


# ============================================================
# 3. 去 C 类份额
# ============================================================
def remove_c_shares(df: pd.DataFrame) -> pd.DataFrame:
    """去除 C 类份额，保留 A 类或主份额"""
    # C类通常以C结尾，如 "某某混合C"、"某某股票C"
    is_c = df["基金简称"].str.contains(r"C$|C类$", na=False, regex=True)
    df_clean = df[~is_c].copy()
    return df_clean


# ============================================================
# 4. 输出名单
# ============================================================
def print_fund_list(sector_name: str, df: pd.DataFrame):
    """打印最终基金名单"""
    print(f"\n{'='*60}")
    print(f"  【{sector_name}】最终名单: {len(df)} 只")
    print(f"{'='*60}")
    for i, (_, row) in enumerate(df.iterrows(), 1):
        print(f"  {i:>2}. {row['基金代码']}  {row['基金简称']}  [{row['基金类型']}]")


def main():
    print("=" * 60)
    print("  Step 1.1: 基金筛选 → 最终名单确认")
    print("=" * 60)

    # 拉取
    df_all = fetch_all_funds()

    # 按赛道筛选
    final_lists = {}
    for sector_name, cfg in SECTORS.items():
        matched = filter_by_sector(df_all, sector_name, cfg)
        # 去 C 类
        matched_a = remove_c_shares(matched)
        print(f"      去 C 类后: {len(matched_a)} 只")

        # 保存（含 A/C 的完整版 + 去 C 版）
        final_lists[sector_name] = {
            "all_codes": sorted(matched["基金代码"].tolist()),       # 含C类
            "a_only_codes": sorted(matched_a["基金代码"].tolist()),  # 仅主份额
            "all_count": len(matched),
            "a_only_count": len(matched_a),
        }

        # 打印
        print_fund_list(sector_name, matched_a)

    # 汇总
    print(f"\n{'='*60}")
    print(f"  汇总")
    print(f"{'='*60}")
    total_all = sum(v["all_count"] for v in final_lists.values())
    total_a = sum(v["a_only_count"] for v in final_lists.values())
    print(f"  芯片半导体: {final_lists['芯片半导体']['a_only_count']} 只（去C）")
    print(f"  通信5G:     {final_lists['通信5G']['a_only_count']} 只（去C）")
    print(f"  合计:       {total_a} 只（去C）/ {total_all} 只（含C）")

    # 保存 JSON
    output = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_funds_after_dedup": total_a,
        "sectors": final_lists,
    }
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\n  名单已保存至: {OUTPUT_PATH}")

    # 人工确认提示
    print(f"\n  {'='*60}")
    print(f"  !! 请审阅以上名单，确认无误后进入 Step 1.2")
    print(f"  {'='*60}")


# ============================================================
# Step 1.2: 基金净值拉取
# ============================================================
CACHE_NAV_DIR = os.path.join(PROJECT_ROOT, "cache", "fund_nav")


def load_fund_list() -> dict:
    """加载基金名单，尊重活跃赛道过滤"""
    from fund_factor.sectors import generate_fund_list
    return generate_fund_list()


def fetch_single_nav(code: str) -> pd.DataFrame:
    try:
        df = ak.fund_open_fund_info_em(symbol=code, indicator="单位净值走势")
        if df is None or len(df) == 0:
            return None
        df["fund_code"] = code
        df.rename(columns={
            "净值日期": "trade_date", "单位净值": "unit_nav", "日增长率": "daily_return_pct"
        }, inplace=True)
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df = df[["fund_code", "trade_date", "unit_nav", "daily_return_pct"]].copy()
        df = df.sort_values("trade_date").reset_index(drop=True)
        return df
    except Exception as e:
        print(f"    !! {code} 拉取失败: {e}")
        return None


def step12_fetch_nav():
    print("=" * 60)
    print("  Step 1.2: 基金净值拉取 + Parquet 缓存")
    print("=" * 60)

    os.makedirs(CACHE_NAV_DIR, exist_ok=True)
    sectors = load_fund_list()
    all_codes = []
    for sname, cfg in sectors.items():
        all_codes.extend(cfg["a_only_codes"])

    # 获取简称映射
    print("\n[1/2] 获取基金简称映射...")
    df_names = ak.fund_name_em()
    name_map = dict(zip(df_names["基金代码"], df_names["基金简称"]))

    total = len(all_codes)
    success = 0
    skip = 0
    fail = 0

    print(f"\n[2/2] 拉取 {total} 只基金净值...")
    for i, code in enumerate(all_codes, 1):
        name = name_map.get(code, code)
        cache_file = os.path.join(CACHE_NAV_DIR, f"{code}.parquet")

        if os.path.exists(cache_file):
            print(f"  [{i:>2}/{total}] {code} {name} -> 缓存已存在，跳过")
            skip += 1
            continue

        print(f"  [{i:>2}/{total}] {code} {name} -> 拉取中...", end=" ", flush=True)
        df = fetch_single_nav(code)
        if df is not None and len(df) > 0:
            df.to_parquet(cache_file, index=False)
            d_min = df["trade_date"].min().strftime("%Y-%m-%d")
            d_max = df["trade_date"].max().strftime("%Y-%m-%d")
            print(f"OK ({len(df)} 条, {d_min} ~ {d_max})")
            success += 1
        else:
            print("FAIL (无数据)")
            fail += 1

        time.sleep(1.5)

    print(f"\n  {'='*60}")
    print(f"  拉取完成: 成功 {success} / 跳过(缓存) {skip} / 失败 {fail}")
    print(f"  缓存目录: {CACHE_NAV_DIR}")
    print(f"  {'='*60}")


# ============================================================
# Step 1.3: 基金持仓 + 行业配置
# ============================================================
CACHE_HOLDING_DIR = os.path.join(PROJECT_ROOT, "cache", "fund_holding")
CACHE_INDUSTRY_DIR = os.path.join(PROJECT_ROOT, "cache", "fund_industry")
YEARS = ["2020", "2021", "2022", "2023", "2024", "2025"]


def fetch_holdings_for_fund(code: str) -> pd.DataFrame:
    """拉取单只基金全部年份持仓，合并返回"""
    all_holdings = []
    for year in YEARS:
        try:
            df = ak.fund_portfolio_hold_em(symbol=code, date=year)
            if df is not None and len(df) > 0:
                df["fund_code"] = code
                df.rename(columns={
                    "序号": "seq", "股票代码": "stock_code", "股票名称": "stock_name",
                    "占净值比例": "weight", "持股数": "shares", "持仓市值": "market_value",
                    "季度": "quarter",
                }, inplace=True)
                all_holdings.append(df)
        except Exception:
            pass  # 该年份无数据（基金尚未成立或未披露）
        time.sleep(0.3)

    if not all_holdings:
        return None
    result = pd.concat(all_holdings, ignore_index=True)
    return result


def fetch_industry_for_fund(code: str) -> pd.DataFrame:
    """拉取单只基金全部年份行业配置，合并返回"""
    all_ind = []
    for year in YEARS:
        try:
            df = ak.fund_portfolio_industry_allocation_em(symbol=code, date=year)
            if df is not None and len(df) > 0:
                df["fund_code"] = code
                df.rename(columns={
                    "序号": "seq", "行业名称": "industry", "占净值比例": "weight",
                    "市值": "market_value", "截止时间": "end_date",
                }, inplace=True)
                all_ind.append(df)
        except Exception:
            pass
        time.sleep(0.3)

    if not all_ind:
        return None
    result = pd.concat(all_ind, ignore_index=True)
    return result


def step13_fetch_holdings():
    print("=" * 60)
    print("  Step 1.3: 基金持仓 + 行业配置 (2020~2025)")
    print("=" * 60)

    os.makedirs(CACHE_HOLDING_DIR, exist_ok=True)
    os.makedirs(CACHE_INDUSTRY_DIR, exist_ok=True)

    sectors = load_fund_list()
    all_codes = []
    for sname, cfg in sectors.items():
        all_codes.extend(cfg["a_only_codes"])

    h_ok, h_skip, h_fail = 0, 0, 0
    i_ok, i_skip, i_fail = 0, 0, 0

    for i, code in enumerate(all_codes, 1):
        print(f"\n  [{i:>2}/{len(all_codes)}] {code}")

        # 持仓
        hf = os.path.join(CACHE_HOLDING_DIR, f"{code}.parquet")
        if os.path.exists(hf):
            print(f"      持仓 -> 缓存已存在，跳过")
            h_skip += 1
        else:
            print(f"      持仓 -> 拉取中...", end=" ", flush=True)
            df_h = fetch_holdings_for_fund(code)
            if df_h is not None and len(df_h) > 0:
                df_h.to_parquet(hf, index=False)
                print(f"OK ({len(df_h)} 条记录)")
                h_ok += 1
            else:
                print("EMPTY (无数据)")
                h_fail += 1

        # 行业配置
        inf = os.path.join(CACHE_INDUSTRY_DIR, f"{code}.parquet")
        if os.path.exists(inf):
            print(f"      行业 -> 缓存已存在，跳过")
            i_skip += 1
        else:
            print(f"      行业 -> 拉取中...", end=" ", flush=True)
            df_i = fetch_industry_for_fund(code)
            if df_i is not None and len(df_i) > 0:
                df_i.to_parquet(inf, index=False)
                print(f"OK ({len(df_i)} 条记录)")
                i_ok += 1
            else:
                print("EMPTY (无数据)")
                i_fail += 1

        time.sleep(0.5)

    print(f"\n  {'='*60}")
    print(f"  持仓: 成功 {h_ok} / 缓存 {h_skip} / 空 {h_fail}")
    print(f"  行业: 成功 {i_ok} / 缓存 {i_skip} / 空 {i_fail}")
    print(f"  {'='*60}")


# ============================================================
# Step 1.4: 基金经理 + 评级 + 公司规模
# ============================================================
CACHE_MANAGER_FILE = os.path.join(PROJECT_ROOT, "cache", "fund_manager.parquet")
CACHE_RATING_FILE = os.path.join(PROJECT_ROOT, "cache", "fund_rating.parquet")
CACHE_COMPANY_FILE = os.path.join(PROJECT_ROOT, "cache", "fund_company.parquet")


def step14_fetch_manager_rating():
    print("=" * 60)
    print("  Step 1.4: 基金经理 + 评级 + 公司规模")
    print("=" * 60)

    sectors = load_fund_list()
    all_codes = []
    for sname, cfg in sectors.items():
        all_codes.extend(cfg["a_only_codes"])
    code_set = set(all_codes)

    # 1. 基金经理
    print("\n[1/3] 基金经理...")
    if os.path.exists(CACHE_MANAGER_FILE):
        print(f"      缓存已存在，跳过")
    else:
        df_mgr = ak.fund_manager_em()
        df_mgr.rename(columns={
            "序号": "seq", "姓名": "name", "所属公司": "company",
            "现任基金代码": "current_fund_code", "现任基金名称": "current_fund_name",
            "累计从业时间": "tenure_days", "现任基金资产总规模": "aum",
            "现任基金最佳回报": "best_return",
        }, inplace=True)
        # 拆分可能包含多个基金代码的字段，展开为多行
        df_mgr["current_fund_code"] = df_mgr["current_fund_code"].astype(str)
        df_expanded = []
        for _, row in df_mgr.iterrows():
            codes = str(row["current_fund_code"]).replace("，", ",").split(",")
            for c in codes:
                c = c.strip()
                if c and c != "nan":
                    new_row = row.to_dict()
                    new_row["current_fund_code"] = c
                    df_expanded.append(new_row)
        df_mgr = pd.DataFrame(df_expanded)
        # 过滤
        df_mgr = df_mgr[df_mgr["current_fund_code"].isin(code_set)].copy()
        df_mgr.to_parquet(CACHE_MANAGER_FILE, index=False)
        print(f"      保存 {len(df_mgr)} 条（已过滤至目标基金）")

    # 2. 评级
    print("\n[2/3] 基金评级...")
    if os.path.exists(CACHE_RATING_FILE):
        print(f"      缓存已存在，跳过")
    else:
        df_rating = ak.fund_rating_all()
        df_rating.rename(columns={
            "代码": "fund_code", "简称": "fund_name", "基金经理": "manager_name",
            "基金公司": "company", "5年评级": "rating_5y",
            "上海证券": "rating_sh", "招商证券": "rating_zs",
            "济安金信": "rating_ja", "晨星": "rating_morningstar",
            "手续费": "fee", "类型": "fund_type",
        }, inplace=True)
        df_rating["fund_code"] = df_rating["fund_code"].astype(str)
        df_rating = df_rating[df_rating["fund_code"].isin(code_set)].copy()
        df_rating.to_parquet(CACHE_RATING_FILE, index=False)
        print(f"      保存 {len(df_rating)} 条（已过滤至目标基金）")

    # 3. 公司规模
    print("\n[3/3] 基金公司规模...")
    if os.path.exists(CACHE_COMPANY_FILE):
        print(f"      缓存已存在，跳过")
    else:
        df_comp = ak.fund_aum_em()
        df_comp.rename(columns={
            "序号": "seq", "基金公司": "company", "成立时间": "establish_date",
            "全部管理规模": "total_aum", "全部基金数": "fund_count",
            "全部经理数": "manager_count", "更新日期": "update_date",
        }, inplace=True)
        df_comp.to_parquet(CACHE_COMPANY_FILE, index=False)
        print(f"      保存 {len(df_comp)} 条（全市场）")

    print(f"\n  {'='*60}")
    print(f"  完成: 经理/评级/公司规模 已缓存")
    print(f"  {'='*60}")
# ============================================================
# Step 1.5: 基准指数 + 无风险利率
# ============================================================
CACHE_BENCHMARK_FILE = os.path.join(PROJECT_ROOT, "cache", "benchmark.parquet")
CACHE_RISKFREE_FILE = os.path.join(PROJECT_ROOT, "cache", "risk_free.parquet")


def step15_fetch_benchmark():
    print("=" * 60)
    print("  Step 1.5: 基准指数(沪深300) + 无风险利率")
    print("=" * 60)

    print("\n[1/2] 沪深300指数...")
    if os.path.exists(CACHE_BENCHMARK_FILE):
        print(f"      缓存已存在，跳过")
    else:
        df_idx = ak.stock_zh_index_daily(symbol="sh000300")
        df_idx.rename(columns={"date": "trade_date"}, inplace=True)
        df_idx["trade_date"] = pd.to_datetime(df_idx["trade_date"])
        df_idx = df_idx[df_idx["trade_date"] >= "2020-01-01"].copy()
        df_idx["index_code"] = "000300.SH"
        df_idx = df_idx[["trade_date", "index_code", "close"]].copy()
        df_idx.to_parquet(CACHE_BENCHMARK_FILE, index=False)
        print(f"      保存 {len(df_idx)} 条 (2020-01-01 ~ {df_idx['trade_date'].max().date()})")

    print("\n[2/2] 无风险利率（10Y国债）...")
    if os.path.exists(CACHE_RISKFREE_FILE):
        print(f"      缓存已存在，跳过")
    else:
        df_rf = ak.bond_zh_us_rate()
        df_rf = df_rf[["日期", "中国国债收益率10年"]].copy()
        df_rf.rename(columns={"日期": "trade_date", "中国国债收益率10年": "rate"}, inplace=True)
        df_rf["trade_date"] = pd.to_datetime(df_rf["trade_date"])
        df_rf = df_rf[df_rf["trade_date"] >= "2020-01-01"].copy()
        df_rf = df_rf.dropna(subset=["rate"]).copy()
        df_rf.to_parquet(CACHE_RISKFREE_FILE, index=False)
        print(f"      保存 {len(df_rf)} 条 (2020-01-01 ~ {df_rf['trade_date'].max().date()})")

    print(f"\n  {'='*60}")
    print(f"  完成: 基准指数 + 无风险利率 已缓存")
    print(f"  {'='*60}")


# ============================================================
# Step 1.6: 重仓股财务数据
# ============================================================
CACHE_STOCK_FIN_DIR = os.path.join(PROJECT_ROOT, "cache", "stock_financial")


def step16_fetch_stock_financials():
    print("=" * 60)
    print("  Step 1.6: 重仓股财务数据 (PE/PB/ROE)")
    print("=" * 60)

    os.makedirs(CACHE_STOCK_FIN_DIR, exist_ok=True)

    holding_dir = CACHE_HOLDING_DIR
    all_stocks = set()
    stock_freq = {}
    if os.path.exists(holding_dir):
        for f in os.listdir(holding_dir):
            df = pd.read_parquet(os.path.join(holding_dir, f))
            if "stock_code" in df.columns:
                codes = df["stock_code"].dropna().unique().tolist()
                all_stocks.update(codes)
                for c in codes:
                    stock_freq[c] = stock_freq.get(c, 0) + 1

    print(f"\n  全部重仓股: {len(all_stocks)} 只")
    top_stocks = sorted([c for c, f in stock_freq.items() if f >= 2], key=lambda x: -stock_freq[x])
    top_stocks = top_stocks[:200]
    print(f"  拉取范围: 高频股(>=2只基金)前200只 = {len(top_stocks)} 只")

    ok, skip, fail = 0, 0, 0
    for i, code in enumerate(top_stocks, 1):
        cache_file = os.path.join(CACHE_STOCK_FIN_DIR, f"{code}.parquet")
        if os.path.exists(cache_file):
            skip += 1
            continue

        try:
            df = ak.stock_financial_abstract(symbol=code)
            if df is not None and len(df) > 0:
                df_t = df.set_index("指标").T
                df_t.columns = [str(c).strip() for c in df_t.columns]
                # 去重列名
                df_t = df_t.loc[:, ~df_t.columns.duplicated()]
                cols_needed = [c for c in df_t.columns if any(
                    k in c for k in ["净资产收益率", "ROE", "ROA", "毛利率", "净利率",
                                     "资产负债率", "营业收入增长率", "净利润增长率",
                                     "基本每股收益", "每股净资产"]
                )]
                if cols_needed:
                    df_out = df_t[cols_needed].copy()
                    df_out = df_out.astype(str)  # 避免混合类型导致Parquet写入失败
                    df_out.index.name = "report_date"
                    df_out = df_out.reset_index()
                    df_out["stock_code"] = code
                    df_out.to_parquet(cache_file, index=False)
                    ok += 1
                else:
                    fail += 1
            else:
                fail += 1
        except Exception as e:
            if fail < 3:
                print(f"\n    DEBUG {code}: {e}")
            fail += 1

        if i % 20 == 0:
            print(f"  [{i:>3}/{len(top_stocks)}] 进度: OK={ok} SKIP={skip} FAIL={fail}")
        time.sleep(0.3)

    print(f"\n  {'='*60}")
    print(f"  重仓股财务: OK={ok} SKIP={skip} FAIL={fail}")
    print(f"  缓存目录: {CACHE_STOCK_FIN_DIR}")
    print(f"  {'='*60}")


# ============================================================
# 入口
# ============================================================
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        if sys.argv[1] == "1.1":
            main()
        elif sys.argv[1] == "1.2":
            step12_fetch_nav()
        elif sys.argv[1] == "1.3":
            step13_fetch_holdings()
        elif sys.argv[1] == "1.4":
            step14_fetch_manager_rating()
        elif sys.argv[1] == "1.5":
            step15_fetch_benchmark()
        elif sys.argv[1] == "1.6":
            step16_fetch_stock_financials()
    else:
        print("用法: python step1_fetch.py <step>")
        print("  step: 1.1 | 1.2 | 1.3 | 1.4 | 1.5 | 1.6")
