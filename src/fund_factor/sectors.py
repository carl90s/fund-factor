# -*- coding: utf-8 -*-
"""
赛道管理器
==========
从 sectors_config.json 加载赛道配置，支持基金筛选、名单生成、名称冲突检测。
"""
import json
import os
from difflib import SequenceMatcher
import pandas as pd
import akshare as ak

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG_PATH = os.path.join(PROJ, "sectors_config.json")
FUND_LIST_PATH = os.path.join(PROJ, "sector_funds.json")

# 模块级活跃赛道过滤 (由 run_pipeline.py --sectors 设置)
_active_sector_filter = None


def set_active_sectors(names: list = None):
    """设置活跃赛道。None=全部, [\"白酒\"]=仅白酒, [\"白酒\",\"芯片\"]=多个"""
    global _active_sector_filter
    _active_sector_filter = names


def get_active_sectors() -> list:
    return _active_sector_filter


def _apply_filter(sectors_dict: dict) -> dict:
    """如果设置了活跃赛道，过滤 sectors_dict"""
    if _active_sector_filter is None:
        return sectors_dict
    return {k: v for k, v in sectors_dict.items() if k in _active_sector_filter}


def _similarity(a: str, b: str) -> float:
    """两个字符串的相似度 (0~1)"""
    return SequenceMatcher(None, a, b).ratio()


def load_config() -> dict:
    """加载赛道配置"""
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def get_sector_names() -> list:
    return [s["name"] for s in load_config()["sectors"]]


def get_filter_config() -> dict:
    return load_config()["fund_filter"]


def check_name_conflict(new_name: str, threshold: float = 0.6) -> list:
    """检查新赛道名是否与已有赛道相似，返回冲突列表"""
    existing = get_sector_names()
    conflicts = []
    for name in existing:
        sim = _similarity(new_name, name)
        if sim >= threshold:
            conflicts.append((name, sim))
    return conflicts


def generate_fund_list(force: bool = False) -> dict:
    """
    根据配置生成或加载基金名单。
    如果 sector_funds.json 不存在或 force=True，则实时拉取。
    返回: {sector_name: {"a_only_codes": [...], "all_codes": [...]}}
    """
    if not force and os.path.exists(FUND_LIST_PATH):
        with open(FUND_LIST_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        # 检查配置中的赛道是否都已包含
        cfg_names = set(get_sector_names())
        cached_names = set(data.get("sectors", {}).keys())
        if cfg_names == cached_names:
            return _apply_filter(data["sectors"])

    # 需要重新生成
    cfg = load_config()
    fcfg = cfg["fund_filter"]
    equity_types = fcfg["types"]
    exclude_kw = fcfg["exclude_keywords"]
    exclude_c = fcfg.get("exclude_c_share", True)

    print(f"  正在从AKShare拉取全市场基金列表...")
    df_all = ak.fund_name_em()
    df_equity = df_all[df_all["基金类型"].isin(equity_types)].copy()
    print(f"  主动权益基金池: {len(df_equity)} 只")

    sectors_result = {}
    for sec in cfg["sectors"]:
        name = sec["name"]
        keywords = sec["keywords"]
        mask = pd.Series(False, index=df_equity.index)
        for kw in keywords:
            mask = mask | df_equity["基金简称"].str.contains(kw, na=False)
        matched = df_equity[mask].copy()

        for ex in exclude_kw:
            matched = matched[~matched["基金简称"].str.contains(ex, na=False)]

        all_codes = sorted(matched["基金代码"].tolist())

        if exclude_c:
            is_c = matched["基金简称"].str.contains(r"C$|C类$", na=False, regex=True)
            a_only = sorted(matched[~is_c]["基金代码"].tolist())
        else:
            a_only = all_codes

        sectors_result[name] = {
            "all_codes": all_codes,
            "a_only_codes": a_only,
            "all_count": len(all_codes),
            "a_only_count": len(a_only),
        }
        print(f"  {name}: {len(a_only)} 只 (去C) / {len(all_codes)} 只 (含C)")

    # 保存
    output = {"created_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
              "sectors": sectors_result}
    with open(FUND_LIST_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"  名单已保存: {FUND_LIST_PATH}")

    return _apply_filter(sectors_result)


def get_fund_codes() -> tuple:
    """返回 (all_a_only_codes, code_to_sector_map)"""
    sectors = generate_fund_list()
    codes = []
    code_to_sector = {}
    for sname, cfg in sectors.items():
        for c in cfg["a_only_codes"]:
            codes.append(c)
            code_to_sector[c] = sname
    return codes, code_to_sector


def print_summary():
    sectors = generate_fund_list()
    total = 0
    for name, cfg in sectors.items():
        print(f"  {name}: {cfg['a_only_count']} 只 (去C)")
        total += cfg["a_only_count"]
    print(f"  合计: {total} 只")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        cmd = sys.argv[1]
        if cmd == "list":
            print_summary()
        elif cmd == "check":
            new_name = sys.argv[2] if len(sys.argv) > 2 else ""
            conflicts = check_name_conflict(new_name)
            if conflicts:
                print(f"!! \"{new_name}\" 与以下赛道名相似:")
                for name, sim in conflicts:
                    print(f"   {name} (相似度 {sim:.0%})")
            else:
                print(f"OK: \"{new_name}\" 与现有赛道无冲突")
        elif cmd == "refresh":
            generate_fund_list(force=True)
    else:
        print_summary()
