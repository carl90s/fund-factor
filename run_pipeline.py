#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Fund Factor Engine — 一键运行入口
====================================
用法:
  python run_pipeline.py                          # 全流程(所有赛道)
  python run_pipeline.py --fetch                  # 仅数据获取
  python run_pipeline.py --calc                   # 仅因子计算
  python run_pipeline.py --eval                   # 仅评价+IC+报告
  python run_pipeline.py --sectors 白酒            # 仅跑白酒赛道
  python run_pipeline.py --sectors 白酒,芯片       # 跑白酒+芯片
  python run_pipeline.py sectors                  # 查看赛道配置
  python run_pipeline.py sectors --check <名称>    # 检查名称冲突

赛道配置:
  编辑 sectors_config.json 可自由增删改赛道。每个赛道需指定 name 和 keywords。
  每次运行自动同步配置 → 基金名单（约3-5秒），基金名单缓存于 sector_funds.json。
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))


def main():
    args = sys.argv[1:]

    # 自动同步赛道配置 → 基金名单 (仅配置变更或首次运行时联网)
    from fund_factor.sectors import generate_fund_list, load_config, get_sector_names
    import json, os as _os
    need_refresh = True
    sf_path = _os.path.join(_os.path.dirname(__file__), "sector_funds.json")
    cf_path = _os.path.join(_os.path.dirname(__file__), "sectors_config.json")
    if _os.path.exists(sf_path):
        try:
            with open(sf_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            cfg_names = set(get_sector_names())
            cached_names = set(cached.get("sectors", {}).keys())
            if cfg_names == cached_names:
                # 额外检查 config 文件是否比缓存新
                if _os.path.getmtime(cf_path) <= _os.path.getmtime(sf_path):
                    need_refresh = False
        except: pass
    generate_fund_list(force=need_refresh)

    # 赛道管理命令
    if args and args[0] == "sectors":
        from fund_factor.sectors import print_summary, check_name_conflict
        if len(args) >= 3 and args[1] == "--check":
            conflicts = check_name_conflict(args[2])
            if conflicts:
                print(f"!! \"{args[2]}\" 与以下赛道名相似(阈值0.6):")
                for name, sim in conflicts:
                    print(f"   {name} (相似度 {sim:.0%})")
            else:
                print(f"OK: \"{args[2]}\" 与现有赛道无冲突(阈值0.6)")
        else:
            print_summary()
        return

    # 解析 --sectors 参数
    sector_filter = None
    if "--sectors" in args:
        idx = args.index("--sectors")
        if idx + 1 < len(args):
            sector_filter = [s.strip() for s in args[idx + 1].split(",")]
            # 移除已消费的参数
            args.pop(idx + 1)
            args.pop(idx)

    if sector_filter:
        from fund_factor.sectors import set_active_sectors, get_sector_names
        valid = get_sector_names()
        unknown = [s for s in sector_filter if s not in valid]
        if unknown:
            print(f"!! 未知赛道: {', '.join(unknown)}")
            print(f"   可用赛道: {', '.join(valid)}")
            return
        set_active_sectors(sector_filter)
        print(f"活跃赛道: {', '.join(sector_filter)}")

    run_all = not args
    if run_all or "--fetch" in args:
        print("\n>>> Step 1: 数据获取\n")
        from fund_factor.fetch import step12_fetch_nav, step13_fetch_holdings
        from fund_factor.fetch import step14_fetch_manager_rating, step15_fetch_benchmark, step16_fetch_stock_financials
        step12_fetch_nav()
        step13_fetch_holdings()
        step14_fetch_manager_rating()
        step15_fetch_benchmark()
        step16_fetch_stock_financials()

    if run_all or "--calc" in args:
        print("\n>>> Step 2: 因子计算\n")
        from fund_factor.factors import main as calc_main
        calc_main()

    if run_all or "--eval" in args:
        # --eval 自动先跑 calc, 确保数据一致
        if "--calc" not in args:
            print("\n>>> Step 2: 因子计算 (auto)\n")
            from fund_factor.factors import main as calc_main
            calc_main()

        print("\n>>> Step 3: 因子评价\n")
        from fund_factor.evaluate import main as eval_main
        eval_main()

        print("\n>>> Step 4: IC 分析\n")
        from fund_factor.ic_analysis import run_full_ic
        run_full_ic()

        print("\n>>> Step 5: HTML 报告\n")
        import fund_factor.report

    if run_all or "--quarter" in args:
        print("\n>>> 季度分析: IC + 分层 + 因子整合\n")
        from fund_factor.quarterly_ic import run as qic_run
        qic_run()
        from fund_factor.stratification import run as strat_run
        strat_run()
        from fund_factor.factor_integration import run as integ_run
        integ_run()
        from fund_factor.quarterly_report import run as qreport_run
        qreport_run()

    print("\nDone. 输出目录: output/")


if __name__ == "__main__":
    main()
