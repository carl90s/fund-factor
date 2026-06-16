# -*- coding: utf-8 -*-
"""季度因子分析报告 — 自适应单/多赛道"""
import pandas as pd, numpy as np, os
from datetime import datetime

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(PROJ, "output")

def _load(n):
    p = os.path.join(OUT, n)
    return pd.read_parquet(p) if os.path.exists(p) else None

def _td(v, cls="", style=""):
    return f'<td class="{cls}" style="{style}">{v}</td>' if cls or style else f"<td>{v}</td>"

def _td_ic(v):
    try:
        v=float(v); c="ic-pos" if v>0 else "ic-neg"
        return f'<td><span class="{c}">{v:+.4f}</span></td>'
    except: return "<td>-</td>"

def _td_pct(v):
    try: return f"<td>{float(v):.1%}</td>"
    except: return "<td>-</td>"

def run():
    qic = _load("qic_full.parquet")
    strat = _load("stratification.parquet")
    po = _load("pool_optimization.parquet")
    qfv = _load("qfactors.parquet")
    if qic is None: return print("qic_full.parquet missing")

    sectors = sorted(qic["赛道"].dropna().unique())
    multi = len(sectors) > 1
    nf = qic["因子"].nunique()
    nq = int(qic["截面数"].max())
    n_funds = qfv["fund_code"].nunique() if qfv is not None else "?"

    qic["|IC|"] = qic["IC均值"].abs()
    qic["|IR|"] = qic["IC_IR"].abs()
    merged = qic.loc[qic.groupby("因子")["|IC|"].idxmax()].sort_values("|IC|", ascending=False)
    passed = merged[(merged["|IC|"]>=0.03)&(merged["|IR|"]>=0.3)]
    failed = merged[~merged["因子"].isin(passed["因子"])]

    strat_s = None
    if strat is not None:
        strat_s = strat.groupby("factor_name").agg(
            ls_mean=("ls_ret","mean"), ls_win=("ls_ret",lambda x:(x>0).mean()),
            n=("quarter","nunique")).sort_values("ls_mean",ascending=False)

    opt = {}
    if po is not None:
        for m,lb in {"simple_avg":"简单平均","icir_weighted":"ICIR加权","lgbm":"LightGBM"}.items():
            s=po[po["method"]==m]
            if s.empty: continue
            b=s.loc[s["mean"].idxmax()]
            opt[m]={"label":lb,"n":int(b["n"]),"hit":float(b["mean"]),"std":float(b["std"])}

    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    tag = "_".join(sectors) if len(sectors)<=3 else f"{len(sectors)}sectors"

    # 导出 Excel 详细数据
    xlsx_path = os.path.join(OUT, f"quarterly_factors_{tag}.xlsx")
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as w:
        # Sheet1: 因子清单 (IC + 分层整合)
        merged.to_excel(w, sheet_name="IC数据", index=False)
        # Sheet2: 分层效果
        if strat_s is not None:
            strat_s.to_excel(w, sheet_name="分层效果")
        # Sheet3: 入池优化
        if opt:
            opt_df = pd.DataFrame([{"方法": o["label"], "最优N": o["n"], "命中率": o["hit"], "±std": o["std"]} for o in opt.values()])
            opt_df.to_excel(w, sheet_name="入池优化", index=False)
        # Sheet4: 因子清单 (层级/类别/定义/算法)


    print(f"Excel: {xlsx_path}")

    # 生成 HTML 报告（精简版）
    out = os.path.join(OUT, f"quarterly_report_{tag}.html")
    html = _render(sectors, multi, nf, nq, n_funds, merged, passed, failed, strat_s, opt, now, tag)
    with open(out,"w",encoding="utf-8") as f: f.write(html)
    print(f"Done: {out}")

def _render(secs, multi, nf, nq, funds, merged, passed, failed, strat, opt, now, tag):
    H=[]
    H.append("""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="UTF-8"><title>季度因子报告</title>
<style>
@page{size:A3 landscape;margin:8mm}body{font-family:"Microsoft YaHei",sans-serif;font-size:9.5px;color:#222;line-height:1.7;max-width:1400px;margin:auto;padding:18px}
h1{font-size:20px;border-bottom:3px solid #1a5276;padding-bottom:6px;color:#1a5276;margin-bottom:12px}
h2{font-size:14px;background:#eaf2f8;padding:6px 11px;margin:24px 0 8px;color:#2c3e50;border-left:4px solid #2980b9}
h3{font-size:11px;color:#2c3e50;margin:14px 0 4px}
.box{background:#f0f7fb;border:1px solid #bdd7ee;padding:9px 13px;margin:8px 0;border-radius:4px;font-size:9.5px}
.cards{display:flex;gap:10px;flex-wrap:wrap;margin:8px 0}
.card{flex:1;min-width:100px;background:#fff;border:1px solid #e0e0e0;border-radius:4px;padding:10px;text-align:center}
.card .val{font-size:22px;font-weight:bold;color:#1a5276}.card .lbl{font-size:8.5px;color:#888;margin-top:3px}
table{border-collapse:collapse;width:100%;margin:6px 0;font-size:8.2px}
th{background:#2c3e50;color:#fff;padding:4px 5px;text-align:center;font-weight:normal;white-space:nowrap}
td{padding:3px 4px;border:1px solid #ddd;text-align:center}
tr:nth-child(even){background:#f9f9f9}
.ic-pos{color:#27ae60;font-weight:bold}.ic-neg{color:#c0392b;font-weight:bold}
.pass{background:#eafaf1}.fail{color:#999}
.note{color:#7f8c8d;font-size:8.5px;margin:4px 0}
.summary{background:#fef9e7;border-left:3px solid #f39c12;padding:10px 14px;margin:10px 0;font-size:9.5px}
@media print{body{font-size:7.5px}table{font-size:7px}}
</style></head><body>
""")
    sec_label = "、".join(secs) if len(secs)<=3 else f"{len(secs)}个赛道"

    # ═══ 概览 ═══
    H.append("<h1>公募基金季度因子分析报告</h1>")

    # 背景摘要
    H.append('<div class="summary" style="background:#f8fafe;border-left-color:#2980b9;margin-bottom:14px">'
             '<b>报告摘要</b><br>')
    H.append(f'本报告对{sec_label}主题基金进行量化因子评估。从T1~T4共{nf}个候选因子出发，'
             f'覆盖{funds}只主动权益基金、{nq}个季度截面（2018Q1~2026Q2）。')
    H.append('每个季度末回溯历史数据计算各因子值，以 Spearman 秩相关（IC）衡量因子与下季度收益的预测关系；'
             '通过5等分分层检验因子区分度；以入选因子合成综合评分，优化最优先基数量。')
    H.append('IC 绝对值越大表示预测力越强，符号为正表示因子值越高下季度收益越高，负则为反转效应。'
             'IC_IR 是 IC 均值除以其标准差，反映预测稳定性，绝对值大于 0.3 为可接受水平。</div>')

    H.append(f'<div class="box"><b>赛道</b>: {sec_label} | <b>因子</b>: {nf}个 | '
             f'<b>基金</b>: {funds}只 | <b>季度截面</b>: {nq}期 | <b>时间</b>: 2018Q1~2026Q2 | {now}</div>')
    H.append(f'<div class="cards">'
             f'<div class="card"><div class="val">{nf}</div><div class="lbl">因子总数</div></div>'
             f'<div class="card"><div class="val">{len(passed)}</div><div class="lbl">入选(|IC|&ge;0.03,|IR|&ge;0.3)</div></div>'
             f'<div class="card"><div class="val">{nq}</div><div class="lbl">季度截面</div></div>'
             f'<div class="card"><div class="val">{len(secs)}</div><div class="lbl">赛道</div></div></div>')

    # ═══ 一、IC ═══
    H.append("<h2>一、因子 IC 分析</h2>")
    desc = f"各因子取|IC|最大的赛道，共{nf}个因子参与计算"
    if multi:
        desc += "。同一因子在不同赛道中IC符号常相反，正是分赛道评估的意义所在"
    H.append(f'<p class="note">{desc}。</p>')

    cols = ["因子"] + (["赛道"] if multi else []) + ["IC", "IR", "|IC|", "|IR|", "季胜率", "截面数"]
    H.append("<table><tr><th>#</th>" + "".join(f"<th>{c}</th>" for c in cols) + "<th>入选</th></tr>")
    for i,(_,r) in enumerate(merged.head(10).iterrows(),1):
        sel = "Y" if r["因子"] in passed["因子"].values else ""
        cls = "pass" if sel else ""
        row = f'<tr class="{cls}"><td>{i}</td>'
        row += _td(r["因子"], style="text-align:left;white-space:nowrap")
        if multi: row += _td(r["赛道"])
        row += _td_ic(r["IC均值"]) + _td(f"{r['IC_IR']:+.3f}")
        row += _td(f"{r['|IC|']:.4f}") + _td(f"{r['|IR|']:.3f}")
        row += _td_pct(r["季胜率"]) + _td(int(r["截面数"]))
        row += _td(sel) + "</tr>"
        H.append(row)
    H.append("</table>")
    H.append(f'<p class="note">完整数据见 <b>quarterly_factors_{tag}.xlsx</b></p>')

    # ═══ 二、筛选 ═══
    H.append("<h2>二、因子筛选</h2>")
    H.append(f'<p class="note">条件: |IC| &ge; 0.03 且 |IC_IR| &ge; 0.3。</p>')
    passed_names = "、".join(passed["因子"].tolist()) if len(passed)>0 else "无"
    H.append(f'<p><b>入选 {len(passed)} 个</b>: {passed_names}</p>')
    if len(failed)>0:
        top_fail = "、".join(failed.head(5)["因子"].tolist())
        H.append(f'<p class="note">未通过 {len(failed)} 个，如 {top_fail} 等，详见上表。</p>')

    # ═══ 三、分层 ═══
    if strat is not None and len(strat)>0:
        H.append("<h2>三、分层效果验证</h2>")
        H.append('<p class="note">每季度按因子值5等分，做多顶层组、做空底层组，多空收益 = 顶层均值 &minus; 底层均值（季度平均）。绿色行为入选因子，在样本外仍有一定区分力。</p>')
        H.append("<table><tr><th>#</th><th>因子</th><th>平均多空收益</th><th>多空胜率</th><th>有效期数</th></tr>")
        for i,(fn,r) in enumerate(strat.head(15).iterrows(),1):
            in_pool = fn in passed["因子"].values
            cls = "pass" if in_pool else ""
            H.append(f'<tr class="{cls}"><td>{i}</td>{_td(fn,style="text-align:left")}'
                     f'{_td(f"{r["ls_mean"]:+.4f}")}{_td_pct(r["ls_win"])}{_td(int(r["n"]))}</tr>')
        H.append("</table>")

    # ═══ 四、整合 ═══
    if opt:
        H.append("<h2>四、因子整合与入池优化</h2>")
        H.append('<p class="note">入选因子经z-score标准化后，分别用简单平均、ICIR加权、LightGBM三种方式合成综合分。按分排序选Top N，统计下季度排名前1/3命中率（随机基线33.3%）。</p>')
        H.append("<table><tr><th>方法</th><th>最优N</th><th>命中率</th><th>&plusmn;std</th></tr>")
        for o in opt.values():
            H.append(f'<tr><td>{o["label"]}</td><td>{o["n"]}</td><td>{o["hit"]:.1%}</td><td>&plusmn;{o["std"]:.2f}</td></tr>')
        H.append("</table>")
        best = max(opt.values(), key=lambda x:x["hit"])
        delta = best["hit"] - 1/3
        H.append(f'<div class="summary"><b>最优方案</b>: {best["label"]}，选Top {best["n"]}只，命中率 {best["hit"]:.1%}'
                 f'（较随机基线33.3%提升 {delta:+.1%}）</div>')

    # ═══ 五、总结 ═══
    H.append("<h2>五、总结</h2>")
    lines = [f"覆盖{len(secs)}个赛道、{nf}个因子、{nq}个季度截面"]
    if len(passed)>0:
        lines.append(f"{len(passed)}个因子通过筛选（入选率 {len(passed)/max(nf,1):.0%}）")
        if opt:
            lines.append(f"入选因子合成后，{best['label']}命中率 {best['hit']:.1%}")
    else:
        lines.append("无因子满足筛选条件，当前赛道因子预测力不足")
    if multi and len(passed)>0:
        dist = passed["赛道"].value_counts()
        lines.append("入选因子赛道分布: " + "、".join(f"{k}{v}个" for k,v in dist.items()))

    H.append("<ul>" + "".join(f"<li>{l}</li>" for l in lines) + "</ul>")
    H.append(f'<p style="color:#999;text-align:center;margin:24px 0 0;font-size:7px">{now}</p>')
    H.append("</body></html>")
    return "\n".join(H)

if __name__ == "__main__":
    run()
