# -*- coding: utf-8 -*-
"""动态全量因子 HTML 报告生成器 — 自动适配任意赛道组合"""
import pandas as pd, numpy as np, os
from datetime import datetime

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(PROJ, "output")

# ── 加载/重建 factor_full_table ──
ft_path = os.path.join(OUT, "factor_full_table.parquet")
if os.path.exists(ft_path):
    df_ft = pd.read_parquet(ft_path)
else:
    fm_raw = pd.read_parquet(os.path.join(OUT, "factor_matrix.parquet"))
    pv = fm_raw.pivot_table(index="fund_code", columns="factor_name", values="factor_value_num", aggfunc="first")
    cv = pv.notna().sum(); nn = len(pv)
    rows = [{"因子": f, "覆盖率": f"{int(cv.get(f,0))}/{nn}"} for f in sorted(pv.columns)]
    icp = os.path.join(OUT, "ic_full.parquet")
    if os.path.exists(icp):
        ict = pd.read_parquet(icp)
        for _, sr in ict.iterrows():
            for i, r in enumerate(rows):
                if r["因子"] == sr["因子"]:
                    sn = sr["赛道"]
                    rows[i][f"{sn}IC"] = f"{sr['IC均值']:+.4f}"
                    rows[i][f"{sn}IR"] = f"{sr['IC_IR']:+.3f}"
                    rows[i][f"{sn}月胜率"] = f"{int(sr['月胜率']*100)}%"
    df_ft = pd.DataFrame(rows)
    df_ft.to_parquet(ft_path, index=False)

fm = pd.read_parquet(os.path.join(OUT, "factor_matrix.parquet"))
pivot = fm.pivot_table(index="fund_code", columns="factor_name", values="factor_value_num", aggfunc="first")

# 动态赛道
SECTORS = sorted(fm["sector"].dropna().unique())
SECTOR_N = {s: int(fm[fm["sector"]==s]["fund_code"].nunique()) for s in SECTORS}
N_FUNDS = len(pivot)
N_FACTORS = len(pivot.columns)

# 报告文件名含赛道
tag = "_".join(SECTORS) if len(SECTORS) <= 3 else f"{len(SECTORS)}sectors"
report_name = f"factor_report_{tag}.html"

ic_df = pd.DataFrame()
if os.path.exists(os.path.join(OUT, "ic_full.parquet")):
    ic_df = pd.read_parquet(os.path.join(OUT, "ic_full.parquet"))

# ── 元数据 ──
META = {}
for line in [
    "近1M收益|T1|收益|最近1个月净值变化率|(净值-21日前)/21日前净值",
    "近3M收益|T1|收益|最近3个月净值变化率|(净值-63日前)/63日前净值",
    "近6M收益|T1|收益|最近6个月净值变化率|(净值-126日前)/126日前净值",
    "年化收益_1Y|T1|收益|近1年年化收益率|(1+252日累计)^(1/1)-1",
    "年化收益_3Y|T1|收益|近3年年化收益率|(1+756日累计)^(1/3)-1",
    "年化收益_5Y|T1|收益|近5年年化收益率|(1+1260日累计)^(1/5)-1",
    "累计收益_1Y|T1|收益|近1年累计收益率|(末-初)/初",
    "累计收益_3Y|T1|收益|近3年累计收益率|(末-初)/初",
    "累计收益_5Y|T1|收益|近5年累计收益率|(末-初)/初",
    "YTD收益|T1|收益|年初至今累计收益率|(当前/年初)-1",
    "2020以来累计收益|T1|收益|自2020-01-02起累计收益|2020前成立可算",
    "2020以来年化收益|T1|收益|自2020-01-02起年化收益|年化(以上)",
    "日均收益率|T1|收益|日收益率算术均值|mean(日收益)",
    "年化波动率|T1|风险|日收益标准差年化|std*√252",
    "下行波动率|T1|风险|负收益标准差年化|std(日收益<0)*√252",
    "最大回撤|T1|风险|历史最大净值跌幅|max(1-净值/前高)",
    "最大回撤起始日|T1|风险|最大回撤峰值日期|字符串",
    "最大回撤恢复天数|T1|风险|回撤低点→前高天数|首次净值>=峰值的间隔",
    "VaR_95|T1|风险|95%VaR历史模拟法|日收益5%分位",
    "VaR_99|T1|风险|99%VaR|日收益1%分位",
    "CVaR_95|T1|风险|95%CVaR尾部均值|<=VaR_95的均值",
    "最大单日涨幅|T1|风险|最大单日正收益|max(日收益)",
    "最大单日跌幅|T1|风险|最大单日负收益|min(日收益)",
    "正收益天数占比|T1|稳定性|日收益>0天数占比|>0天数/总天数",
    "月胜率|T1|稳定性|月复合收益>0占比|(1+r)连乘-1",
    "季胜率|T1|稳定性|季收益>0占比|按季聚合",
    "滚动1年胜率|T1|稳定性|滚动252日累计>0占比|rolling.sum>0占比",
    "连续上涨最大天数|T1|稳定性|持续>0最长天数|groupby连胜.max",
    "连续下跌最大天数|T1|稳定性|持续<0最长天数|groupby连跌.max",
    "前十大重仓集中度|T2|持仓|前十大占净值比例和|weight求和/100",
    "第一大重仓占比|T2|持仓|第一重仓占净值比例|max(weight)/100",
    "平均持仓市值_万元|T2|持仓|前十大平均市值|mean(持仓市值)",
    "重仓股稳定性|T2|持仓|相邻两季重叠率|交集/最新季数",
    "持仓行业HHI|T2|持仓|行业赫芬达尔指数|sum(w^2)",
    "核心行业占比|T2|持仓|最大行业占净值比|max(w)",
    "行业偏离度|T2|持仓|与均匀分布偏差|sum((w-1/n)^2)",
    "重仓股PE中位数|T2|持仓|前十大PE中位数|收盘价/最新EPS",
    "重仓股PB中位数|T2|持仓|前十大PB中位数|收盘价/最新BVPS",
    "重仓股ROE中位数|T2|持仓|前十大ROE中位数|财务缓存ROE",
    "重仓股营收增速中位数|T2|持仓|前十大营收增速中位数|财务缓存营收增长率",
    "相对沪深300超额_1Y|T3|基准|基金1Y收益-基准1Y|累计差",
    "相对沪深300超额_3Y|T3|基准|基金3Y收益-基准3Y|累计差",
    "Sharpe比率|T3|基准|单位总风险超额回报|(年化-Rf)/波动率",
    "Sortino比率|T3|基准|单位下行风险超额回报|(年化-Rf)/下行波",
    "Calmar比率|T3|基准|单位回撤年化收益|年化/|回撤|",
    "CAPM_Beta|T3|基准|系统风险暴露|Cov/var",
    "CAPM_Alpha_年化|T3|基准|剔除市场后年化超额|[mean(Rf-Rf)-β*...]*252",
    "跟踪误差|T3|基准|超额收益波动率|std(diff)*√252",
    "信息比率|T3|基准|单位跟踪误差超额|mean(diff)*252/te",
    "Treynor比率|T3|基准|单位系统风险超额|(年化-Rf)/β",
    "上涨捕获率|T3|基准|涨市跟涨|涨日基金/市场",
    "下跌捕获率|T3|基准|跌市抗跌|跌日基金/市场",
    "牛市收益|T3|周期|牛市区间基金收益|峰谷识别>=20%",
    "熊市收益|T3|周期|熊市区间基金收益|峰谷识别<=-20%",
    "震荡市收益|T3|周期|非牛非熊区间收益|拼接",
    "牛市区间数|T3|周期|牛市段数|辅助信息",
    "熊市区间数|T3|周期|熊市段数|辅助信息",
    "基金经理从业年限|T4|经理|累计从业年数|tenure_days/365",
    "基金经理在管规模_亿|T4|经理|在管总规模(亿)|aum",
    "基金经理最佳回报|T4|经理|历史最佳回报%|best_return",
    "基金公司管理规模_亿|T4|公司|所属公司规模(亿)|前缀匹配",
    "基金公司经理数|T4|公司|公司经理总数|前缀匹配",
    "基金公司产品数|T4|公司|公司产品总数|前缀匹配",
    "晨星评级|T4|评级|晨星评级1~5星|rating_all晨星列",
    "上海证券评级|T4|评级|上海证券评级1~5|rating_sh",
    "招商证券评级|T4|评级|招商证券评级1~5|rating_zs",
    "济安金信评级|T4|评级|济安金信评级1~5|rating_ja",
]:
    p=line.split("|"); META[p[0]]=(p[1],p[2],p[3],p[4])

def get(fn): return META.get(fn,("-","-","-","-"))
def ic_note(fn):
    m=get(fn)
    if not m: return ""
    t=m[0]
    if t=="T2": return "季频"
    if t=="T4": return "时点"
    if "起始日" in fn or "恢复天数" in fn: return "日期"
    if "区间数" in fn: return "辅助"
    if fn in ("牛市收益","熊市收益","震荡市收益"): return "周期"
    return ""

def tf(x):
    try: return abs(float(x))
    except: return 0
def icc(v):
    try:
        v=float(v)
        return "ic-s" if abs(v)>=0.05 else ("ic-m" if abs(v)>=0.02 else "")
    except: return ""

# ── 动态IC Top ──
ic_top = []
if len(ic_df)>0:
    ic_df["_abs"]=ic_df["IC均值"].apply(tf)
    for _,r in ic_df.nlargest(10,"_abs").iterrows():
        ic_top.append((r["因子"],r["赛道"],r["IC均值"],r["IC_IR"],r["月胜率"],"+" if r["IC均值"]>0 else "-"))

# ═══════ HTML ═══════
H=[]
H.append("""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="UTF-8"><title>因子分析报告</title>
<style>
@page{size:A3 landscape;margin:8mm}body{font-family:"Microsoft YaHei","SimHei",sans-serif;font-size:9.5px;color:#222;line-height:1.65;max-width:1400px;margin:auto;padding:20px}
h1{font-size:20px;border-bottom:3px solid #1a5276;padding-bottom:8px;color:#1a5276}
h2{font-size:15px;background:#eaf2f8;padding:7px 12px;margin:28px 0 10px;color:#2c3e50;border-left:4px solid #2980b9}
h3{font-size:12px;color:#2c3e50;margin:16px 0 6px}
p,li{font-size:9.5px;margin:4px 0}
table{border-collapse:collapse;width:100%;margin:8px 0;font-size:8.5px}
th{background:#2c3e50;color:#fff;padding:4px 5px;text-align:center;font-weight:normal;white-space:nowrap}
td{padding:3px 5px;border:1px solid #ddd;text-align:center}
tr:nth-child(even){background:#f9f9f9}
.box{background:#f0f7fb;border:1px solid #bdd7ee;padding:10px 14px;margin:8px 0;border-radius:4px}
.tier-badge{display:inline-block;padding:1px 5px;border-radius:3px;font-size:8px;color:#fff}
.T1{background:#27ae60}.T2{background:#2980b9}.T3{background:#8e44ad}.T4{background:#e67e22}
.ic-s{color:#c0392b;font-weight:bold}.ic-m{color:#e67e22}.na{color:#999;font-style:italic;font-size:8.5px}
.stat-grid{display:flex;gap:10px;flex-wrap:wrap;margin:8px 0}
.stat-item{flex:1;min-width:100px;background:#fff;border:1px solid #e0e0e0;border-radius:4px;padding:10px;text-align:center}
.stat-item .val{font-size:22px;font-weight:bold;color:#1a5276}.stat-item .lbl{font-size:9px;color:#888;margin-top:3px}
@media print{body{font-size:7.5px}table{font-size:7px}}
</style></head><body>
""")

# ── 标题 ──
ss = ", ".join(f"{s}({SECTOR_N.get(s,0)}只)" for s in SECTORS)
H.append(f"<h1>公募基金因子分析报告</h1>")
H.append(f"<div class='box'><b>赛道</b>: {ss} = {N_FUNDS}只 | "
         f"<b>因子</b>: {N_FACTORS}个 | <b>时间</b>: 2020-01~2026-06 | "
         f"<b>IC</b>: 65期(2021-01~2026-05) | {datetime.now().strftime('%Y-%m-%d %H:%M')}</div>")

# ═══ 一 ═══
H.append("<h2>一、项目概述</h2>")
H.append("<p>从116个公募基金评价因子出发,经需求拆解和AKShare能力评估后,设计赛道化试点方案。"
         "AI逐Step生成9个Python文件(~1500行),经人工审阅和第一轮代码审计修复,"
         "完成数据获取→因子计算→IC评价→报告输出全链路闭环。</p>")

# ═══ 二 ═══
H.append("<h2>二、因子开发与评估总结</h2>")
cov_pct=(pivot.notna().sum()/N_FUNDS*100).astype(int)
A=(cov_pct>=80).sum();B=((cov_pct>=50)&(cov_pct<80)).sum()
H.append(f"<div class='stat-grid'>"
         f"<div class='stat-item'><div class='val'>116</div><div class='lbl'>原始因子</div></div>"
         f"<div class='stat-item'><div class='val'>{N_FACTORS}</div><div class='lbl'>已开发</div></div>"
         f"<div class='stat-item'><div class='val'>{A+B}</div><div class='lbl'>高覆盖(>=50%)</div></div>"
         f"<div class='stat-item'><div class='val'>{N_FUNDS}</div><div class='lbl'>基金数</div></div>"
         f"</div>")

H.append("<h3>IC 分析</h3>")
if ic_top:
    H.append("<p><b>|IC| Top 10</b>:</p><table><tr><th>因子</th><th>赛道</th><th>IC</th><th>IR</th><th>胜率</th><th>方向</th></tr>")
    for fn,sn,icv,ir,wr,d in ic_top[:10]:
        H.append(f"<tr><td style='text-align:left'>{fn}</td><td>{sn}</td>"
                 f"<td class='ic-s'>{icv:+.4f}</td><td>{ir:+.3f}</td><td>{wr:.1%}</td><td>{d}</td></tr>")
    H.append("</table>")
elif len(SECTORS)==1:
    H.append(f"<p>IC分析需至少2个赛道做对比,当前仅有{SECTORS[0]}。扩展赛道后自动生成。</p>")

# ═══ 三 ═══
H.append("<h2>三、全量因子汇总</h2>")
H.append("<p>着色: <span class='ic-s'>|IC|>=0.05</span> <span class='ic-m'>|IC|>=0.02</span></p>")

# 动态IC列
ic_cols=[]
for s in SECTORS:
    for x in ["IC","IR","月胜率"]:
        c=f"{s}{x}"
        if c in df_ft.columns: ic_cols.append(c)

H.append("<table><thead><tr><th>#</th><th>因子</th><th>层</th><th>类</th><th>定义</th><th>计算</th><th>覆盖</th>")
for c in ic_cols: H.append(f"<th>{c}</th>")
H.append("<th>备注</th></tr></thead><tbody>")

order={"T1-收益":0,"T1-风险":1,"T1-稳定性":2,"T2-持仓":3,"T3-基准":4,"T3-周期":5,"T4-经理":6,"T4-公司":7,"T4-评级":8}
df_ft["_sort"]=df_ft.apply(lambda r:order.get(f"{get(r['因子'])[0]}-{get(r['因子'])[1]}",99),axis=1)
dfs=df_ft.sort_values("_sort")

for i,(_,row) in enumerate(dfs.iterrows(),1):
    fn=row["因子"]; tier,cat,defn,logic=get(fn)
    hi=any(tf(row.get(c,"-"))>0 for c in ic_cols)
    note="" if hi else ic_note(fn)
    H.append(f"<tr><td>{i}</td><td style='text-align:left;white-space:nowrap'>{fn}</td>"
             f"<td><span class='tier-badge {tier}'>{tier}</span></td><td>{cat}</td>"
             f"<td style='text-align:left;max-width:150px' title='{defn}'>{defn[:38]}</td>"
             f"<td style='text-align:left;max-width:170px;font-size:8px' title='{logic}'>{logic[:42]}</td>"
             f"<td>{row['覆盖率']}</td>")
    for c in ic_cols:
        v=row.get(c,"-"); H.append(f"<td class='{icc(v)}'>{v}</td>")
    H.append(f"<td class='na' style='max-width:100px'>{note}</td></tr>")
H.append("</tbody></table>")

# ═══ 四 ═══
H.append("<h2>四、项目评估</h2>")
H.append("<h3>优势</h3><ol>"
         "<li>AI驱动高效开发:9文件~1500行全部AI生成</li>"
         "<li>零成本数据:AKShare开源免费,覆盖核心数据</li>"
         "<li>分层架构:T1~T4按数据依赖分层,易扩展</li>"
         "<li>赛道可配置:编辑sectors_config.json即可增删赛道</li>"
         "<li>IC验证:月度Spearman秩相关,赛道内评估预测力</li></ol>")
H.append("<h3>不足</h3><ol>"
         "<li>样本偏小,扩展赛道后IC更可靠</li>"
         "<li>仅前十大重仓,Brinson精度受限</li>"
         "<li>PE/PB用单季EPS而非TTM</li>"
         "<li>缺因子分组回测</li></ol>")

H.append(f"<p style='color:#999;text-align:center;margin:30px 0'>"
         f"{datetime.now().strftime('%Y-%m-%d %H:%M')} | "
         f"IC:月频Spearman,赛道内 | "
         f"<span class='ic-s'>|IC|>=0.05</span> <span class='ic-m'>|IC|>=0.02</span></p>")
H.append("</body></html>")

out=os.path.join(OUT, report_name)
with open(out,"w",encoding="utf-8") as f: f.write("\n".join(H))
print(f"Done: {out} ({len(H)} lines)")
