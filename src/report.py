"""Render the one-page HTML report.

Design constraint: the report must be readable in five minutes and still hold every
number a technical interviewer would ask for in an appendix. The top of the page
answers "what should we do"; the bottom proves it.

Style rule for this module: every value is computed into a local name *before* it is
interpolated. The template string is triple-quoted, so putting a quoted dict key inside
one of its replacement fields is a SyntaxError before Python 3.12. Binding locals first
keeps the template free of quoting hazards and makes the numbers easy to check.
"""

from __future__ import annotations

import html
from datetime import date
from pathlib import Path

from .analysis import Analysis


def _money(x: float) -> str:
    return f"${x:,.0f}"


def _money2(x: float) -> str:
    return f"${x:,.2f}"


def _pct(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}%"


def _sig(flag: bool) -> str:
    return "yes" if flag else "no"


def render(a: Analysis, out_path: str | Path = "reports/report.html") -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    h = a.headline
    econ = a.economics
    srm = a.srm

    # ---- everything the template needs, resolved to plain locals -----------------
    srm_ok = srm["p_value"] > 0.001
    srm_obs = [f"{v:,}" for v in srm["observed"]]
    srm_exp = f"{srm['expected'][0]:,.0f}"
    srm_chi2 = f"{srm['chi2']:.3f}"
    srm_dof = srm["dof"]
    srm_p = f"{srm['p_value']:.3f}"
    srm_verdict = (
        "<strong>分流正常。</strong>"
        if srm_ok
        else "<strong>分流异常，后续结论不可信。</strong>"
    )

    conv_up = _pct(h["conv_uplift_pp"], 2)
    conv_lo = _pct(h["conv_lo_pp"], 2)
    conv_hi = _pct(h["conv_hi_pp"], 2)
    breakeven = _pct(h["breakeven_pp"], 1)
    gap_factor = f"{h['breakeven_pp'] / h['conv_uplift_pp']:.0f}"
    net_per_customer = _money(h["net_per_customer_if_coupon"])
    cost = _money(econ.contact_cost)
    margin = _money(econ.margin_per_conversion)
    break_even_cost = _money(econ.margin_per_conversion * h["conv_uplift_pp"] / 100)

    rev_up = _money(h["revenue_uplift"])
    rev_lo = _money(h["revenue_lo"])
    rev_hi = _money(h["revenue_hi"])
    rev_all = _money(h["revenue_all_customers"])
    rev_all_lo = _money(h["revenue_all_lo"])

    n_cells = len(a.worst_cells)
    neg_wald = sum(1 for w in a.worst_cells if w["wald"][0] < 0)
    zero_width = a.zero_width_cells
    first_worse = a.worst_cells[0] if a.worst_cells else None
    if first_worse:
        wilson_example = (
            f"{first_worse['wilson'][0]:.2f}% – {first_worse['wilson'][1]:.2f}%"
        )
    else:
        wilson_example = "（本数据未出现）"

    mde_first = f"{a.mde[0]['mde_conversion_pp']:.3f}"
    n_tests = len(a.multiplicity)
    expected_false = f"{0.05 * n_tests:.2f}"

    top3_pct = f"{a.targeting[2]['cum_pct']:.0f}"
    top3_rev = _money(a.targeting[2]["cum_rev"])
    total_rev = _money(a.targeting[-1]["cum_rev"])
    top3_share = f"{100 * a.targeting[2]['cum_rev'] / a.targeting[-1]['cum_rev']:.0f}"
    rest_pct = f"{100 - a.targeting[2]['cum_pct']:.0f}"
    loss_share = f"{100 - 100 * a.targeting[2]['cum_rev'] / a.targeting[-1]['cum_rev']:.0f}"

    today = date.today().isoformat()

    # ---- table bodies -----------------------------------------------------------
    arms_rows = "".join(
        f"<tr><td>{html.escape(r['arm'])}</td><td class='num'>{r['n']:,}</td>"
        f"<td class='num'>{r['visit_rate_pct']:.2f}%</td>"
        f"<td class='num'>{r['conversion_rate_pct']:.2f}%</td>"
        f"<td class='num'>{_money2(r['revenue_per_customer'])}</td>"
        f"<td class='num'>{_money2(r['revenue_sd'])}</td></tr>"
        for _, r in a.arms.iterrows()
    )

    multi_rows = "".join(
        f"<tr><td>{html.escape(m['contrast'])}</td><td>{m['metric']}</td>"
        f"<td class='num'>{m['p_value']:.3g}</td>"
        f"<td class='num'>{m['threshold']:.4f}</td>"
        f"<td class='c'>{_sig(m['significant_raw'])}</td>"
        f"<td class='c'>{_sig(m['significant_holm'])}</td></tr>"
        for m in a.multiplicity
    )

    mde_rows = "".join(
        f"<tr><td>{html.escape(m['contrast'])}</td>"
        f"<td class='num'>{m['mde_visit_pp']:.3f}pp</td>"
        f"<td class='num'>{m['mde_conversion_pp']:.4f}pp</td>"
        f"<td class='num'>{_money2(m['mde_revenue'])}</td></tr>"
        for m in a.mde
    )

    target_rows = "".join(
        f"<tr><td>{html.escape(c['segment'])}</td>"
        f"<td class='num'>{c['share_pct']:.1f}%</td>"
        f"<td class='num'>{_money2(c['uplift'])}</td>"
        f"<td class='num'>{c['cum_n']:,}</td>"
        f"<td class='num'>{_money(c['cum_rev'])}</td>"
        f"<td class='num'>{_money(c['cum_lo'])}</td></tr>"
        for c in a.targeting
    )

    worst_rows = "".join(
        f"<tr><td>{html.escape(w['arm'])}</td><td>{html.escape(w['segment'])}</td>"
        f"<td>{html.escape(w['zone'])}</td><td class='num'>{w['n']}</td>"
        f"<td class='num'>{w['events']}</td>"
        f"<td class='num'>{w['wald'][0]:.2f}% – {w['wald'][1]:.2f}%</td>"
        f"<td class='num'>{w['wilson'][0]:.2f}% – {w['wilson'][1]:.2f}%</td>"
        f"<td>{html.escape(w['note'])}</td></tr>"
        for w in a.worst_cells[:8]
    )

    chart_visit = a.charts.get("arm_visit", "")
    chart_conv = a.charts.get("arm_conversion", "")
    chart_i_conv = a.charts.get("intervals_conversion", "")
    chart_i_visit = a.charts.get("intervals_visit", "")
    chart_i_spend = a.charts.get("intervals_spend", "")
    chart_mde = a.charts.get("mde", "")
    chart_seg = a.charts.get("segment_uplift", "")
    chart_target = a.charts.get("targeting", "")

    doc = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>营销增量决策引擎 · 实验分析报告</title>
<style>
  :root {
    --ink:#111827; --muted:#6b7280; --line:#e5e7eb; --bg:#ffffff;
    --blue:#2563eb; --green:#059669; --bad:#b91c1c; --warn:#b45309; --wash:#f9fafb;
  }
  * { box-sizing:border-box; }
  body {
    margin:0 auto; padding:28px 20px 64px; background:var(--bg); color:var(--ink);
    font-family:-apple-system,BlinkMacSystemFont,"Helvetica Neue",Helvetica,
      "PingFang SC","Hiragino Sans GB","Microsoft YaHei",Arial,sans-serif;
    font-size:15px; line-height:1.65; max-width:920px;
  }
  h1 { font-size:25px; line-height:1.3; margin:0 0 6px; letter-spacing:-.01em; }
  h2 { font-size:18px; margin:44px 0 12px; padding-top:18px; border-top:1px solid var(--line); }
  h3 { font-size:15px; margin:24px 0 8px; }
  .sub { color:var(--muted); font-size:13px; margin:0 0 26px; }
  .verdict { border-left:4px solid var(--bad); background:var(--wash);
             padding:14px 18px; margin:20px 0; border-radius:0 6px 6px 0; }
  .verdict.warn { border-left-color:var(--warn); }
  .verdict.ok { border-left-color:var(--green); }
  .kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
          gap:12px; margin:22px 0; }
  .kpi { border:1px solid var(--line); border-radius:8px; padding:12px 14px; }
  .kpi .label { font-size:11px; text-transform:uppercase; letter-spacing:.06em; color:var(--muted); }
  .kpi .value { font-size:22px; font-weight:600; margin-top:3px; font-variant-numeric:tabular-nums; }
  .kpi .note { font-size:11px; color:var(--muted); margin-top:2px; }
  table { border-collapse:collapse; width:100%; margin:14px 0; font-size:13px; }
  th, td { padding:7px 9px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }
  th { font-size:11px; text-transform:uppercase; letter-spacing:.05em; color:var(--muted); font-weight:600; }
  td.num, th.num { text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }
  td.c, th.c { text-align:center; }
  figure { margin:24px 0; }
  figcaption { font-size:12px; color:var(--muted); margin-top:8px; }
  code { background:var(--wash); padding:1px 5px; border-radius:3px; font-size:13px; }
  pre { background:var(--wash); padding:14px; border-radius:8px; overflow-x:auto; }
  .callout { background:var(--wash); border-radius:8px; padding:14px 18px; margin:18px 0; font-size:14px; }
  .small { font-size:13px; color:var(--muted); }
  ul { padding-left:20px; }
  li { margin:6px 0; }
</style>
</head>
<body>

<p class="sub">营销增量决策引擎 · Hillstrom MineThatData 邮件实验 · 生成于 __TODAY__</p>
<h1>发一份优惠券，到底该发给谁</h1>
<p class="sub">64,000 名客户 · 三臂随机对照 · 结果窗口两周 · 指标口径与全部代码见仓库</p>

<h2>结论先行</h2>
<div class="verdict warn">
  <p style="margin:0 0 10px"><strong>在这份数据上，"发优惠券"这种成本结构的活动不成立。</strong></p>
  <p style="margin:0 0 10px">
    把优惠券发给全量客户，人均期望净收益约
    <strong>__NET_PER_CUSTOMER__</strong>（毛利口径，非现金流）。
    要让一张 __COST__ 的券回本，需要它带来 <strong>__BREAKEVEN__</strong> 的增量转化率；
    而这份实验里最强的男装邮件，实测增量只有 <strong>__CONV_UP__</strong>
    （95% CI __CONV_LO__ – __CONV_HI__），差了约 <strong>__GAP__ 倍</strong>。
  </p>
  <p style="margin:0">
    所以正确的决策不是"发给谁"，而是<strong>换一种成本结构</strong>：
    免费邮件（触达成本≈0）在这份数据上确实是能赚钱的；
    或者把单次触达成本压到 __BREAK_EVEN_COST__ 以下，使其刚好被实测增量覆盖。
  </p>
</div>

<div class="kpis">
  <div class="kpi">
    <div class="label">男装邮件增量转化</div>
    <div class="value">+__CONV_UP__</div>
    <div class="note">95% CI __CONV_LO__ – __CONV_HI__</div>
  </div>
  <div class="kpi">
    <div class="label">人均增量收入</div>
    <div class="value">+__REV_UP__</div>
    <div class="note">95% CI __REV_LO__ – __REV_HI__</div>
  </div>
  <div class="kpi">
    <div class="label">全量触达增量收入</div>
    <div class="value">__REV_ALL__</div>
    <div class="note">95% 下界 __REV_ALL_LO__</div>
  </div>
  <div class="kpi">
    <div class="label">回本所需增量</div>
    <div class="value">__BREAKEVEN__</div>
    <div class="note">券 __COST__ ÷ 毛利 __MARGIN__</div>
  </div>
</div>

<h2>一 · 实验能不能用</h2>
<p>
  先做样本比例偏差检查（SRM），再相信任何数字。三臂实际人数
  __SRM_OBS0__ / __SRM_OBS1__ / __SRM_OBS2__，期望各 __SRM_EXP__，
  卡方 = __SRM_CHI2__，自由度 __SRM_DOF__，p = __SRM_P__。__SRM_VERDICT__
</p>

<table>
  <thead><tr>
    <th>臂</th><th class="num">N</th><th class="num">访问率</th>
    <th class="num">转化率</th><th class="num">人均收入</th><th class="num">收入 SD</th>
  </tr></thead>
  <tbody>__ARMS_ROWS__</tbody>
</table>
<p class="small">
  三个指标的量级差异必须先说清：访问率约 10–18%，转化率 0.6–1.3%，人均收入约 $1。
  把它们画在同一张图上会互相淹没，所以下面分图呈现。
  收入的 SD 约为人均值的 10 倍以上，这是零膨胀长尾分布的典型结果——
  方差几乎全部来自极少数下单的人，这也是为什么均值差必须用区间来表达。
</p>

<figure>__CHART_VISIT__<figcaption>图 1a · 访问率（ITT：分母是分配人数，不是送达人数）</figcaption></figure>
<figure>__CHART_CONV__<figcaption>图 1b · 转化率（同上）</figcaption></figure>

<h2>二 · 效应有多大：三种区间放在一起</h2>
<p>
  同一个效应，三种算 95% 区间的方法给出不同答案。这不是学术洁癖：
  在稀有事件和细分格子里，Wald 会给出<b>负的下界</b>甚至<b>零宽度</b>的区间，
  而这两种都是不可能成立的结论。
</p>

<figure>__CHART_I_CONV__
<figcaption>图 2a · 转化率差，三种方法。黑点为点估计。</figcaption></figure>
<figure>__CHART_I_VISIT__
<figcaption>图 2b · 访问率差</figcaption></figure>
<figure>__CHART_I_SPEND__
<figcaption>图 2c · 人均收入差（比例的 Wilson 区间不适用于均值差，故只有两法）</figcaption></figure>

<h3>Wald 在哪里坏掉</h3>
<p>
  在 __N_CELLS__ 个（臂 × 历史消费段 × 城乡）的细格子里，
  有 <strong>__NEG_WALD__</strong> 个格子的 Wald 下界为负，
  另有 <strong>__ZERO_WIDTH__</strong> 个格子因为零事件而收缩成宽度为 0 的区间。
  后者更危险：它宣称"精确等于 0"，而 Wilson 在同样数据下给出
  __WILSON_EXAMPLE__ 这样诚实的范围。
</p>
<table>
  <thead><tr>
    <th>臂</th><th>历史消费</th><th>地区</th><th class="num">n</th>
    <th class="num">事件</th><th class="num">Wald 区间</th>
    <th class="num">Wilson 区间</th><th>问题</th>
  </tr></thead>
  <tbody>__WORST_ROWS__</tbody>
</table>
<p class="small">
  结论：总体层面三种方法几乎一致（样本够大），差异只在细分层面暴露。
  所以本项目的规则是——<b>任何细分结论都必须标注用了哪种区间</b>，
  否则无法判断它是不是 Wald 的幻觉。
</p>

<h2>三 · 多重比较：校正之后还剩什么</h2>
<p>
  3 个臂两两对比 × 3 个指标 = __N_TESTS__ 次检验。
  α = 0.05 下单看 p 值，期望假阳性约 __EXPECTED_FALSE__ 个。
  用 Holm 逐步下降法控制族错误率（比 Bonferroni 更强且无需独立性假设）：
</p>
<table>
  <thead><tr>
    <th>对比</th><th>指标</th><th class="num">p</th>
    <th class="num">Holm 阈值</th><th class="c">原始显著</th><th class="c">校正后显著</th>
  </tr></thead>
  <tbody>__MULTI_ROWS__</tbody>
</table>
<p class="small">
  校正后结论在这一组数据上没有翻转，因为最强的几个 p 值极小。
  但真正重要的是<b>最弱的那一条</b>：男装 vs 女装的收入差（p ≈ 0.03）是唯一贴着 α 的检验，
  它在家错误率控制下依然通过，却不应被当成"两个邮件就是不一样"的强证据。
</p>

<h2>四 · 这个实验本来能测出多大的效应</h2>
<p>
  MDE（最小可检测效应，80% 功效、α = 0.05 双侧）告诉你实验的分辨率。
  把它和业务想检测的效应放在一起，才知道实验设计成不成立。
</p>
<figure>__CHART_MDE__
<figcaption>图 3 · 每个对比的 MDE、实测效应规模，以及回本门槛（虚线）</figcaption></figure>
<table>
  <thead><tr><th>对比</th><th class="num">MDE 访问率</th>
  <th class="num">MDE 转化率</th><th class="num">MDE 人均收入</th></tr></thead>
  <tbody>__MDE_ROWS__</tbody>
</table>
<div class="callout">
  <b>关键判断：</b>实验中可检测的最小转化率效应约 __MDE_FIRST__pp，
  而回本需要 __BREAKEVEN__。两者相差一个数量级——
  <b>这个实验完全有能力检测回本所需的效应，它只是没测到。</b>
  这是"没效应"而不是"实验太小测不出"，两者的决策含义完全不同。
</div>

<h2>五 · 如果一定要做，钱该花在哪</h2>
<p>
  下面这个排序只用了一个观测维度（历史消费段），不给任何模型，
  作为后续 uplift 模型必须超越的基线。每一段的增量用区间表示，不用点估计决策。
</p>
<figure>__CHART_SEG__
<figcaption>图 4 · 各历史消费段的男装邮件人均收入增量（95% CI）</figcaption></figure>

<figure>__CHART_TARGET__
<figcaption>图 5 · 按增量排序触达的累计增量收入，含 95% 下界（虚线）</figcaption></figure>
<table>
  <thead><tr>
    <th>历史消费段（按增量降序）</th><th class="num">人群占比</th>
    <th class="num">人均增量</th><th class="num">累计触达</th>
    <th class="num">累计增量</th><th class="num">累计下界</th>
  </tr></thead>
  <tbody>__TARGET_ROWS__</tbody>
</table>
<p>
  注意这张表的形状：<b>它几乎是线性的，没有陡峭的前段。</b>
  这是本次分析最重要的负面发现之一——在这份数据里，
  "精准投放"能带来的杠杆非常有限，因为增量在各人群间差异不大，
  排序带来的收益远低于常见的案例宣传。
</p>
<div class="callout">
  如果按段位优先触达，触达前 __TOP3_PCT__% 的人拿到 __TOP3_REV__，
  占全部增量（__TOTAL_REV__）的 __TOP3_SHARE__%。
  也就是说，<b>放弃剩余 __REST_PCT__% 的人群会损失 __LOSS_SHARE__% 的增量</b>。
  在触达成本高于增量的前提下，这不改变结论：无论怎么发都亏。
</div>

<h2>六 · 这份报告没说的事</h2>
<ul>
  <li><b>只测了两周。</b>邮件可能只是把购买提前，而非创造购买。数据无法区分这两种情况。</li>
  <li><b>收入均值被少数大额订单主导。</b>收入差的区间较宽，任何按收入做的期望值决策都该看下界。</li>
  <li><b>没有 <code>exposure</code> 字段，所以只能做 ITT。</b>分配不等于真的送达/打开，
      依从者效应（LATE）在这个数据集上不可识别。这是 Criteo 扩展示例要处理的问题。</li>
  <li><b>历史消费段不是随机划分的</b>，但它是实验前的协变量，
      因此可以作为分层与降方差的合法输入（见 CUPED 里程碑）。</li>
  <li><b>触达成本被假设为常数。</b>真实场景下券面额与兑换率相关，
      需要多档位优化而不是本例的单一成本。</li>
</ul>

<h2>七 · 复现</h2>
<pre><code>make data     # 下载原始数据（多镜像回退 + 64,000 行校验）
make test     # 跑单元测试
make report   # 生成本文件
make app      # 打开预算决策面板</code></pre>
<p class="small">
  统计口径定义在 <code>sql/</code>（可脱离 Python 审阅），推断逻辑在
  <code>src/inference.py</code>，效应与 MDE 在 <code>src/power.py</code>，
  图表在 <code>src/charts.py</code>（纯 SVG，无绘图库依赖）。
  所有 bootstrap 使用固定种子 20260922，结果可逐位复现。
</p>

</body>
</html>"""

    replacements = {
        "__TODAY__": today,
        "__ARMS_ROWS__": arms_rows,
        "__MULTI_ROWS__": multi_rows,
        "__MDE_ROWS__": mde_rows,
        "__TARGET_ROWS__": target_rows,
        "__WORST_ROWS__": worst_rows,
        "__NET_PER_CUSTOMER__": net_per_customer,
        "__COST__": cost,
        "__MARGIN__": margin,
        "__BREAKEVEN__": breakeven,
        "__BREAK_EVEN_COST__": break_even_cost,
        "__CONV_UP__": conv_up,
        "__CONV_LO__": conv_lo,
        "__CONV_HI__": conv_hi,
        "__GAP__": gap_factor,
        "__REV_UP__": rev_up,
        "__REV_LO__": rev_lo,
        "__REV_HI__": rev_hi,
        "__REV_ALL__": rev_all,
        "__REV_ALL_LO__": rev_all_lo,
        "__SRM_OBS0__": srm_obs[0],
        "__SRM_OBS1__": srm_obs[1],
        "__SRM_OBS2__": srm_obs[2],
        "__SRM_EXP__": srm_exp,
        "__SRM_CHI2__": srm_chi2,
        "__SRM_DOF__": str(srm_dof),
        "__SRM_P__": srm_p,
        "__SRM_VERDICT__": srm_verdict,
        "__N_CELLS__": str(n_cells),
        "__NEG_WALD__": str(neg_wald),
        "__ZERO_WIDTH__": str(zero_width),
        "__WILSON_EXAMPLE__": wilson_example,
        "__N_TESTS__": str(n_tests),
        "__EXPECTED_FALSE__": expected_false,
        "__MDE_FIRST__": mde_first,
        "__TOP3_PCT__": top3_pct,
        "__TOP3_REV__": top3_rev,
        "__TOTAL_REV__": total_rev,
        "__TOP3_SHARE__": top3_share,
        "__REST_PCT__": rest_pct,
        "__LOSS_SHARE__": loss_share,
        "__CHART_VISIT__": chart_visit,
        "__CHART_CONV__": chart_conv,
        "__CHART_I_CONV__": chart_i_conv,
        "__CHART_I_VISIT__": chart_i_visit,
        "__CHART_I_SPEND__": chart_i_spend,
        "__CHART_MDE__": chart_mde,
        "__CHART_SEG__": chart_seg,
        "__CHART_TARGET__": chart_target,
    }

    for key, value in replacements.items():
        doc = doc.replace(key, value)

    out_path.write_text(doc, encoding="utf-8")
    return out_path