"""Streamlit panel: move the budget, see the decision move.

The panel is the bridge between the statistics and a business decision. It answers one
question interactively -- "given this budget and cost structure, who do we contact and
what do we expect to get?" -- and always shows the lower bound next to the point
estimate, because a budget request is argued with the lower bound.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src import ingest
from src.analysis import build_targeting, run
from src.power import Economics

DATA = Path("data/raw/hillstrom.csv")

st.set_page_config(page_title="营销增量决策面板", layout="wide")


@st.cache_data(show_spinner="载入数据并计算效应…")
def load(path: str) -> tuple[pd.DataFrame, list[dict], pd.DataFrame, float]:
    """Return the frame, the targeting curve, the segment table and the real uplift.

    The uplift is computed from the data rather than hardcoded, so the panel stays
    truthful if the data or the arm choice ever changes.
    """
    df = ingest.load(path)
    curve, table = build_targeting(df)

    mens = df[df["segment"] == "Mens E-Mail"]["converted"].mean()
    control = df[df["segment"] == "No E-Mail"]["converted"].mean()
    uplift_pp = 100 * (mens - control)

    return df, curve, table, uplift_pp


def _interval(row: pd.Series) -> str:
    return f"[{row['lo']:+.3f}, {row['hi']:+.3f}]"


def main() -> None:
    st.title("营销增量决策面板")
    st.caption("Hillstrom 邮件实验 · 64,000 客户 · 三臂随机对照")

    if not DATA.exists():
        st.error("缺少数据文件。请先运行 `make data`。")
        return

    df, curve, table, uplift_pp = load(str(DATA))

    with st.sidebar:
        st.header("成本结构")
        coupon = st.number_input("单次触达成本（元）", 0.0, 500.0, 20.0, 1.0)
        margin = st.number_input("每次转化的毛利（元）", 1.0, 5000.0, 60.0, 5.0)
        budget = st.number_input("总预算（元）", 0.0, 100_000_000.0, 2_000_000.0, 100_000.0)
        st.divider()
        st.header("假设")
        use_lower_bound = st.checkbox(
            "用 95% 下界做决策（保守）", value=True,
            help="批准预算时看下界：如果连下界都划算，这个决定才站得住。",
        )

    econ = Economics(margin_per_conversion=margin, contact_cost=coupon)
    breakeven = econ.breakeven_uplift_pct

    st.subheader("一、这份成本结构本身成不成立")
    positive = breakeven > uplift_pp
    c1, c2, c3 = st.columns(3)
    c1.metric("回本所需增量转化", f"{breakeven:.1f}pp")
    c2.metric(
        "实测增量（男装邮件 vs 对照）",
        f"{uplift_pp:.2f}pp",
        f"{uplift_pp - breakeven:+.1f}pp vs 门槛",
    )
    c3.metric("结论", "不成立" if positive else "成立")

    if positive:
        st.warning(
            f"回本需要 {breakeven:.1f}pp 的增量转化，而数据里最强的效应只有约 {uplift_pp:.2f}pp。"
            "在这个成本结构下，无论发给谁都不赚钱——问题不在人群选择，而在单位成本。"
            "把单次触达成本降到 "
            f"{margin * uplift_pp / 100:.2f} 元以下，决策才会改变。"
        )
    else:
        st.success("门槛低于实测增量，人群选择开始有意义。")

    st.subheader("二、按历史消费段排序的增量")
    display = table.copy()
    display["人均增量（元）"] = display["uplift"].map(lambda v: f"{v:+.3f}")
    display["95% 区间"] = display.apply(_interval, axis=1)
    display["人群占比"] = display["share"].map(lambda v: f"{100 * v:.1f}%")
    st.dataframe(
        display[["segment", "n_treated", "n_control", "人均增量（元）", "95% 区间", "人群占比"]],
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("三、给定预算，投给哪些段、期望拿到什么")
    per_customer_cost = coupon
    if per_customer_cost > 0:
        max_contacts = int(budget // per_customer_cost)
    else:
        max_contacts = 64_000

    rows = []
    remaining = min(max_contacts, 64_000)
    for c in curve:
        n = int(round(c["share_pct"] / 100 * 64_000))
        take = min(n, remaining)
        if take <= 0:
            break
        key = "lo" if use_lower_bound else "uplift"
        rows.append(
            {
                "历史消费段": c["segment"],
                "触达人数": take,
                "人均增量": c[key],
                "增量收入": take * c[key],
                "成本": take * per_customer_cost,
            }
        )
        remaining -= take

    plan = pd.DataFrame(rows)
    if plan.empty:
        st.info("预算不足以触达任何人。")
        return

    plan["净收益"] = plan["增量收入"] - plan["成本"]
    total_contacts = int(plan["触达人数"].sum())
    total_inc = plan["增量收入"].sum()
    total_cost = plan["成本"].sum()
    total_net = plan["净收益"].sum()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("触达人数", f"{total_contacts:,}")
    m2.metric("增量收入（总）", f"{total_inc:,.0f}")
    m3.metric("总成本", f"{total_cost:,.0f}")
    m4.metric("净收益", f"{total_net:,.0f}", delta="亏损" if total_net < 0 else "盈利")

    st.dataframe(
        plan.assign(
            人均增量=plan["人均增量"].map(lambda v: f"{v:+.3f}"),
            增量收入=plan["增量收入"].map(lambda v: f"{v:,.0f}"),
            成本=plan["成本"].map(lambda v: f"{v:,.0f}"),
            净收益=plan["净收益"].map(lambda v: f"{v:,.0f}"),
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "说明：这里的分段增量来自单一观测维度（历史消费段），不是 uplift 模型，"
        "因此它同时给出区间。模型版本要证明自己能超过这条基线。"
    )


main()