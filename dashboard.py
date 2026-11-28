# -*- coding: utf-8 -*-
"""
看板渲染层：把预计算好的信号矩阵注入 HTML 模板，生成可离线打开的交互页面。

前端只负责：密度分级 -> 簇内去重 -> 年份/区间筛选 -> 重绘，
所有指标判定都在 Python 侧完成（见 signals.build_variants），保证与后端口径一致。

页面定位：**纯指标看板**——行情 K 线 + 技术指标 + 买卖信号。
不注入回测统计，也不显示任何持仓 / 成本 / 浮动盈亏（那是回测报告与微信推送的职责）。
"""

from __future__ import annotations

import json
import os

import plotly.offline as po

import config as C

TEMPLATE = "template.html"


# --------------------------------------------------------------------------- #
# 渲染
# --------------------------------------------------------------------------- #
def render(payload: dict, out_path: str | None = None) -> str:
    out_path = out_path or C.OUTPUT_HTML
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, TEMPLATE), encoding="utf-8") as f:
        tpl = f.read()

    html = (
        tpl.replace("__PLOTLY__", po.get_plotlyjs())
        .replace("__PAYLOAD__", json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    )
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(html)
    return out_path
