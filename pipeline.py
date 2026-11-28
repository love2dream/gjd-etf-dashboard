# -*- coding: utf-8 -*-
"""
共享数据管线：抓数 -> 清洗 -> 资金流 -> 默认口径信号 -> 看板信号矩阵。

run.py（出图）与 backtest.py（回测）都从这里取数，避免两套逻辑漂移。
"""

from __future__ import annotations

import pandas as pd

import config as C
import data_loader as dl
import signals as sg


def load_all(refresh: bool = False, quiet: bool = False) -> dict:
    indices = {}
    for code, name in C.INDEX_CODES.items():
        indices[code] = dl.fetch_index(refresh=refresh, code=code)
        if not quiet:
            print(f"[数据] {name} {indices[code].index.min():%Y-%m-%d} ~ "
                  f"{indices[code].index.max():%Y-%m-%d}，共 {len(indices[code])} 个交易日")

    days = indices[C.INDEX_CODE].index

    sse = dl.fetch_shares_sse(days, refresh=refresh)
    szse = dl.fetch_shares_szse(days, refresh=refresh)
    shares_long = (
        pd.concat([sse, szse], ignore_index=True)
        if len(sse) or len(szse)
        else pd.DataFrame(columns=["date", "code", "shares"])
    )

    nav_long = dl.fetch_nav(days, refresh=refresh)
    have_nav = set() if nav_long.empty else set(nav_long["code"].unique())
    need_close = [c for c in C.ETF_POOL if c not in have_nav]
    close_long = (
        dl.fetch_close_fallback(need_close, days, refresh=refresh)
        if need_close
        else pd.DataFrame(columns=["date", "code", "close"])
    )

    shares, nav = sg.build_panels(indices[C.INDEX_CODE], shares_long, nav_long, close_long)
    flow = sg.compute_flow(shares, nav)

    base_df = sg.build_indicator(indices[C.INDEX_CODE], flow, shares, nav)
    payload = sg.build_variants(indices, flow, shares, nav)

    return {
        "indices": indices,
        "shares": shares,
        "nav": nav,
        "flow": flow,
        "base_df": base_df,
        "payload": payload,
        "coverage": shares_long,
    }
