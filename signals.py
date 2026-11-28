# -*- coding: utf-8 -*-
"""
指标层：ETF 资金净流向 -> T+1 对齐 -> 滚动分位背离 -> 事件过滤 -> 密度分级 -> 簇内去重。

时间轴约定（关键，防止未来函数）：
    t 日收盘后：份额 t 日数据披露（实际 t+1 盘前）
    -> 份额变化 ΔShares_t 与净值 NAV_t 相乘得到 t 日净流入金额
    -> 资金流与指数涨跌幅**同时** .shift(1)，两者都代表 t 日的事实
    -> 在 t+1 日盘前形成信号，可于 t+1 日开盘执行
    -> 背离度 = 昨日资金净流入率 − 昨日指数涨跌幅
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config as C


# --------------------------------------------------------------------------- #
# 面板构建
# --------------------------------------------------------------------------- #
def _pivot(long_df: pd.DataFrame, value: str, trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    """长表 -> 宽表（index=交易日，columns=ETF 代码），缺失保留 NaN（不 dropna 砍早期年份）。"""
    if long_df is None or long_df.empty:
        return pd.DataFrame(index=trading_days, columns=list(C.ETF_POOL), dtype="float64")
    wide = long_df.pivot_table(index="date", columns="code", values=value, aggfunc="last")
    wide = wide.reindex(trading_days)
    cols = [c for c in C.ETF_POOL if c in wide.columns]
    wide = wide.reindex(columns=list(C.ETF_POOL))
    return wide.astype("float64")


def build_panels(index_df, shares_df, nav_df, close_df):
    days = index_df.index
    shares = _pivot(shares_df, "shares", days)
    nav = _pivot(nav_df, "nav", days)

    # 净值缺失的 ETF 用收盘价兜底（同一标的、同一量纲，折溢价 <1%）
    close = _pivot(close_df, "close", days)
    nav = nav.fillna(close)

    # 停牌/未上市造成的空洞：前向填充（上市前的 NaN 不会被填充）
    shares = shares.ffill()
    nav = nav.ffill()

    return shares, nav


# --------------------------------------------------------------------------- #
# 资金流
# --------------------------------------------------------------------------- #
def compute_flow(shares: pd.DataFrame, nav: pd.DataFrame) -> pd.DataFrame:
    """
    逐 ETF 净流入金额 = 份额变化 × 当日单位净值。

    两类"假资金流"必须剔除：
      1) 上市首日 / 无前值：新发份额不是二级市场扫货；
      2) 份额拆分/合并：份额突变但基金规模连续（如 510310 于 2024-09-20 份额减半、
         净值翻倍），直接相乘会产生数千亿的假流出，把后续 5 日背离度全部带偏。
    """
    delta = shares.diff()
    valid = shares.notna() & shares.shift(1).notna()
    flow = (delta * nav).where(valid, 0.0)

    # ---- 拆分 / 合并识别：份额突变 且 规模连续 ----
    share_move = shares / shares.shift(1) - 1
    aum = shares * nav
    aum_move = aum / aum.shift(1) - 1
    split = (share_move.abs() > C.SPLIT_SHARE_MOVE) & (aum_move.abs() < C.SPLIT_AUM_TOL)
    split = split.fillna(False)
    flow = flow.where(~split, 0.0)

    events = [(c, d) for c in split.columns for d in split.index[split[c]]]
    if events:
        print(f"[清洗] 识别到 {len(events)} 次份额拆分/合并，已按 0 资金流处理：")
        for c, d in events:
            print(f"       {c} {d:%Y-%m-%d}  份额×{1 + share_move.loc[d, c]:.3f}"
                  f"  规模×{1 + aum_move.loc[d, c]:.3f}")
    return flow


def build_indicator(index_df: pd.DataFrame, flow: pd.DataFrame, shares, nav) -> pd.DataFrame:
    df = pd.DataFrame(index=index_df.index)
    df["close"] = index_df["close"]
    df["ret"] = df["close"].pct_change()

    # 池总规模（亿元），用于把资金流标准化
    aum = (shares * nav).sum(axis=1, min_count=1)
    df["aum"] = aum / 1e8

    net_flow = flow.sum(axis=1)
    df["flow_amt"] = net_flow / 1e8                                  # 亿元
    prev_aum = aum.shift(1)
    df["flow_ratio"] = (net_flow / prev_aum.where(prev_aum > 0)).astype("float64")

    # ---- 消除未来函数：T 日份额/T 日行情，都要到 T+1 才"可用" ----
    # 资金流与涨跌幅必须来自同一个交易日，否则会出现
    # "昨日暴跌 + 昨日大买，但今日反弹" 被今日 ret>0 漏判的错位。
    df["flow_ratio_avail"] = df["flow_ratio"].shift(C.SHIFT_DAYS)
    df["prev_return"] = df["ret"].shift(C.SHIFT_DAYS)

    # ---- 背离度：资金净流入率 − 昨日指数涨跌幅 ----
    # 昨日大跌(负) + 昨日大买(正) => 背离度显著放大；昨日大涨(正) + 昨日大卖(负) => 极大负值
    if C.DIVERGENCE_MODE == "spread":
        raw = df["flow_ratio_avail"] - df["prev_return"]
    else:
        raw = df["flow_ratio_avail"]
    df["divergence_raw"] = raw
    df["divergence"] = raw.rolling(C.FLOW_SMOOTH, min_periods=1).mean()

    # ---- 滚动分位数（严禁静态全历史分位）----
    roll = df["divergence"].rolling(C.QUANT_WINDOW, min_periods=C.QUANT_MIN_PERIODS)
    df["q_low"] = roll.quantile(C.TAIL)
    df["q_high"] = roll.quantile(1 - C.TAIL)

    # ---- 原始背离信号（用昨日涨跌判定，与昨日资金流对齐）----
    # 背离度的差值定义会让"指数暴涨"单独把数值压到很低，
    # 因此保留资金方向这一必要条件（对应"资金大幅净流入/净流出"），
    # 否则"大涨 + 小幅净流入"会被误判成国家队减持。
    if C.REQUIRE_FLOW_SIGN:
        inflow = df["flow_ratio_avail"] > 0
        outflow = df["flow_ratio_avail"] < 0
    else:
        inflow = outflow = pd.Series(True, index=df.index)

    # 买入：昨日下跌 + 昨日资金极端净流入（上侧 2.5% 尾部）
    df["buy_raw"] = (
        (df["prev_return"] < 0) & inflow
        & (df["divergence"] >= df["q_high"]) & df["q_high"].notna()
    )
    # 卖出：昨日上涨 + 昨日资金极端净流出（下侧 2.5% 尾部）
    df["sell_raw"] = (
        (df["prev_return"] > 0) & outflow
        & (df["divergence"] <= df["q_low"]) & df["q_low"].notna()
    )

    # ---- 事件过滤：卖出按 150 日收益分色 ----
    df["ret_150d"] = df["close"] / df["close"].shift(C.EVENT_LOOKBACK) - 1
    # 严格还原原图逻辑：触发即卖出，只按中期趋势分"保留/取消"两色
    df["sell_keep"] = df["sell_raw"] & (df["ret_150d"] > 0)
    df["sell_cancel"] = df["sell_raw"] & ~(df["ret_150d"] > 0)

    # ---- 近 5 日密度 ----
    df["buy_cnt"] = df["buy_raw"].rolling(C.DENSITY_WINDOW, min_periods=1).sum().astype(int)
    df["sell_cnt"] = df["sell_raw"].rolling(C.DENSITY_WINDOW, min_periods=1).sum().astype(int)
    df["buy_grade"] = _grade(df["buy_cnt"], df["buy_raw"])
    df["sell_grade"] = _grade(df["sell_cnt"], df["sell_raw"])

    # ---- 簇内去重：每个等级在波段内只标注首次 ----
    df["buy_mark"] = _dedupe(df["buy_raw"], df["buy_grade"])
    # 卖出按"保留/取消"两类分别去重，避免灰叉吃掉绿标
    df["sell_mark"] = _dedupe(df["sell_raw"], df["sell_grade"], df["sell_keep"].astype(int))

    return df


def _grade(cnt: pd.Series, flag: pd.Series) -> pd.Series:
    """1 次=弱(1)，2 次=强(2)，>=3 次=超强(3)；非信号日为 0。"""
    g = pd.Series(0, index=cnt.index, dtype=int)
    g[(cnt == 1)] = 1
    g[(cnt == 2)] = 2
    g[(cnt >= C.DENSITY_SUPER)] = 3
    return g.where(flag, 0)


def _dedupe(flag: pd.Series, grade: pd.Series, category: pd.Series | None = None) -> pd.Series:
    """
    同一连续波段（相邻信号间隔 <= CLUSTER_GAP 个交易日）视为一簇；
    簇内每个等级仅保留首次出现的那一个信号。

    category 用于区分"保留卖出 / 取消卖出"：两类分开计数，
    否则簇内首个达到某等级的恰好是被过滤的灰叉时，真正有效的绿标会被误删。
    """
    keep = pd.Series(False, index=flag.index)
    pos_map = {d: i for i, d in enumerate(flag.index)}
    last_pos = None
    seen: set = set()

    for d in flag.index[flag.values]:
        p = pos_map[d]
        if last_pos is None or p - last_pos > C.CLUSTER_GAP:
            seen = set()                       # 新波段，等级重置
        g = int(grade.loc[d])
        key = (int(category.loc[d]), g) if category is not None else g
        if key not in seen:
            keep.loc[d] = True
            seen.add(key)
        last_pos = p
    return keep


# --------------------------------------------------------------------------- #
# 多口径 / 多周期信号矩阵（供交互看板使用）
# --------------------------------------------------------------------------- #
CALIBERS = [("spread", "背离口径"), ("flow", "净流入口径")]
PERIODS = [
    ("p5_25", 5, 0.025, "滚动5D 2.5%"),
    ("p3_25", 3, 0.025, "滚动3D 2.5%"),
    ("p5_50", 5, 0.05, "滚动5D 5%"),
    ("p10_25", 10, 0.025, "滚动10D 2.5%"),
]


def build_variants(indices: dict, flow: pd.DataFrame, shares: pd.DataFrame, nav: pd.DataFrame) -> dict:
    """
    为看板预计算所有 (口径 × 周期 × 标的) 组合的原始信号。

    前端只做密度分级 / 去重 / 年份筛选，判定逻辑全部在 Python 侧完成，
    保证与后端口径完全一致、且无未来函数（资金流与涨跌同步 shift(1)）。
    """
    primary = indices[C.INDEX_CODE]
    dates = primary.index
    aum = (shares * nav).sum(axis=1, min_count=1)
    prev_aum = aum.shift(1)
    flow_ratio = (flow.sum(axis=1) / prev_aum.where(prev_aum > 0)).astype("float64")
    f_avail = flow_ratio.shift(C.SHIFT_DAYS)
    amt = (flow.sum(axis=1) / 1e8)

    out = {
        "dates": [d.strftime("%Y-%m-%d") for d in dates],
        "close": {},
        "ohlc": {},
        "signals": {cal: {p[0]: {} for p in PERIODS} for cal, _ in CALIBERS},
        "amt": [round(v, 1) if pd.notna(v) else 0 for v in amt.values],
    }

    for code, idx_df in indices.items():
        close = idx_df["close"].reindex(dates).ffill()
        ret = close.pct_change()
        prev_ret = ret.shift(C.SHIFT_DAYS)
        ret150 = close / close.shift(C.EVENT_LOOKBACK) - 1
        out["close"][code] = [round(v, 2) if pd.notna(v) else None for v in close.values]

        # 蜡烛图所需 OHLC：缺 open/high/low 时用 close 兜底，保证图不出空洞
        o = idx_df["open"].reindex(dates).ffill().fillna(close)
        hi = idx_df["high"].reindex(dates).ffill().fillna(close)
        lo = idx_df["low"].reindex(dates).ffill().fillna(close)
        out["ohlc"][code] = {
            "open": [round(v, 2) if pd.notna(v) else None for v in o.values],
            "high": [round(v, 2) if pd.notna(v) else None for v in hi.values],
            "low": [round(v, 2) if pd.notna(v) else None for v in lo.values],
        }

        for cal, div_raw in (("spread", f_avail - prev_ret), ("flow", f_avail)):
            for key, window, tail, _ in PERIODS:
                div = div_raw.rolling(window, min_periods=1).mean()
                roll = div.rolling(C.QUANT_WINDOW, min_periods=C.QUANT_MIN_PERIODS)
                q_hi = roll.quantile(1 - tail)
                q_lo = roll.quantile(tail)

                inflow = f_avail > 0 if C.REQUIRE_FLOW_SIGN else pd.Series(True, index=dates)
                outflow = f_avail < 0 if C.REQUIRE_FLOW_SIGN else pd.Series(True, index=dates)

                buy_mask = (prev_ret < 0) & inflow & (div >= q_hi) & q_hi.notna()
                sell_mask = (prev_ret > 0) & outflow & (div <= q_lo) & q_lo.notna()

                pos = {d: i for i, d in enumerate(dates)}
                buys, sells = [], []
                for d in dates[buy_mask.values]:
                    i = pos[d]
                    buys.append([i, _r(prev_ret.iloc[i]), _r(div.iloc[i]), _r(q_hi.iloc[i]),
                                 _amt(amt.iloc[i])])
                for d in dates[sell_mask.values]:
                    i = pos[d]
                    sells.append([i, _r(prev_ret.iloc[i]), _r(div.iloc[i]), _r(q_lo.iloc[i]),
                                  _r(ret150.iloc[i]), _amt(amt.iloc[i])])
                out["signals"][cal][key][code] = {"buy": buys, "sell": sells}

    return out


def _r(v, digits: int = 2):
    """百分比数值：None 安全、保留指定小数。"""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return None
    return round(float(v) * 100, digits)


def _amt(v, digits: int = 1):
    """金额数值（亿元）：原样保留，不做百分比换算。"""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return None
    return round(float(v), digits)


# --------------------------------------------------------------------------- #
# 汇总
# --------------------------------------------------------------------------- #
def summarize(df: pd.DataFrame) -> dict:
    buy = df[df["buy_mark"]]
    sell_keep = df[df["sell_keep"] & df["sell_mark"]]
    sell_cancel = df[df["sell_cancel"] & df["sell_mark"]]
    return {
        "买入背离": len(buy),
        "买入_弱": int((buy["buy_grade"] == 1).sum()),
        "买入_强": int((buy["buy_grade"] == 2).sum()),
        "买入_超强": int((buy["buy_grade"] == 3).sum()),
        "保留卖出": len(sell_keep),
        "取消卖出": len(sell_cancel),
        "原始买入": int(df["buy_raw"].sum()),
        "原始卖出": int(df["sell_raw"].sum()),
        "样本区间": f"{df.index.min():%Y-%m-%d} ~ {df.index.max():%Y-%m-%d}",
        "交易日": len(df),
    }
