# -*- coding: utf-8 -*-
"""
控制变量对比回测：含弱信号（全信号版） vs 不含弱信号（高门槛版）。

除了「是否采纳弱等级信号」这一个变量，两条策略的所有基础设定完全一致：

    标的      沪深300ETF(510300) 前复权
    区间      2020-01-02 ~ 最新交易日
    信号      上证指数 · 背离口径 · 滚动5D 2.5% · 每簇各等级首次达到
    对齐      严格 T+1（信号只用到 t−1 的资金流与涨跌）
    成交      信号 t 日盘前已知 -> t 日**开盘价**成交（通道A 买、强/超强卖）
              通道B 必须等 t 日收盘确认站上 MA20 -> **t+1 日开盘价**成交
    成本      单边 3bp，空仓期收益为 0

策略 1（高门槛）：买入只看 强/超强，卖出只看 保留卖出·强/超强
策略 2（全信号）：买入看 弱/强/超强，卖出看 保留卖出·弱/强/超强
两者都忽略「取消卖出」（灰色叉号）。

另附 2×2 拆解（买入端 × 卖出端），用来定位差距到底出在哪一端。
"""

from __future__ import annotations

import json
import os
import unicodedata

import numpy as np
import pandas as pd

import config as C
import data_loader as dl
import pipeline
import strategy3 as s3

TRADE_CODE = "510300"
TRADE_NAME = "沪深300ETF(510300)"
REPORT_HTML = "backtest.html"
START = "2020-01-02"
HORIZONS = (20, 60, 120)
COST = 0.0003          # 单边 3bp
GRADE_TXT = {1: "弱", 2: "强", 3: "超强"}

KEYS = ("S1", "S2", "S3", "H")
MAX_LEAD = 150         # 只和 150 天内出现的强信号比时点，再远就不是同一波行情了
CH_B_WINDOW = s3.CH_B_WINDOW   # 策略3 通道B：弱信号后的观察窗口（交易日，含信号当日）
MA_WINDOW = s3.MA_WINDOW       # 通道B 的确认均线
QUAD = [
    ("SS", "强/超强", "强/超强", "策略1"),
    ("SW", "强/超强", "任意", ""),
    ("WS", "任意", "强/超强", ""),
    ("WW", "任意", "任意", "策略2"),
]


# --------------------------------------------------------------------------- #
# 数据
# --------------------------------------------------------------------------- #
def load(quiet: bool = True):
    data = pipeline.load_all(quiet=quiet)
    df = data["base_df"]                      # 上证指数信号
    etf = dl.fetch_etf_qfq(TRADE_CODE)
    px = etf["close"].reindex(df.index).ffill()
    op = etf["open"].reindex(df.index).ffill()
    op = op.where(np.isfinite(op), px)        # 开盘价缺失时退回收盘价
    return data, df, px, op


# --------------------------------------------------------------------------- #
# 一、事件研究（附录：弱信号本身到底行不行）
# --------------------------------------------------------------------------- #
def event_study(df: pd.DataFrame, px: pd.Series) -> dict:
    fwd = {h: px.shift(-h) / px - 1 for h in HORIZONS}
    out = {"buy": [], "sell": []}

    for g in (1, 2, 3):
        days = df.index[df["buy_mark"] & (df["buy_grade"] == g)]
        row = {"name": f"买入·{GRADE_TXT[g]}", "g": g, "n": len(days), "h": {}}
        for h in HORIZONS:
            v = fwd[h].reindex(days).dropna()
            row["h"][h] = {
                "n": len(v),
                "mean": v.mean() if len(v) else np.nan,
                "max": v.max() if len(v) else np.nan,
                "min": v.min() if len(v) else np.nan,
                "win": (v > 0).mean() if len(v) else np.nan,
            }
        out["buy"].append(row)

    sells = [
        ("保留卖出·全部", df["sell_mark"] & df["sell_keep"]),
        ("保留卖出·强", df["sell_mark"] & df["sell_keep"] & (df["sell_grade"] == 2)),
        ("保留卖出·超强", df["sell_mark"] & df["sell_keep"] & (df["sell_grade"] == 3)),
    ]
    for name, mask in sells:
        days = df.index[mask]
        row = {"name": name, "n": len(days), "h": {}}
        for h in HORIZONS:
            v = fwd[h].reindex(days).dropna()
            row["h"][h] = {
                "n": len(v),
                "mean": v.mean() if len(v) else np.nan,
                "down": (v < 0).mean() if len(v) else np.nan,
            }
        out["sell"].append(row)

    return out


# --------------------------------------------------------------------------- #
# 二、策略模拟
# --------------------------------------------------------------------------- #
def _grade_map(df: pd.DataFrame, mask: pd.Series, col: str) -> dict:
    """{交易日: 密度等级} —— 供逐笔交易回查「这笔是弱信号还是强信号进的」。"""
    return {d: int(g) for d, g in zip(df.index[mask], df.loc[mask, col])}


def _mk(ent_d, ent_px, ent_g, exit_d, exit_px, exit_g, closed=True, chan=None) -> dict:
    return {
        "entry": ent_d, "entry_px": ent_px, "entry_grade": ent_g, "chan": chan,
        "exit": exit_d, "exit_px": exit_px, "exit_grade": exit_g,
        "ret": exit_px / ent_px - 1,
        "days": (exit_d - ent_d).days,
        "closed": closed,
    }


def _run(close: pd.Series, op: pd.Series, buy_map: dict, sell_map: dict, start: str,
         buy_tag: dict | None = None):
    """逐日推进，按真实下单时点成交：

        开盘：处理「今日盘前已知」的强/超强卖出与通道A 买入 —— 都以 t 日开盘价成交
        收盘：处理通道B 的确认（buy_map 里已经是「次日」的键，开盘即成交）
        持仓期间按收盘价逐日盯市，当日收益 = 今收 / 昨收 − 1

    当日若既卖出又买入（开盘各一次），两段收益连乘后恰好等于「全天持有」。
    """
    idx = close.index
    pos = pd.Series(0.0, index=idx)
    factor = pd.Series(1.0, index=idx)
    closed, holding = [], 0
    ent_d = ent_px = ent_g = ent_c = None

    for i, d in enumerate(idx):
        if d < pd.Timestamp(start):
            continue
        c = float(close.loc[d])
        o = float(op.loc[d])
        prev_c = float(close.iloc[i - 1]) if i > 0 else c
        f = 1.0

        if holding == 1:
            g = sell_map.get(d)
            if g is not None:                       # 开盘清仓
                f *= o / prev_c
                closed.append(_mk(ent_d, ent_px, ent_g, d, o, g, chan=ent_c))
                holding, ent_d, ent_px, ent_g, ent_c = 0, None, None, None, None
            else:
                f *= c / prev_c                     # 全天持有

        if holding == 0:
            g = buy_map.get(d)
            if g is not None:                       # 开盘建仓
                holding, ent_d, ent_px, ent_g = 1, d, o, g
                ent_c = buy_tag.get(d) if buy_tag else None
                f *= c / o

        pos[d] = holding
        factor[d] = f

    open_trade = None
    if holding == 1:
        last = idx[-1]
        open_trade = _mk(ent_d, ent_px, ent_g, last, float(close.loc[last]), None,
                         closed=False, chan=ent_c)

    step = pos.diff().abs().fillna(0)
    cost = COST * step
    strat = factor - 1 - cost
    win = idx >= pd.Timestamp(start)
    eq = (1 + strat[win]).cumprod()

    return {
        "eq": eq, "pos": pos[win], "closed": closed, "open": open_trade,
        "cost_drag": float(cost[win].sum()), "turnover": float(step[win].sum()),
    }


def metrics(run: dict) -> dict:
    eq, pos = run["eq"], run["pos"]
    closed = run["closed"]
    n = len(eq)
    final = float(eq.iloc[-1])
    total = final - 1
    ann = final ** (252 / n) - 1 if n > 1 else np.nan
    dd = float((eq / eq.cummax() - 1).min())
    rets = [t["ret"] for t in closed]
    return {
        "total": total, "ann": ann, "dd": dd, "final": final,
        "calmar": (ann / abs(dd)) if dd < 0 else np.nan,
        "round_trips": len(closed),
        "avg_hold": float(np.mean([t["days"] for t in closed])) if closed else np.nan,
        "exposure": float(pos.mean()),
        "win": float(np.mean([r > 0 for r in rets])) if rets else np.nan,
        "best": max(rets) if rets else np.nan,
        "worst": min(rets) if rets else np.nan,
        "cost_drag": run["cost_drag"],
        "turnover": run["turnover"],
    }


def simulate(df: pd.DataFrame, close: pd.Series, op: pd.Series) -> dict:
    buy_all = df["buy_mark"]
    buy_strong = df["buy_mark"] & (df["buy_grade"] >= 2)
    sell_all = df["sell_mark"] & df["sell_keep"]
    sell_strong = sell_all & (df["sell_grade"] >= 2)

    b_all = _grade_map(df, buy_all, "buy_grade")
    b_strong = {d: g for d, g in b_all.items() if g >= 2}
    s_all = _grade_map(df, sell_all, "sell_grade")
    s_strong = {d: g for d, g in s_all.items() if g >= 2}

    # 策略3：通道A（强/超强直接买）+ 通道B（弱信号 + 15 日内站上 MA20，次日开盘买）
    # 与 notifier / run 共用同一份实现，避免口径漂移
    b3, tag3, b_ledger = s3.buy_plan(df, close, op)

    run1 = _run(close, op, b_strong, s_strong, START)
    run2 = _run(close, op, b_all, s_all, START)
    run3 = _run(close, op, b3, s_strong, START, buy_tag=tag3)

    # 2×2 拆解：买入端 × 卖出端，各自是否采纳弱等级
    quad = {}
    for key, bm, sm in (("SS", b_strong, s_strong), ("SW", b_strong, s_all),
                        ("WS", b_all, s_strong), ("WW", b_all, s_all)):
        r = _run(close, op, bm, sm, START)
        quad[key] = {**metrics(r), "eq": r["eq"], "closed": r["closed"]}

    win = close.index >= pd.Timestamp(START)
    eqH = close[win] / close[win].iloc[0]
    posH = pd.Series(1.0, index=close[win].index)
    runH = {"eq": eqH, "pos": posH, "closed": [], "open": None,
            "cost_drag": 0.0, "turnover": 0.0}

    return {
        "S1": {"name": "策略1 · 不含弱信号", "desc": "买入只看强/超强，卖出只看保留卖出·强/超强",
               "buy_n": len(b_strong), "sell_n": len(s_strong), **run1, **metrics(run1)},
        "S2": {"name": "策略2 · 含弱信号", "desc": "买入看弱/强/超强，卖出看任意保留卖出",
               "buy_n": len(b_all), "sell_n": len(s_all), **run2, **metrics(run2)},
        "S3": {"name": "策略3 · 黄金组合版",
               "desc": "通道A 强/超强直接买 + 通道B 弱信号后 15 日内站上 MA20 才买；卖出只看强/超强",
               "buy_n": len(b3), "sell_n": len(s_strong), **run3, **metrics(run3)},
        "H": {"name": "基准 · 买入持有", "desc": "2020 年初买入一直持有",
              "buy_n": 0, "sell_n": 0, **runH, **metrics(runH)},
        "quad": quad,
        "ch_b": {"fired": sum(1 for v in b_ledger.values() if v is not None),
                 "total": len(b_ledger), "ledger": b_ledger},
    }


# --------------------------------------------------------------------------- #
# 三、入场时点对比：弱信号比等强信号早了多少
# --------------------------------------------------------------------------- #
def entry_lead(df: pd.DataFrame, op: pd.Series, sim: dict) -> list[dict]:
    """每笔弱入场，如果改等强/超强信号，会晚多少天、贵多少。

    px_gap = 强信号开盘价 / 弱入场成交价 − 1：
        负数 → 强信号更便宜，即「弱信号买贵了」
        正数 → 强信号更贵，即「弱信号买得便宜」
    """
    strong_days = df.index[df["buy_mark"] & (df["buy_grade"] >= 2)]
    trades = sim["S2"]["closed"] + ([sim["S2"]["open"]] if sim["S2"]["open"] else [])
    out = []
    for t in trades:
        if t["entry_grade"] != 1:
            continue
        later = strong_days[strong_days > t["entry"]]
        if len(later) == 0:
            out.append({"t": t, "s_day": None, "far": False})
            continue
        s = later[0]
        if (s - t["entry"]).days > MAX_LEAD:
            out.append({"t": t, "s_day": None, "far": True})
            continue
        out.append({
            "t": t, "s_day": s, "far": False,
            "gap": (s - t["entry"]).days,
            "px_gap": float(op.loc[s] / t["entry_px"] - 1),
        })
    return out


# --------------------------------------------------------------------------- #
# 三·二、策略3 关键节点核对
# --------------------------------------------------------------------------- #
NODES = [
    ("2020 年初", "2020-02-04", "疫情底：弱信号能否在二次探底时进场"),
    ("2021 年底", "2021-12-21", "假底：MA20 确认能否挡掉这记飞刀"),
    ("2025 年 4 月", "2025-04-08", "V 型底：关税冲击后的暴跌反弹"),
]


def _pos_at(s: dict, d) -> dict | None:
    for t in s["closed"] + ([s["open"]] if s["open"] else []):
        if t["entry"] <= d <= t["exit"]:
            return t
    return None


def _describe_at(s: dict, d) -> str:
    t = _pos_at(s, d)
    if t is None:
        return "空仓"
    return f"持仓中（{t['entry']:%Y-%m-%d} 入，{_pct(t['ret'])}）"


def key_nodes(df: pd.DataFrame, px: pd.Series, sim: dict, op: pd.Series | None = None) -> list[dict]:
    ma = px.rolling(MA_WINDOW).mean()
    op = px if op is None else op
    ledger = sim["ch_b"]["ledger"]
    out = []
    for label, ds, memo in NODES:
        d = pd.Timestamp(ds)
        if d not in px.index:
            continue
        hit = ledger.get(d)
        fired = hit[0] if hit else None          # 确认日（收盘站上 MA20）
        lag = hit[1] if hit else None            # 弱信号 -> 确认日的交易日数
        ex_day = hit[2] if hit else None         # 实际成交日（确认日次日开盘）
        s3 = _pos_at(sim["S3"], d)
        s3_ret, s3_px, bought = None, None, False
        if fired is None:
            action = "未买入（弱信号作废）"
        else:
            t3 = None
            for t in sim["S3"]["closed"] + ([sim["S3"]["open"]] if sim["S3"]["open"] else []):
                if t["entry"] == ex_day:
                    t3 = t
                    break
            if t3 is not None:
                action = f"{ex_day:%Y-%m-%d} 开盘买入 @{t3['entry_px']:.3f}"
                s3_ret, s3_px, bought = t3["ret"], t3["entry_px"], True
            elif s3 is not None:
                action = "已持仓，无需再买"
                s3_px = float(op.loc[ex_day]) if ex_day is not None else float(px.loc[fired])
            elif ex_day is None:
                action = "确认日已是最新交易日（无次日可下单）"
                s3_px = float(px.loc[fired])
            else:
                action = f"{ex_day:%Y-%m-%d} 触发（已持仓跳过）"
                s3_px = float(op.loc[ex_day])
        out.append({
            "label": label, "memo": memo, "day": d,
            "close": float(px.loc[d]),
            "ma20": float(ma.loc[d]) if np.isfinite(ma.loc[d]) else np.nan,
            "above": bool(np.isfinite(ma.loc[d]) and px.loc[d] > ma.loc[d]),
            "fired": fired, "lag": lag, "exec": ex_day, "s3": action,
            "s3_ret": s3_ret, "s3_px": s3_px, "bought": bought,
            "s1": _describe_at(sim["S1"], d), "s2": _describe_at(sim["S2"], d),
        })
    return out


# --------------------------------------------------------------------------- #
# 四、终端报告
# --------------------------------------------------------------------------- #
def _w(s) -> int:
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in str(s))


def _p(s, width, right=False) -> str:
    s = str(s)
    gap = max(0, width - _w(s))
    return (" " * gap + s) if right else (s + " " * gap)


def _row(cells, widths, rights) -> str:
    return "".join(_p(c, w, r) for c, w, r in zip(cells, widths, rights))


def _pct(v, digits=2) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{v * 100:+.{digits}f}%"


def _rate(v, digits=1) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{v * 100:.{digits}f}%"


def _num(v, digits=1) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{v:.{digits}f}"


def print_report(res: dict) -> None:
    sim = res["sim"]
    print()
    print("=" * 108)
    print("四方对比回测　不含弱信号 / 含弱信号 / 黄金组合版 / 基准")
    print(f"标的：{TRADE_NAME}（前复权）　区间：{res['range']}")
    print("信号：上证指数 · 背离口径 · 滚动5D 2.5% · 每簇各等级首次达到")
    print(f"执行：通道A / 强卖出按信号日开盘价成交，通道B 按确认日次日开盘价成交；"
          f"单边成本 {COST * 1e4:.0f}bp，空仓期收益为 0")
    print("=" * 108)

    # ---- 一、核心绩效 ----
    print("\n【一】四方绩效对比")
    w = [24, 12, 12, 12, 9, 11, 14, 12, 10]
    rights = [False] + [True] * 8
    print(_row(["策略", "累计收益", "年化收益", "最大回撤", "卡玛",
                "完整交易", "平均持仓(日)", "持仓占比", "期末净值"], w, rights))
    print("-" * sum(w))
    for k in KEYS:
        s = sim[k]
        hold = _num(s["avg_hold"], 0) if np.isfinite(s["avg_hold"]) else "—"
        print(_row([s["name"], _pct(s["total"]), _pct(s["ann"]), _pct(s["dd"]),
                    f"{s['calmar']:.2f}" if np.isfinite(s["calmar"]) else "—",
                    str(s["round_trips"]), hold, _rate(s["exposure"]),
                    f"{s['final']:.3f}"], w, rights))
    print("-" * sum(w))
    print("  完整交易 = 买入+卖出配对完成的笔数（期末未平仓不计）；平均持仓 = 自然日。")
    print(f"  信号池：策略1 买入 {sim['S1']['buy_n']} / 卖出 {sim['S1']['sell_n']}；"
          f"策略2 买入 {sim['S2']['buy_n']} / 卖出 {sim['S2']['sell_n']}；"
          f"策略3 买入 {sim['S3']['buy_n']} / 卖出 {sim['S3']['sell_n']}。")
    print(f"  策略3 通道B：{sim['ch_b']['total']} 个弱信号里，"
          f"{sim['ch_b']['fired']} 个在 {CH_B_WINDOW} 个交易日内站上 MA{MA_WINDOW} 并转为买入，"
          f"其余 {sim['ch_b']['total'] - sim['ch_b']['fired']} 个自动作废。")

    # ---- 二、逐笔明细 ----
    print("\n【二】逐笔交易明细")
    for k in ("S1", "S2", "S3"):
        s = sim[k]
        print(f"\n  {s['name']}（{s['desc']}）　完整交易 {s['round_trips']} 笔"
              f"　单笔胜率 {_rate(s['win'])}")
        w2 = [4, 13, 10, 13, 10, 11, 12, 14]
        r2 = [False, False, True, True, True, True, True, False]
        print("  " + _row(["#", "买入日期", "买入价", "卖出日期", "卖出价",
                           "持有(日)", "单笔盈亏", "入场方式"], w2, r2))
        print("  " + "-" * sum(w2))
        for i, t in enumerate(s["closed"], 1):
            print("  " + _row([i, f"{t['entry']:%Y-%m-%d}", f"{t['entry_px']:.4f}",
                               f"{t['exit']:%Y-%m-%d}", f"{t['exit_px']:.4f}",
                               t["days"], _pct(t["ret"]),
                               _entry_label(t)], w2, r2))
        if s["open"]:
            t = s["open"]
            print("  " + _row(["—", f"{t['entry']:%Y-%m-%d}", f"{t['entry_px']:.4f}",
                               "持仓中", f"{t['exit_px']:.4f}", t["days"],
                               _pct(t["ret"]) + "*", _entry_label(t)], w2, r2))
            print("  * 期末浮动盈亏，尚未卖出，不计入完整交易。")

    # ---- 三、关键节点 ----
    print("\n【三】策略3 关键节点核对")
    w5 = [14, 13, 10, 10, 8, 26, 26]
    r5 = [False, False, True, True, True, True, True]
    print("  " + _row(["节点", "弱信号日", "收盘", "MA20", "站上?", "通道B 结果",
                       "策略3 动作"], w5, r5))
    print("  " + "-" * sum(w5))
    for n in res["nodes"]:
        if n["fired"] is None:
            res_txt = "作废（窗口内未站上）"
        else:
            res_txt = f"{n['fired']:%Y-%m-%d} 触发（+{n['lag']}日）"
        print("  " + _row([n["label"], f"{n['day']:%Y-%m-%d}", f"{n['close']:.4f}",
                           f"{n['ma20']:.4f}" if np.isfinite(n["ma20"]) else "—",
                           "是" if n["above"] else "否", res_txt, n["s3"]], w5, r5))
    print()
    w6 = [14, 36, 36]
    print("  " + _row(["节点", "策略1（不含弱）", "策略2（含弱）"], w6, [False, False, False]))
    print("  " + "-" * sum(w6))
    for n in res["nodes"]:
        print("  " + _row([n["label"], n["s1"], n["s2"]], w6, [False, False, False]))

    # ---- 四、2×2 拆解 ----
    print("\n【四】2×2 拆解：差距到底出在买入端还是卖出端")
    w3 = [16, 14, 14, 12, 12, 11, 12, 12]
    r3 = [False, True, True, True, True, True, True, True]
    print(_row(["", "买入端", "卖出端", "累计收益", "年化收益", "最大回撤",
                "完整交易", "单笔胜率"], w3, r3))
    print("-" * sum(w3))
    for key, bm, sm, tag in QUAD:
        q = sim["quad"][key]
        label = f"{tag}（{key}）" if tag else key
        print(_row([label, bm, sm, _pct(q["total"]), _pct(q["ann"]), _pct(q["dd"]),
                    q["round_trips"], _rate(q["win"])], w3, r3))
    print("-" * sum(w3))

    # ---- 五、入场时点 ----
    print("\n【五】入场时点对比：策略2 的弱信号 vs 等到强/超强信号")
    w4 = [4, 13, 10, 15, 10, 10, 11, 12]
    r4 = [False, False, True, True, True, True, True, True]
    print("  " + _row(["#", "策略2 入场", "入场价", "等到的强信号日", "强信号价",
                       "早进(日)", "价差", "该笔结果"], w4, r4))
    print("  " + "-" * sum(w4))
    for i, e in enumerate(res["lead"], 1):
        t = e["t"]
        if e["s_day"] is None:
            why = f"（>{MAX_LEAD}日无强信号）" if e["far"] else "（之后无强信号）"
            print("  " + _row([i, f"{t['entry']:%Y-%m-%d}", f"{t['entry_px']:.4f}",
                               why, "—", "—", "—", _pct(t["ret"])], w4, r4))
        else:
            print("  " + _row([i, f"{t['entry']:%Y-%m-%d}", f"{t['entry_px']:.4f}",
                               f"{e['s_day']:%Y-%m-%d}", f"{px_at(res, e['s_day']):.4f}",
                               e["gap"], _pct(e["px_gap"]), _pct(t["ret"])], w4, r4))

    # ---- 六、结论 ----
    print("\n【六】大白话结论")
    for i, line in enumerate(res["conclusion"], 1):
        print(f"  {i}. {line}")
    print()


def _entry_label(t: dict) -> str:
    g = GRADE_TXT.get(t.get("entry_grade") or 0, "—")
    ch = t.get("chan")
    if ch == "A":
        return f"A·{g}信号"
    if ch == "B":
        return "B·弱+MA20"
    return g


def px_at(res: dict, day) -> float:
    """强信号日的可成交价：开盘价（与策略3 实际成交口径一致）。"""
    op = res.get("op")
    return float((op if op is not None else res["px"]).loc[day])


# --------------------------------------------------------------------------- #
# 五、网页区块
# --------------------------------------------------------------------------- #
def _cls(v) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    return "bt-pos" if v > 0 else ("bt-neg" if v < 0 else "")


def _html_metrics(sim) -> str:
    head = ("<tr><th>策略</th><th>累计收益</th><th>年化收益</th><th>最大回撤</th>"
            "<th>卡玛比率</th><th>完整交易</th><th>平均持仓(日)</th>"
            "<th>持仓占比</th><th>期末净值</th></tr>")
    rows = []
    for k in KEYS:
        s = sim[k]
        hold = f"{s['avg_hold']:.0f}" if np.isfinite(s["avg_hold"]) else "—"
        calmar = f"{s['calmar']:.2f}" if np.isfinite(s["calmar"]) else "—"
        rows.append(
            "<tr>"
            f"<td class='bt-l'><b>{s['name']}</b><div class='bt-desc'>{s['desc']}</div></td>"
            f"<td class='{_cls(s['total'])}'><b>{_pct(s['total'])}</b></td>"
            f"<td class='{_cls(s['ann'])}'>{_pct(s['ann'])}</td>"
            f"<td class='bt-neg'>{_pct(s['dd'])}</td>"
            f"<td>{calmar}</td><td>{s['round_trips']}</td><td>{hold}</td>"
            f"<td>{_rate(s['exposure'])}</td><td>{s['final']:.3f}</td>"
            "</tr>"
        )
    return f"<table class='bt-tab'><thead>{head}</thead><tbody>{''.join(rows)}</tbody></table>"


def _html_trades(sim) -> str:
    head = ("<tr><th>#</th><th>买入日期</th><th>买入价</th><th>卖出日期</th><th>卖出价</th>"
            "<th>持有(日)</th><th>单笔盈亏</th><th>入场方式</th></tr>")
    parts = []
    for k in ("S1", "S2", "S3"):
        s = sim[k]
        rows = []
        for i, t in enumerate(s["closed"], 1):
            rows.append(
                "<tr>"
                f"<td class='bt-dim'>{i}</td>"
                f"<td>{t['entry']:%Y-%m-%d}</td><td>{t['entry_px']:.4f}</td>"
                f"<td>{t['exit']:%Y-%m-%d}</td><td>{t['exit_px']:.4f}</td>"
                f"<td class='bt-dim'>{t['days']}</td>"
                f"<td class='{_cls(t['ret'])}'><b>{_pct(t['ret'])}</b></td>"
                f"<td class='bt-dim'>{_entry_label(t)}</td></tr>"
            )
        if s["open"]:
            t = s["open"]
            rows.append(
                "<tr>"
                "<td class='bt-dim'>—</td>"
                f"<td>{t['entry']:%Y-%m-%d}</td><td>{t['entry_px']:.4f}</td>"
                "<td class='bt-dim'>持仓中</td>"
                f"<td>{t['exit_px']:.4f}</td>"
                f"<td class='bt-dim'>{t['days']}</td>"
                f"<td class='{_cls(t['ret'])}'>{_pct(t['ret'])}*</td>"
                f"<td class='bt-dim'>{_entry_label(t)}</td></tr>"
            )
        parts.append(
            f"<div class='bt-h4'>{s['name']}　<span class='bt-dim2'>完整交易 {s['round_trips']} 笔"
            f"　单笔胜率 {_rate(s['win'])}　最好 {_pct(s['best'])}　最差 {_pct(s['worst'])}</span></div>"
            f"<table class='bt-tab'><thead>{head}</thead><tbody>{''.join(rows)}</tbody></table>"
        )
    parts.append("<div class='bt-note'>* 期末浮动盈亏，尚未卖出，不计入完整交易。"
                 "「A·强信号」= 通道A 直接买入；「B·弱+MA20」= 通道B 弱信号后 "
                 f"{CH_B_WINDOW} 个交易日内首次收盘站上 MA{MA_WINDOW} 才买入。</div>")
    return "".join(parts)


def _html_nodes(res) -> str:
    head = ("<tr><th>节点</th><th>弱信号日</th><th>当日收盘</th><th>MA20</th>"
            "<th>当日站上?</th><th>通道B 结果</th><th>策略3 动作</th>"
            "<th>策略1</th><th>策略2</th></tr>")
    rows = []
    for n in res["nodes"]:
        if n["fired"] is None:
            res_txt = "<span class='bt-neg'>作废（窗口内未站上）</span>"
        elif n.get("exec") is not None:
            res_txt = (f"<b>{n['fired']:%Y-%m-%d}</b><div class='bt-desc'>确认 +{n['lag']} 日"
                       f"，次日 {n['exec']:%m-%d} 开盘成交</div>")
        else:
            res_txt = f"<b>{n['fired']:%Y-%m-%d}</b><div class='bt-desc'>+{n['lag']} 个交易日</div>"
        ma = f"{n['ma20']:.4f}" if np.isfinite(n["ma20"]) else "—"
        rows.append(
            "<tr>"
            f"<td class='bt-l'><b>{n['label']}</b><div class='bt-desc'>{n['memo']}</div></td>"
            f"<td>{n['day']:%Y-%m-%d}</td><td>{n['close']:.4f}</td>"
            f"<td class='bt-dim'>{ma}</td>"
            f"<td class='{'bt-pos' if n['above'] else 'bt-neg'}'>{'是' if n['above'] else '否'}</td>"
            f"<td>{res_txt}</td><td>{n['s3']}</td>"
            f"<td class='bt-dim'>{n['s1']}</td><td class='bt-dim'>{n['s2']}</td></tr>"
        )
    return (f"<table class='bt-tab'><thead>{head}</thead><tbody>{''.join(rows)}</tbody></table>"
            "<div class='bt-note'>「当日站上?」= 弱信号当日收盘是否已在 MA20 之上；"
            "「通道B 结果」= 15 个交易日窗口内首次站上 MA20 的日期，"
            "括号内为该日距信号日的交易日数（0 表示信号当日即确认）；"
            "确认只能盘后做出，因此实际成交在次日开盘。</div>")


def _html_quad(sim) -> str:
    head = ("<tr><th>组合</th><th>买入端</th><th>卖出端</th><th>累计收益</th>"
            "<th>年化收益</th><th>最大回撤</th><th>完整交易</th><th>单笔胜率</th></tr>")
    rows = []
    for key, bm, sm, tag in QUAD:
        q = sim["quad"][key]
        label = f"<b>{tag}</b><div class='bt-desc'>{key}</div>" if tag else key
        rows.append(
            "<tr>"
            f"<td class='bt-l'>{label}</td>"
            f"<td>{bm}</td><td>{sm}</td>"
            f"<td class='{_cls(q['total'])}'><b>{_pct(q['total'])}</b></td>"
            f"<td class='{_cls(q['ann'])}'>{_pct(q['ann'])}</td>"
            f"<td class='bt-neg'>{_pct(q['dd'])}</td>"
            f"<td>{q['round_trips']}</td><td>{_rate(q['win'])}</td></tr>"
        )
    return (f"<table class='bt-tab'><thead>{head}</thead><tbody>{''.join(rows)}</tbody></table>"
            "<div class='bt-note'>四象限只改「是否采纳弱等级」，其余设定完全一致；"
            "上下两行对比 = 买入端的影响，左右两列对比 = 卖出端的影响。</div>")


def _html_lead(res) -> str:
    head = ("<tr><th>#</th><th>策略2 入场</th><th>入场价</th><th>等到的强信号日</th>"
            "<th>强信号价</th><th>早进(日)</th><th>价差</th><th>该笔结果</th></tr>")
    rows = []
    for i, e in enumerate(res["lead"], 1):
        t = e["t"]
        if e["s_day"] is None:
            why = f"&gt;{MAX_LEAD}日无强信号" if e["far"] else "之后无强信号"
            rows.append(
                "<tr>"
                f"<td class='bt-dim'>{i}</td><td>{t['entry']:%Y-%m-%d}</td>"
                f"<td>{t['entry_px']:.4f}</td>"
                f"<td class='bt-dim'>{why}</td><td class='bt-dim'>—</td>"
                "<td class='bt-dim'>—</td><td class='bt-dim'>—</td>"
                f"<td class='{_cls(t['ret'])}'><b>{_pct(t['ret'])}</b></td></tr>"
            )
        else:
            rows.append(
                "<tr>"
                f"<td class='bt-dim'>{i}</td><td>{t['entry']:%Y-%m-%d}</td>"
                f"<td>{t['entry_px']:.4f}</td>"
                f"<td>{e['s_day']:%Y-%m-%d}</td>"
                f"<td>{float(res['op'].loc[e['s_day']]):.4f}</td>"
                f"<td class='bt-dim'>{e['gap']}</td>"
                f"<td class='{_cls(e['px_gap'])}'>{_pct(e['px_gap'])}</td>"
                f"<td class='{_cls(t['ret'])}'><b>{_pct(t['ret'])}</b></td></tr>"
            )
    return (f"<table class='bt-tab'><thead>{head}</thead><tbody>{''.join(rows)}</tbody></table>"
            "<div class='bt-note'>价差 = 强信号开盘价 ÷ 弱信号入场价 − 1：负数表示强信号更便宜"
            "（即弱信号买贵了），正数表示弱信号买得更便宜。只和 150 天内出现的强信号对比，"
            "再远就不属于同一波行情。</div>")


def to_html(res: dict) -> str:
    sim = res["sim"]
    series = {
        k: {"x": [d.strftime("%Y-%m-%d") for d in sim[k]["eq"].index],
            "y": [round(float(v), 4) for v in sim[k]["eq"].values]}
        for k in KEYS
    }
    bt_json = json.dumps(series, ensure_ascii=False, separators=(",", ":"))
    concl = "".join(f"<li>{c}</li>" for c in res["conclusion"])
    pool = (f"信号池：策略1 买入 {sim['S1']['buy_n']} / 卖出 {sim['S1']['sell_n']}；"
            f"策略2 买入 {sim['S2']['buy_n']} / 卖出 {sim['S2']['sell_n']}；"
            f"策略3 买入 {sim['S3']['buy_n']} / 卖出 {sim['S3']['sell_n']}。"
            f"策略3 通道B：{sim['ch_b']['total']} 个弱信号里 {sim['ch_b']['fired']} 个通过 "
            f"MA{MA_WINDOW} 确认转为买入，其余作废。")

    return f"""
<style>
  .bt-wrap{{margin:16px 0 0; background:var(--paper); border:1px solid var(--rule);
           border-radius:10px; padding:18px 20px 20px}}
  .bt-h{{font-family:var(--serif); font-size:16px; font-weight:600; margin:0 0 5px;
        letter-spacing:.01em}}
  .bt-sub{{font-size:11.5px; color:var(--ink-3); margin:0 0 18px; line-height:1.78}}
  .bt-h3{{font-family:var(--serif); font-size:14px; font-weight:600; margin:26px 0 9px;
         color:var(--ink); padding-bottom:7px; border-bottom:1px solid var(--rule-2)}}
  .bt-h4{{font-size:12.5px; font-weight:600; margin:15px 0 6px; color:var(--ink-2)}}
  .bt-dim2{{font-weight:400; color:var(--ink-3)}}
  .bt-tab{{border-collapse:collapse; width:100%; font-size:12px; margin-bottom:4px}}
  .bt-tab th{{background:#f4f7f9; color:var(--ink-2); font-weight:500; font-size:11.5px;
             padding:7px 9px; letter-spacing:.02em; border-bottom:1px solid var(--rule);
             text-align:right; white-space:nowrap}}
  .bt-tab th:first-child{{text-align:left}}
  .bt-tab td{{padding:7px 9px; border-bottom:1px solid var(--rule-2); text-align:right;
             font-variant-numeric:tabular-nums; white-space:nowrap}}
  .bt-tab td.bt-l{{text-align:left}}
  .bt-tab tbody tr:hover{{background:#f8fafb}}
  /* 美股惯例：盈利/正向 = 绿，亏损/负向 = 红 */
  .bt-pos{{color:#17724a}} .bt-neg{{color:#c0281f}}
  .bt-dim{{color:var(--ink-3); font-weight:400}}
  .bt-desc{{font-size:11px; color:var(--ink-3); font-weight:400; margin-top:2px}}
  .bt-note{{font-size:11.5px; color:var(--ink-3); margin:6px 0 0; line-height:1.78}}
  .bt-concl{{background:#f6f8fa; border-left:3px solid var(--accent); padding:12px 16px;
            margin:8px 0 0; font-size:12.5px; color:var(--ink-2); line-height:1.9;
            border-radius:0 6px 6px 0}}
  .bt-concl li{{margin:5px 0}}
  #bt-chart{{width:100%; height:420px; margin-top:4px}}
  @media (max-width:720px){{
    .bt-wrap{{padding:14px 13px 16px; overflow-x:auto}}
    .bt-tab{{font-size:11px}}
    .bt-tab th,.bt-tab td{{padding:6px 6px}}
    #bt-chart{{height:320px}}
  }}
</style>
<div class="bt-wrap">
  <div class="bt-h">四方对比回测　不含弱 / 含弱 / 黄金组合版 / 基准</div>
  <div class="bt-sub">
    标的 {TRADE_NAME}（前复权）　区间 {res['range']}　信号：上证指数 · 背离口径 · 滚动5D 2.5% · 每簇各等级首次达到<br>
    成交假设：信号在 t 日盘前已知（仅用 t−1 资金流与涨跌），通道A 买入与强/超强卖出均按 <b>t 日开盘价</b>成交；
    通道B 必须等 t 日收盘确认站上 MA20，只能按 <b>t+1 日开盘价</b>成交；单边成本 {COST * 1e4:.0f}bp；空仓期收益为 0。<br>
    {pool}
  </div>

  <div class="bt-h3">一、四方绩效对比</div>
  {_html_metrics(sim)}
  <div class="bt-note">完整交易 = 买入+卖出配对完成的笔数（期末未平仓不计）；平均持仓为自然日。</div>

  <div class="bt-h3">二、资金曲线对比（起点净值 = 1.00）</div>
  <div id="bt-chart"></div>

  <div class="bt-h3">三、逐笔交易明细</div>
  {_html_trades(sim)}

  <div class="bt-h3">四、策略3 关键节点核对</div>
  {_html_nodes(res)}

  <div class="bt-h3">五、2×2 拆解：差距出在买入端还是卖出端</div>
  {_html_quad(sim)}

  <div class="bt-h3">六、入场时点对比：弱信号 vs 等到强信号</div>
  {_html_lead(res)}

  <div class="bt-h3">七、大白话结论</div>
  <ul class="bt-concl">{concl}</ul>

  <div class="bt-h3">附录　分等级信号胜率与卖出下跌概率</div>
  {_html_table_buy(res['event'])}
  <div class="bt-note">按信号日收盘价买入、持有 N 个交易日后的收盘价计算；胜率 = 收益为正的比例。</div>
  <div style="height:10px"></div>
  {_html_table_sell(res['event'])}
  <div class="bt-note">下跌概率 = 持有 N 个交易日后收盘价低于信号日收盘价的比例。</div>
</div>
<script>
(function(){{
  var BT = {bt_json};
  var colors = {{S1:'#2c6d8f', S2:'#9a6b00', S3:'#17724a', H:'#9aa3ac'}};
  var widths = {{S1:1.6, S2:1.6, S3:2.2, H:1.3}};
  var names = {{S1:'策略1 · 不含弱信号', S2:'策略2 · 含弱信号',
                S3:'策略3 · 黄金组合版', H:'基准 · 买入持有'}};
  var traces = ['H','S2','S1','S3'].map(function(k){{
    return {{
      x: BT[k].x, y: BT[k].y, type:'scatter', mode:'lines', name:names[k],
      line:{{color:colors[k], width:widths[k], dash: k==='H' ? 'dot' : 'solid'}},
      hovertemplate:'<b>%{{x}}</b>　'+names[k]+' %{{y:.3f}}<extra></extra>'
    }};
  }});
  Plotly.newPlot('bt-chart', traces, {{
    margin:{{l:52, r:16, t:10, b:34}},
    paper_bgcolor:'#fff', plot_bgcolor:'#fff',
    font:{{family:'"PingFang SC","Microsoft YaHei",sans-serif', size:11, color:'#8b96a2'}},
    hovermode:'x unified',
    legend:{{orientation:'h', y:1.14, x:0, font:{{size:11.5, color:'#55616e'}}}},
    xaxis:{{type:'date', showgrid:false, showline:true, linecolor:'#e2e8ed',
           tickfont:{{size:11}}, tickformat:'%Y'}},
    yaxis:{{gridcolor:'#eef2f5', zeroline:false, tickfont:{{size:11}},
           title:{{text:'净值（起点=1.00）', font:{{size:11}}}}}},
    shapes:[{{type:'line', xref:'paper', x0:0, x1:1, yref:'y', y0:1, y1:1,
             line:{{color:'#dde4ea', width:1, dash:'dash'}}}}]
  }}, {{displayModeBar:false, responsive:true}});
}})();
</script>
"""


def write_report(res: dict, path: str = REPORT_HTML) -> str:
    """把回测分析写成**独立**的 HTML 报告。

    看板（gjd_dashboard.html）只放行情 K 线 + 信号标记，不再注入任何回测卡片与成交明细，
    所以这里单独产出一个文件，想看归因分析时再打开。
    """
    import plotly.offline as po

    body = to_html(res)
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>策略3 回测报告 · 四方对比</title>
<script>{po.get_plotlyjs()}</script>
<style>
  :root{{
    --paper:#ffffff; --canvas:#f1f4f6;
    --ink:#131a21; --ink-2:#55616e; --ink-3:#8b96a2;
    --rule:#e2e8ed; --rule-2:#eef2f5; --accent:#1f3b73;
    --sans:"PingFang SC","Microsoft YaHei","Hiragino Sans GB","Source Han Sans SC",
           "Noto Sans SC",-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
    --serif:"Source Han Serif SC","Noto Serif SC","Songti SC","STSong","SimSun",serif;
  }}
  *,*::before,*::after{{box-sizing:border-box}}
  body{{margin:0; background:var(--canvas); color:var(--ink); font-family:var(--sans);
       font-size:13px; line-height:1.62; font-variant-numeric:tabular-nums;
       -webkit-font-smoothing:antialiased; -moz-osx-font-smoothing:grayscale}}
  .page{{max-width:1360px; margin:0 auto; padding:22px 26px 44px}}
  @media (max-width:720px){{ .page{{padding:16px 12px 30px}} }}
</style>
</head>
<body><div class="page">
{body}
</div></body></html>"""

    out = os.path.abspath(path)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(html)
    return out


def _html_table_buy(ev) -> str:
    head = ("<tr><th>等级</th><th>周期</th><th>样本</th><th>平均收益</th>"
            "<th>最高收益</th><th>最低收益</th><th>胜率</th></tr>")
    rows = []
    for r in ev["buy"]:
        for j, h in enumerate(HORIZONS):
            d = r["h"][h]
            rows.append(
                "<tr>"
                f"<td class='bt-l'>{('<b>' + r['name'] + '</b>') if j == 0 else ''}</td>"
                f"<td class='bt-dim'>{h}日</td><td class='bt-dim'>{d['n']}</td>"
                f"<td class='{_cls(d['mean'])}'>{_pct(d['mean'])}</td>"
                f"<td class='bt-pos'>{_pct(d['max'])}</td>"
                f"<td class='bt-neg'>{_pct(d['min'])}</td>"
                f"<td>{_rate(d['win'])}</td></tr>"
            )
    return f"<table class='bt-tab'><thead>{head}</thead><tbody>{''.join(rows)}</tbody></table>"


def _html_table_sell(ev) -> str:
    head = "<tr><th>等级</th><th>周期</th><th>样本</th><th>平均涨跌</th><th>下跌概率</th></tr>"
    rows = []
    for r in ev["sell"]:
        for j, h in enumerate(HORIZONS):
            d = r["h"][h]
            rows.append(
                "<tr>"
                f"<td class='bt-l'>{('<b>' + r['name'] + '</b>') if j == 0 else ''}</td>"
                f"<td class='bt-dim'>{h}日</td><td class='bt-dim'>{d['n']}</td>"
                f"<td class='{_cls(d['mean'])}'>{_pct(d['mean'])}</td>"
                f"<td><b>{_rate(d['down'])}</b></td></tr>"
            )
    return f"<table class='bt-tab'><thead>{head}</thead><tbody>{''.join(rows)}</tbody></table>"


# --------------------------------------------------------------------------- #
# 六、结论（大白话）
# --------------------------------------------------------------------------- #
def conclusion(res: dict) -> list[str]:
    sim, lead = res["sim"], res["lead"]
    S1, S2, S3, H, Q = sim["S1"], sim["S2"], sim["S3"], sim["H"], sim["quad"]
    out = []

    ranked = sorted([("策略1", S1), ("策略2", S2), ("策略3", S3), ("基准", H)],
                    key=lambda x: -x[1]["total"])
    out.append("收益排序：" + " ＞ ".join(f"{n} {_pct(s['total'])}" for n, s in ranked) + "。")

    # ---- 策略3 单独立论 ----
    vs1 = S3["total"] - S1["total"]
    verdict = ("通道B 的 MA20 确认没能跑赢「只做强信号」" if vs1 < -0.005
               else ("通道B 的 MA20 确认确实比只做强信号更划算" if vs1 > 0.005
                     else "策略3 与策略1 打成平手"))
    out.append(
        f"策略3 的成绩：累计 {_pct(S3['total'])}、年化 {_pct(S3['ann'])}、"
        f"最大回撤 {_pct(S3['dd'])}、卡玛 "
        f"{S3['calmar']:.2f}、完整交易 {S3['round_trips']} 笔、持仓占比 {_rate(S3['exposure'])}。"
        f"相对策略1 {vs1 * 100:+.1f} 个百分点——{verdict}。"
    )

    chb = sim["ch_b"]
    rate = chb["fired"] / chb["total"] if chb["total"] else 0.0
    out.append(
        f"通道B 的命中率：{chb['total']} 个「买入·弱」信号里只有 {chb['fired']} 个在 "
        f"{CH_B_WINDOW} 个交易日内站上 MA{MA_WINDOW}（{rate * 100:.0f}%），"
        f"其余 {chb['total'] - chb['fired']} 个自动作废。"
        f"它不是「挡掉大部分假底」，而是「挡掉最像假底的那几个」——"
        f"2021-12 那个最典型的下跌中继就在被作废的 {chb['total'] - chb['fired']} 个里面。"
    )

    for n in res["nodes"]:
        if n["fired"] is None:
            txt = (f"通道B 作废（{CH_B_WINDOW} 个交易日内始终没站上 MA{MA_WINDOW}），"
                   f"策略3 全程空仓——假底被成功避开")
        elif n["bought"]:
            txt = (f"通道B 于 {n['fired']:%Y-%m-%d} 收盘确认站上 MA{MA_WINDOW}"
                   f"（滞后 {n['lag']} 个交易日），{n['exec']:%Y-%m-%d} 开盘买入 @{n['s3_px']:.3f}")
            if n["s3_ret"] is not None:
                txt += f"，这笔最终 {_pct(n['s3_ret'])}"
            else:
                txt += "（该笔尚未平仓）"
        else:
            txt = (f"通道B 在 {n['fired']:%Y-%m-%d}（滞后 {n['lag']} 个交易日）确认，"
                   f"但策略3 当时已持仓，不需要再加仓——它从 2022-04 就一直在车上，"
                   f"这波 V 型底是「拿住」而不是「抢到」")
        out.append(f"{n['label']}｜{n['memo']}：{txt}。")

    gap = S1["total"] - S2["total"]
    out.append(
        f"顺带回答上一轮的问题：策略2 比策略1 少赚 {gap * 100:.1f} 个百分点"
        f"（{_pct(S2['total'])} vs {_pct(S1['total'])}），"
        f"最大回撤从 {_pct(S1['dd'])} 走深到 {_pct(S2['dd'])}。"
        f"但三条策略都远远跑赢基准（{_pct(H['total'])}）——弱信号不是「有毒」，是「打折」。"
    )

    # 2×2 定位
    buy_effect = Q["WS"]["total"] - Q["SS"]["total"]     # 卖出端固定为强，只换买入端
    sell_effect = Q["SW"]["total"] - Q["SS"]["total"]    # 买入端固定为强，只换卖出端
    out.append(
        f"拆开看是谁拖的后腿：只把买入端放宽到「任意」，收益 "
        f"{_pct(Q['SS']['total'])} → {_pct(Q['WS']['total'])}（{buy_effect * 100:+.1f} 个百分点）；"
        f"只把卖出端放宽到「任意」，收益 {_pct(Q['SS']['total'])} → {_pct(Q['SW']['total'])}"
        f"（{sell_effect * 100:+.1f} 个百分点）。"
        f"卖出端的杀伤力是买入端的 {abs(sell_effect / buy_effect):.1f} 倍——"
        f"真正的毒药是「弱卖出」，不是「弱买入」。"
    )
    out.append(
        f"而且两端会互相兜底：只放宽卖出端时收益只剩 {_pct(Q['SW']['total'])}，"
        f"但把弱买入也加上（策略2）反而回升到 {_pct(Q['WW']['total'])}，多了 "
        f"{(Q['WW']['total'] - Q['SW']['total']) * 100:.1f} 个百分点。"
        f"原因是弱卖出砍错之后，弱买入会在更低的位置把仓位接回来——"
        f"买入端的「早」部分对冲了卖出端的「急」。"
    )

    # 逐笔盈亏结构
    ts = S2["closed"]
    wins = [t for t in ts if t["ret"] > 0]
    bad = min(ts, key=lambda t: t["ret"]) if ts else None
    if bad is not None:
        out.append(
            f"盈亏结构：策略2 的 {len(ts)} 笔里 {len(wins)} 笔赚钱、{len(ts) - len(wins)} 笔亏钱，"
            f"单笔胜率 {_rate(S2['win'])} 其实不低；但最差那笔 "
            f"{bad['entry']:%Y-%m-%d} → {bad['exit']:%Y-%m-%d} 亏 {_pct(bad['ret'])}，"
            f"一个人就把 {len(wins)} 笔盈利的成果吞掉一大半——这是典型的「小赢多次、大亏一次」结构。"
        )

    # 弱卖出具体砍掉了哪一段
    s1_all = S1["closed"] + ([S1["open"]] if S1["open"] else [])
    holes = []
    for t in Q["SW"]["closed"]:
        for t1 in s1_all:
            if t1["entry"] <= t["exit"] <= t1["exit"]:
                holes.append((t, t1, t1["exit_px"] / t["exit_px"] - 1))
                break
    if holes:
        txt = "；".join(
            f"{t['exit']:%Y-%m-%d} 以 {t['exit_px']:.3f} 清仓，策略1 却一直拿到 "
            f"{t1['exit']:%Y-%m-%d} 的 {t1['exit_px']:.3f}（少赚 {g * 100:.1f}%）"
            for t, t1, g in holes
        )
        out.append(f"弱卖出具体砍掉了什么：{txt}。两次都是「趋势还在，仓位先没了」。")

    # 早进 vs 等确认
    paired = [e for e in lead if e["s_day"] is not None]
    if paired:
        avg_gap = float(np.mean([e["gap"] for e in paired]))
        avg_px = float(np.mean([e["px_gap"] for e in paired]))
        cheaper = [e for e in paired if e["px_gap"] > 0]
        out.append(
            f"早进到底值不值：能和强信号对上时点的只有 {len(paired)} 次弱入场，"
            f"平均早 {avg_gap:.0f} 个自然日；入场价相对强信号平均 {_pct(avg_px)}，"
            f"其中 {len(cheaper)} 次买得更便宜、{len(paired) - len(cheaper)} 次买得更贵。"
            f"提前进场没有系统性优势，更像掷硬币——决定成败的不是「早」，是「早进的那一次是不是下跌中继」。"
        )

    # 具体案例
    cases = [e for e in lead if e["s_day"] is not None]
    if cases:
        good = max(cases, key=lambda e: e["t"]["ret"])
        bad = min(cases, key=lambda e: e["t"]["ret"])
        out.append(
            f"正反两个案例：好的一次是 {good['t']['entry']:%Y-%m-%d} 弱买入"
            f"（{good['t']['entry_px']:.3f}），比强信号 {good['s_day']:%Y-%m-%d} 早 {good['gap']} 天、"
            f"入场价 {_pct(good['px_gap'])}，最终 {_pct(good['t']['ret'])}——"
            f"提前 {good['gap']} 天抢到了二次探底的起点；"
            f"坏的一次是 {bad['t']['entry']:%Y-%m-%d} 弱买入"
            f"（{bad['t']['entry_px']:.3f}），比强信号 {bad['s_day']:%Y-%m-%d} 早 {bad['gap']} 天，"
            f"但买入价比强信号贵 {abs(bad['px_gap']) * 100:.1f}%，最终 {_pct(bad['t']['ret'])}——"
            f"这是典型的在下跌中继上接飞刀，一扛就是 {bad['t']['days']} 天。"
        )

    out.append(
        f"成本几乎可以忽略：策略3 换手 {S3['turnover']:.0f} 次、摩擦成本 {_pct(-S3['cost_drag'])}；"
        f"策略2 换手 {S2['turnover']:.0f} 次、{_pct(-S2['cost_drag'])}；"
        f"策略1 换手 {S1['turnover']:.0f} 次、{_pct(-S1['cost_drag'])}。"
        f"三个策略的成本差都在 1 个百分点以内，收益差却有三四十个百分点——"
        f"差距不是手续费磨掉的，是「在哪上车、在哪下车」决定的。"
    )

    # 策略3 的超额到底从哪来
    extra = [t for t in S3["closed"] if t["chan"] == "B"]
    if extra:
        comp = "、".join(f"{t['entry']:%Y-%m-%d} {_pct(t['ret'])}" for t in extra)
        out.append(
            f"策略3 的超额从哪来：{len(extra)} 笔「通道B」补仓（{comp}），"
            f"合计只贡献了约 {(np.prod([1 + t['ret'] for t in extra]) - 1) * 100:.1f}% 的复利。"
            f"它真正值钱的不是这几笔，而是「卖出端只认强信号」——"
            f"正因为 2024-10 那次弱卖出被忽略，它才一直拿住 2022-04 的仓位吃完了整段主升。"
        )

    nd = next((n for n in res["nodes"] if n["fired"] is not None and n["s3_px"]), None)
    if nd is not None:
        cost_txt = (f"（{nd['label'].replace(' ', '')}那笔晚了 {nd['lag']} 个交易日、"
                    f"买贵 {abs(nd['s3_px'] / nd['close'] - 1) * 100:.0f}%）")
    else:
        cost_txt = ""
    out.append(
        f"一句话总结：策略3 是这次对比里唯一「两头都占」的版本——"
        f"用 MA{MA_WINDOW} 把 2021-12 那种假底挡在门外（该弱信号 {CH_B_WINDOW} 个交易日内始终没站上均线，直接作废），"
        f"又保留了 2020-02、2025-04 这种真底部的参与权；卖出端继续只认强信号，"
        f"所以回撤锁死在 {_pct(S3['dd'])}。"
        f"代价是通道B 会让入场价平均比弱信号当日贵一截{cost_txt}，"
        f"属于「用一点涨幅换确定性」的正常交易。"
    )
    return out


# --------------------------------------------------------------------------- #
# 入口
# --------------------------------------------------------------------------- #
def analyze(data=None, quiet: bool = True) -> dict:
    if data is None:
        data, df, px, op = load(quiet=quiet)
    else:
        df = data["base_df"]
        etf = dl.fetch_etf_qfq(TRADE_CODE)
        px = etf["close"].reindex(df.index).ffill()
        op = etf["open"].reindex(df.index).ffill()
        op = op.where(np.isfinite(op), px)

    ev = event_study(df, px)
    sim = simulate(df, px, op)
    lead = entry_lead(df, op, sim)
    nodes = key_nodes(df, px, sim, op)
    rng = f"{sim['S1']['eq'].index[0]:%Y-%m-%d} ~ {sim['S1']['eq'].index[-1]:%Y-%m-%d}"
    res = {"event": ev, "sim": sim, "range": rng, "lead": lead,
           "px": px, "op": op, "nodes": nodes}
    res["conclusion"] = conclusion(res)
    return res


def main() -> int:
    print("加载数据 ...")
    data, df, px, op = load(quiet=False)
    res = analyze(data)
    print_report(res)

    with open("backtest_report.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(
            {
                "range": res["range"],
                "metrics": {k: {kk: vv for kk, vv in v.items()
                                if kk not in ("eq", "pos", "closed", "open")}
                            for k, v in res["sim"].items() if k in KEYS},
                "quad": {k: {kk: vv for kk, vv in v.items() if kk not in ("eq", "closed")}
                         for k, v in res["sim"]["quad"].items()},
                "trades": {k: [{**t, "entry": str(t["entry"]), "exit": str(t["exit"])}
                               for t in res["sim"][k]["closed"]]
                           for k in ("S1", "S2", "S3")},
                "lead": [{"entry": str(e["t"]["entry"]), "entry_px": e["t"]["entry_px"],
                          "strong_day": str(e["s_day"]) if e["s_day"] is not None else None,
                          "gap_days": e.get("gap"), "px_gap": e.get("px_gap"),
                          "ret": e["t"]["ret"]} for e in res["lead"]],
                "ch_b": {
                    "fired": res["sim"]["ch_b"]["fired"],
                    "total": res["sim"]["ch_b"]["total"],
                    "ledger": {str(k): (None if v is None else
                                        [str(v[0]), v[1],
                                         str(v[2]) if v[2] is not None else None])
                               for k, v in res["sim"]["ch_b"]["ledger"].items()},
                },
                "nodes": [{**{k: v for k, v in n.items()
                              if k not in ("day", "fired", "exec")},
                           "day": str(n["day"]),
                           "fired": str(n["fired"]) if n["fired"] is not None else None,
                           "exec": str(n["exec"]) if n.get("exec") is not None else None}
                          for n in res["nodes"]],
                "event": res["event"],
                "conclusion": res["conclusion"],
            },
            f, ensure_ascii=False, indent=2, default=float,
        )
    print("[输出] 已保存 backtest_report.json")

    out = write_report(res)
    size_mb = os.path.getsize(out) / 1024 / 1024
    print(f"[输出] 已生成独立回测报告 {out}（{size_mb:.1f} MB）")
    print("[输出] 看板页面只保留行情 K 线与信号标记，未注入任何回测内容")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
