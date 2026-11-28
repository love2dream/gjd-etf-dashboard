# -*- coding: utf-8 -*-
"""
策略3（黄金组合版）的核心逻辑，供 notifier / backtest / run 共用。

规则（与回测严格一致，无未来函数）：
    通道A  当日盘前出现 买入·强 或 买入·超强 → 当日收盘全仓买入
    通道B  出现 买入·弱 后开启 15 个交易日观察窗（含信号当日），
           窗口内首次 收盘 > MA20 即当日收盘全仓买入，未站上则作废
    卖出   仅 保留卖出·强 / 保留卖出·超强 才清仓

MA20 用 rolling(20) 计算，只含截至当日的历史数据。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config as C

MA_WINDOW = C.S3_MA_WINDOW
CH_B_WINDOW = C.S3_CH_B_WINDOW
START = C.S3_START

STATE_EMOJI = {
    "buy": "🚨", "sell": "🔔", "watch": "⏳", "hold": "📌", "flat": "📌",
}

STATE_TXT = {
    "buy": "买入信号",
    "sell": "卖出信号",
    "watch": "观察窗口期",
    "hold": "持仓持有中",
    "flat": "空仓观望中",
}


# --------------------------------------------------------------------------- #
# 基础
# --------------------------------------------------------------------------- #
def ma20(px: pd.Series, window: int = MA_WINDOW) -> pd.Series:
    return px.rolling(window).mean()


def buy_plan(df: pd.DataFrame, px: pd.Series, op: pd.Series | None = None):
    """构造策略3 的买入计划，返回 (buy_map{成交日:等级}, tag_map, ledger{弱信号日:(确认日,滞后,成交日)})。

    成交时点（与真实下单一致）：
        op 为 None  -> 回放模式，按当日收盘价成交（buy_map 的键 = 信号/确认当日）
        op 给定时   -> 实盘模式：
                       通道A  信号 t 日盘前已知 -> 键 = t（当日开盘成交）
                       通道B  确认日 d 收盘后才知 -> 键 = d 的下一交易日（次日开盘成交）
    """
    idx = px.index
    strong_mask = df["buy_mark"] & (df["buy_grade"] >= 2)
    weak_mask = df["buy_mark"] & (df["buy_grade"] == 1)

    buy_map = {d: int(g) for d, g in zip(df.index[strong_mask], df.loc[strong_mask, "buy_grade"])}
    tag_map = {d: "A" for d in buy_map}

    m = ma20(px)
    above = (px > m) & m.notna()

    ledger, fired = {}, {}
    for w in df.index[weak_mask]:
        i = idx.get_loc(w)
        hit = None
        for k in range(0, CH_B_WINDOW + 1):
            j = i + k
            if j >= len(idx):
                break
            d = idx[j]
            if bool(above.loc[d]):
                hit = (d, k)
                break
        if hit is None:
            ledger[w] = None
            continue

        conf = hit[0]
        if op is None:
            ex = conf
        else:
            j = idx.get_loc(conf) + 1
            ex = idx[j] if j < len(idx) else None      # 最后一天才确认 -> 没有次日可下单
        ledger[w] = (conf, hit[1], ex)
        if ex is not None and ex not in fired:
            fired[ex] = w

    for d in fired:
        if d not in buy_map:          # 通道A 优先
            buy_map[d] = 1
            tag_map[d] = "B"
    return buy_map, tag_map, ledger


def sell_plan(df: pd.DataFrame) -> dict:
    mask = df["sell_mark"] & df["sell_keep"] & (df["sell_grade"] >= 2)
    return {d: int(g) for d, g in zip(df.index[mask], df.loc[mask, "sell_grade"])}


# --------------------------------------------------------------------------- #
# 仓位回放
# --------------------------------------------------------------------------- #
def _fill(fill: pd.Series | None, px: pd.Series, d) -> float:
    """成交价：给了开盘价就用开盘价（缺失则退回收盘价）。"""
    if fill is not None:
        try:
            v = float(fill.loc[d])
            if np.isfinite(v):
                return v
        except KeyError:
            pass
    return float(px.loc[d])


def replay(df: pd.DataFrame, px: pd.Series, start: str = START,
           op: pd.Series | None = None) -> dict:
    buy_map, tag_map, ledger = buy_plan(df, px, op)
    sell_map = sell_plan(df)
    start_ts = pd.Timestamp(start)

    holding, entry, events = False, None, []
    for d in px.index:
        if d < start_ts:
            continue
        if holding:
            if d in sell_map:
                ex_px = _fill(op, px, d)
                events.append({"date": d, "action": "sell", "px": ex_px,
                               "grade": sell_map[d], "chan": None,
                               "entry": entry["date"], "entry_px": entry["px"],
                               "ret": ex_px / entry["px"] - 1})
                holding, entry = False, None
        else:
            g = buy_map.get(d)
            if g is not None:
                holding = True
                entry = {"date": d, "px": _fill(op, px, d), "grade": g,
                         "chan": tag_map.get(d)}
                events.append({"date": d, "action": "buy", "px": entry["px"],
                               "grade": g, "chan": tag_map.get(d)})

    return {
        "buy_map": buy_map, "tag_map": tag_map, "ledger": ledger, "sell_map": sell_map,
        "holding": holding, "entry": entry, "events": events,
        "ma": ma20(px),
    }


# --------------------------------------------------------------------------- #
# 最新状态
# --------------------------------------------------------------------------- #
def _pending_window(plan: dict, idx: pd.Index, last: pd.Timestamp):
    """当前是否处在某个弱信号的观察窗口内（且尚未确认）。"""
    best = None
    for w, hit in plan["ledger"].items():
        if hit is None or hit[0] <= last:      # 已确认（或早已作废）就不算窗口
            continue
        k = idx.get_loc(last) - idx.get_loc(w)
        if 0 <= k <= CH_B_WINDOW and (best is None or w > best[0]):
            best = (w, k)
    return best


def _confirmed_today(plan: dict, last: pd.Timestamp):
    """最新交易日收盘才确认、要到次日开盘才能下单的弱信号（实盘模式）。"""
    for w, hit in plan["ledger"].items():
        if hit is not None and hit[0] == last and hit[2] is not None:
            return w, hit
    return None


def status(df: pd.DataFrame, px: pd.Series, flow: pd.DataFrame | None = None,
           start: str = START, op: pd.Series | None = None) -> dict:
    """策略3 在最新交易日盘后的状态，供横幅与推送共用。

    op 给定时按真实下单时点计成交价（A/卖出用当日开盘、通道B 用次日开盘）。
    """
    plan = replay(df, px, start, op)
    idx = px.index
    last = idx[-1]
    m = plan["ma"]

    close = float(px.loc[last])
    ma_val = float(m.loc[last]) if np.isfinite(m.loc[last]) else float("nan")
    above = bool(np.isfinite(ma_val) and close > ma_val)

    # 昨日（T−1）资金流：份额 T+1 披露，所以最新可知的是前一交易日的净额
    amt, amt_day = float("nan"), None
    if flow is not None and len(flow):
        series = (flow.sum(axis=1) / 1e8).reindex(idx)
        for d in reversed(idx[:-1]):
            if np.isfinite(series.loc[d]):
                amt, amt_day = float(series.loc[d]), d
                break

    today_events = [e for e in plan["events"] if e["date"] == last]
    buy_ev = next((e for e in today_events if e["action"] == "buy"), None)
    sell_ev = next((e for e in today_events if e["action"] == "sell"), None)

    pos = None
    if plan["holding"] and plan["entry"] is not None:
        e = plan["entry"]
        pos = {
            "entry": e["date"], "px": e["px"], "grade": e["grade"], "chan": e["chan"],
            "ret": close / e["px"] - 1, "days": (last - e["date"]).days,
        }

    if buy_ev is not None:
        state, grade, chan, win, pending = "buy", buy_ev["grade"], buy_ev["chan"], None, False
    elif sell_ev is not None:
        state, grade, chan, win, pending = "sell", sell_ev["grade"], None, None, False
    else:
        grade, chan, pending = None, None, False
        pend = None if plan["holding"] else _pending_window(plan, idx, last)
        conf = None if plan["holding"] else _confirmed_today(plan, last)
        if pend is not None:
            state, win = "watch", {"sig_day": pend[0], "day": pend[1] + 1, "total": CH_B_WINDOW}
        elif conf is not None:
            # 今日收盘才确认 -> 明日开盘下单，属于「已触发、待执行」
            state, win, grade, chan, pending = "buy", None, 1, "B", True
        elif plan["holding"]:
            state, win = "hold", None
        else:
            state, win = "flat", None

    return {
        "date": last, "state": state, "state_txt": STATE_TXT[state],
        "emoji": STATE_EMOJI[state],
        "close": close, "ma20": ma_val, "above": above,
        "amt": amt, "amt_day": amt_day,
        "grade": grade, "chan": chan, "win": win, "pending": pending,
        "position": pos,
        "trade_name": C.S3_TRADE_NAME,
        "advice": advice_of(state, grade, chan, pos, above, close, ma_val, pending),
    }


def advice_of(state: str, grade, chan, pos, above: bool, close: float, ma_val: float,
              pending: bool = False) -> str:
    if state == "buy":
        if chan == "A":
            return (f"通道A 强信号盘前即可算出：按纪律当日开盘全仓买入。"
                    f"止损参考 MA20（{ma_val:.3f}），跌破再谈减仓。")
        if pending:
            return (f"弱信号已获 MA20 确认（收盘 {close:.3f} > MA20 {ma_val:.3f}）："
                    f"按次日开盘价建仓，不要追高开。")
        return (f"通道B 已确认并按开盘价成交（收盘 {close:.3f}）：仓位按计划执行，"
                f"止损参考 MA20（{ma_val:.3f}）。")
    if state == "sell":
        return "保留卖出·强信号盘前即可算出：按纪律当日开盘清仓，不要恋战。"
    if state == "watch":
        return (f"弱买入已出现但未获确认，暂不建仓；等收盘站上 MA20（{ma_val:.3f}）再动手，"
                f"窗口到期未站上则自动作废。")
    if state == "hold":
        return (f"持仓中，无需操作。以 MA20（{ma_val:.3f}）为回撤参考，"
                f"只有出现保留卖出·强/超强才清仓。")
    return "空仓观望，等待下一个买入信号。"


# --------------------------------------------------------------------------- #
# 横幅文案（网页顶部大横幅 + 推送标题共用）
# --------------------------------------------------------------------------- #
def banner_text(st: dict) -> tuple[str, str]:
    """返回 (主标题, 副标题)。"""
    amt = st["amt"]
    amt_txt = (f"昨日宽基ETF净流入 {amt:+.1f} 亿元" if np.isfinite(amt) else "昨日资金流数据暂缺")

    if st["state"] == "buy":
        if st["chan"] == "A":
            ch = "通道A · 强信号 · 当日开盘买入"
        elif st.get("pending"):
            ch = "通道B · 弱信号+MA20 确认 · 次日开盘买入"
        else:
            ch = "通道B · 弱信号+MA20 · 开盘已成交"
        title = f"今日触发【策略3】买入信号！{amt_txt}，请留意建仓时机"
        sub = (f"{st['date']:%Y-%m-%d}　{ch}　{st['trade_name']} 收盘 {st['close']:.3f}，"
               f"MA20 {st['ma20']:.3f}（{'已站上' if st['above'] else '仍在下方'}）")
        return title, sub
    if st["state"] == "sell":
        g_txt = {2: "强", 3: "超强"}.get(st["grade"], "")
        title = "今日触发【策略3】强力卖出信号！建议按纪律止盈离场"
        sub = (f"{st['date']:%Y-%m-%d}　保留卖出·{g_txt}信号　"
               f"{st['trade_name']} 收盘 {st['close']:.3f}，MA20 {st['ma20']:.3f}　{amt_txt}")
        return title, sub
    if st["state"] == "watch":
        w = st["win"]
        title = (f"策略3 观察窗口期（第 {w['day']}/{w['total']} 天）：已出现弱买入，"
                 f"当前收盘 {st['close']:.3f}，等待站上 MA20（{st['ma20']:.3f}）")
        sub = (f"弱信号日 {w['sig_day']:%Y-%m-%d}　{amt_txt}　"
               f"窗口内首次收盘站上 MA20 即转为买入，到期未站上则作废")
        return title, sub
    if st["state"] == "hold":
        p = st["position"]
        word = "浮盈" if p["ret"] > 0 else "浮亏"
        title = (f"当前状态：持仓持有中（入场日期 {p['entry']:%Y-%m-%d}，"
                 f"当前{word} {p['ret'] * 100:+.2f}%）")
        sub = (f"{st['date']:%Y-%m-%d}　{st['trade_name']} 收盘 {st['close']:.3f}，"
               f"MA20 {st['ma20']:.3f}（{'已站上' if st['above'] else '仍在下方'}）　"
               f"持有 {p['days']} 天　{amt_txt}")
        return title, sub
    title = "当前状态：空仓观望中"
    sub = (f"{st['date']:%Y-%m-%d}　{st['trade_name']} 收盘 {st['close']:.3f}，"
           f"MA20 {st['ma20']:.3f}（{'已站上' if st['above'] else '仍在下方'}）　{amt_txt}")
    return title, sub
