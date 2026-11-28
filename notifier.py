# -*- coding: utf-8 -*-
"""
微信推送模块：每日早报 + 三大标的强信号覆盖（PushPlus / Server酱）。

设计要点：
  1) **每日心跳**：只要配置了 token，每次运行都发一条，不管当天有没有信号。
     这样每天 09:05 收到消息就说明云端定时任务还活着。
  2) **三标的全覆盖**：上证指数 / 沪深300 / 科创50 逐一扫描最新交易日的
     强、超强信号（买入·强/超强、保留卖出·强/超强），命中就写进标题。
  3) **正文固定盘面快照**：三大标的的收盘、涨跌幅、MA20 位置、最新信号状态，
     一眼看完整个宽基温度。

口径：背离口径 · 滚动5D · 双侧 2.5%（与看板默认一致，见 signals.py）。

用法：
    python notifier.py --preview     # 只在终端打印消息，不发
    python notifier.py --test        # 发一条【测试消息】验证通道与排版
    python notifier.py               # 独立跑一次：抓数 → 早报 → 发送
    python notifier.py --force       # 忽略当日去重，强制再发一条
    python run.py                    # 正常流程里自动调用（每次运行都推）

配置（环境变量优先，方便 GitHub Actions）：
    PUSHPLUS_TOKEN     PushPlus 的 token（https://www.pushplus.plus）
    SERVERCHAN_KEY     Server酱 SendKey（https://sct.ftqq.com）

两个都配时优先 PushPlus；都没配则只打印到终端，不报错。
同一交易日的同一份内容只推送一次（记录在 cache/last_push.json），
避免同一天重复运行刷屏；强信号升级为另一份内容时会再推一条。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime

import numpy as np
import pandas as pd

import config as C
import signals as sg
import strategy3 as s3

PUSHPLUS_API = "https://www.pushplus.plus/send"
SERVERCHAN_API = "https://sctapi.ftqq.com/{key}.send"

GRADE_TXT = {1: "弱", 2: "强", 3: "超强"}
SIG_EMOJI = {"buy": "🟢", "sell": "🔴", "cancel": "⚪"}


# --------------------------------------------------------------------------- #
# 数据
# --------------------------------------------------------------------------- #
def load_inputs(refresh: bool = False, quiet: bool = True) -> dict:
    """抓数 → 三大指数信号 df、510300 开盘/收盘价、ETF 资金流。"""
    import pipeline
    import data_loader as dl

    data = pipeline.load_all(refresh=refresh, quiet=quiet)
    df = data["base_df"]
    etf = dl.fetch_etf_qfq(C.S3_TRADE_CODE, refresh=refresh)
    px = etf["close"].reindex(df.index).ffill()
    op = etf["open"].reindex(df.index).ffill()
    op = op.where(op.notna(), px)
    return {"data": data, "df": df, "px": px, "op": op, "flow": data["flow"]}


def compute_status(inputs: dict) -> dict:
    return s3.status(inputs["df"], inputs["px"], inputs["flow"], op=inputs.get("op"))


# --------------------------------------------------------------------------- #
# 三大标的快照
# --------------------------------------------------------------------------- #
def _sig_of(row) -> dict | None:
    """当日的信号（买入 / 保留卖出 / 取消卖出），无信号返回 None。"""
    if bool(row["buy_raw"]):
        return {"kind": "buy", "grade": int(row["buy_grade"]), "cnt": int(row["buy_cnt"])}
    if bool(row["sell_raw"]):
        kind = "sell" if bool(row["sell_keep"]) else "cancel"
        return {"kind": kind, "grade": int(row["sell_grade"]), "cnt": int(row["sell_cnt"])}
    return None


def _last_signal(df: pd.DataFrame) -> dict | None:
    """最近一次（不含最新交易日）的信号，用于「今日无信号」时的补充说明。"""
    buy = df["buy_raw"].values
    sell = df["sell_raw"].values
    keep = df["sell_keep"].values
    b_grade = df["buy_grade"].values
    s_grade = df["sell_grade"].values
    n = len(df)
    for i in range(n - 2, -1, -1):          # 从倒数第二个往前找
        if buy[i]:
            return {"date": df.index[i], "kind": "buy",
                    "grade": int(b_grade[i]), "ago": n - 1 - i}
        if sell[i]:
            return {"date": df.index[i], "kind": "sell" if keep[i] else "cancel",
                    "grade": int(s_grade[i]), "ago": n - 1 - i}
    return None


def collect(data: dict) -> list[dict]:
    """按背离口径 · 滚动5D 2.5% 汇总三大标的最新交易日状态。"""
    indices, flow = data["indices"], data["flow"]
    shares, nav = data["shares"], data["nav"]

    out = []
    for code, name in C.INDEX_CODES.items():
        if code not in indices:
            continue
        df = sg.build_indicator(indices[code], flow, shares, nav)
        d = df.index[-1]
        r = df.iloc[-1]
        close = float(r["close"])
        ret = float(r["ret"]) if pd.notna(r["ret"]) else float("nan")
        ma20 = float(df["close"].rolling(C.S3_MA_WINDOW).mean().iloc[-1])
        etf_code, etf_name = C.TARGET_ETF.get(code, ("—", "—"))

        sig = _sig_of(r)
        q = float(r["q_high"]) if (sig and sig["kind"] == "buy") else float(r["q_low"])
        out.append({
            "code": code, "name": name, "etf_code": etf_code, "etf_name": etf_name,
            "date": d, "close": close, "ret": ret,
            "ma20": ma20, "above": close > ma20,
            "div": float(r["divergence"]), "q": q,
            "amt": float(r["flow_amt"]),
            "sig": sig, "last": _last_signal(df),
        })
    return out


def _label(sig: dict | None) -> str:
    if not sig:
        return "无"
    prefix = {"buy": "买入", "sell": "保留卖出", "cancel": "取消卖出"}[sig["kind"]]
    return f"{prefix}·{GRADE_TXT.get(sig['grade'], '—')}"


def _is_strong(sig: dict | None) -> bool:
    """只有「买入·强/超强」与「保留卖出·强/超强」算强信号，取消卖出不算。"""
    return bool(sig) and sig["kind"] in ("buy", "sell") and sig["grade"] >= 2


# --------------------------------------------------------------------------- #
# 消息排版
# --------------------------------------------------------------------------- #
def _pct(v: float, digits: int = 2) -> str:
    return "—" if not np.isfinite(v) else f"{v * 100:+.{digits}f}%"


def _num(v: float, digits: int = 2) -> str:
    return "—" if not np.isfinite(v) else f"{v:.{digits}f}"


def _title(snaps: list[dict], st: dict | None, test: bool) -> str:
    date = snaps[0]["date"] if snaps else datetime.now()
    strong = [s for s in snaps if _is_strong(s["sig"])]

    if strong:
        parts = [f"{s['name']} {_label(s['sig'])}" for s in strong[:2]]
        head = "、".join(parts)
        if len(strong) > 2:
            head += f" 等 {len(strong)} 个标的"
        title = f"【强信号触发】{head} | {date:%Y-%m-%d}"
    else:
        pos = "持仓观察" if (st and st.get("position")) else "空仓待机"
        title = f"【GJD每日早报】无强信号·{pos} | {date:%Y-%m-%d}"

    return ("【测试】" + title) if test else title


def format_report(snaps: list[dict], st: dict | None = None,
                  test: bool = False) -> tuple[str, str]:
    """返回 (标题, Markdown 正文)。"""
    title = _title(snaps, st, test)
    date = snaps[0]["date"] if snaps else datetime.now()
    strong = [s for s in snaps if _is_strong(s["sig"])]

    L: list[str] = []

    # ---------------- 测试标记 ----------------
    if test:
        L += ["> 🧪 **这是一条测试消息**，用于验证推送通道与排版，不代表真实信号。", ""]

    # ---------------- 强信号置顶 ----------------
    if strong:
        L.append(f"### 🚨 强信号触发（{len(strong)} 个标的）")
        L.append("")
        for s in strong:
            sig = s["sig"]
            L.append(f"**{SIG_EMOJI[sig['kind']]} {s['name']}　{_label(sig)}**"
                     f"（近 5 日同向 {sig['cnt']} 次）")
            L.append("")
            L.append(f"- 收盘 **{s['close']:.2f}**　涨跌幅 **{_pct(s['ret'])}**")
            L.append(f"- 背离度 **{_pct(s['div'])}**（阈值 {_pct(s['q'])}）")
            L.append(f"- 对应 ETF：`{s['etf_code']}` {s['etf_name']}")
            L.append("")
        L.append("---")
        L.append("")
    else:
        L += ["### 🌤 今日无强信号", "",
              "三大标的均未触发「买入·强/超强」或「保留卖出·强/超强」，按既有仓位观察即可。",
              "", "---", ""]

    # ---------------- 三大标的快照 ----------------
    L += ["### 📊 三大标的盘面快照", "",
          "| 标的 | 收盘 | 涨跌幅 | MA20 | 今日信号 |",
          "| :--- | ---: | ---: | :--- | :--- |"]
    for s in snaps:
        ma = f"{_num(s['ma20'])} {'站上' if s['above'] else '跌破'}"
        sig_txt = _label(s["sig"])
        if not s["sig"] and s["last"]:
            la = s["last"]
            sig_txt = (f"无（最近 {la['date']:%m-%d} {_label(la)}"
                       f"，{la['ago']} 个交易日前）")
        L.append(f"| **{s['name']}** | {s['close']:.2f} | {_pct(s['ret'])} | {ma} | {sig_txt} |")

    # ---------------- 资金面 / 仓位 ----------------
    L.append("")
    amt = snaps[0]["amt"] if snaps else float("nan")
    if np.isfinite(amt):
        word = "净流入" if amt >= 0 else "净流出"
        L.append(f"**ETF 资金面**　{abs(amt):.1f} 亿元 {word}"
                 f"（{date:%Y-%m-%d}，十大宽基 ETF 合计）")
        L.append("")

    if st:
        p = st.get("position")
        if p:
            word = "浮盈" if p["ret"] > 0 else "浮亏"
            L.append(f"**策略3 模拟仓位**　{p['entry']:%Y-%m-%d} 入场 @ {p['px']:.3f}　"
                     f"{word} **{p['ret'] * 100:+.2f}%**　已持有 {p['days']} 天")
        else:
            L.append("**策略3 模拟仓位**　空仓")

    # ---------------- 今日提示 ----------------
    buys = [s for s in strong if s["sig"]["kind"] == "buy"]
    sells = [s for s in strong if s["sig"]["kind"] == "sell"]
    tips = []
    if buys:
        tips.append("、".join(f"{s['name']}" for s in buys) + " 触发买入强信号 → 按纪律当日开盘建仓/加仓")
    if sells:
        tips.append("、".join(f"{s['name']}" for s in sells) + " 触发保留卖出强信号 → 按纪律当日开盘清仓")
    if not tips:
        tips.append("无强信号，不做额外操作；弱信号需等站上 MA20 确认后才算买点")
    L += ["", f"**今日提示**　{'；'.join(tips)}", ""]

    # ---------------- 脚注 ----------------
    L += ["---", "",
          "> 口径：背离口径 · 滚动 5D · 双侧 2.5%（与看板默认一致）；"
          "资金流与指数涨跌同步 T+1 对齐，无未来函数。",
          "",
          f"<sub>生成时间 {datetime.now():%Y-%m-%d %H:%M:%S}　"
          f"标的 上证指数 / 沪深300 / 科创50　数据源 AKShare</sub>"]

    return title, "\n".join(L)


# --------------------------------------------------------------------------- #
# 发送
# --------------------------------------------------------------------------- #
def _post(url: str, payload: dict) -> tuple[bool, str]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url, data=data,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            txt = r.read().decode("utf-8", "replace")
        try:
            j = json.loads(txt)
        except json.JSONDecodeError:
            return True, txt
        code = j.get("code", 0)
        ok = code in (0, 200, "0", "200")
        return ok, txt
    except urllib.error.URLError as e:
        return False, f"{type(e).__name__}: {e}"
    except Exception as e:                     # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"


def send(title: str, body: str, channel: str | None = None) -> bool:
    """按配置发一条 Markdown 消息，返回是否成功。"""
    token = C.PUSHPLUS_TOKEN or os.getenv("PUSHPLUS_TOKEN", "")
    key = C.SERVERCHAN_KEY or os.getenv("SERVERCHAN_KEY", "")

    order = [channel] if channel else (["pushplus"] if token else []) + (["serverchan"] if key else [])
    if not order:
        print("[推送] 未配置 PUSHPLUS_TOKEN / SERVERCHAN_KEY，跳过发送。")
        print("[推送] 配置方法：本地写 .env，或在 GitHub Secrets 里配同名变量。")
        return False

    for ch in order:
        if ch == "pushplus" and token:
            ok, msg = _post(PUSHPLUS_API, {
                "token": token, "title": title, "content": body,
                "template": "markdown", "channel": "wechat",
            })
        elif ch == "serverchan" and key:
            ok, msg = _post(SERVERCHAN_API.format(key=key), {"title": title, "desp": body})
        else:
            continue
        print(f"[推送] {ch} → {'成功' if ok else '失败'}　{msg[:160]}")
        if ok:
            return True
    return False


# --------------------------------------------------------------------------- #
# 去重
# --------------------------------------------------------------------------- #
def _dedupe_path() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, C.PUSH_DEDUPE_FILE)


def _load_seen() -> list:
    path = _dedupe_path()
    if not os.path.exists(path):
        return []
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:                          # noqa: BLE001
        return []


def already_pushed(key: str) -> bool:
    return key in _load_seen()


def mark_pushed(key: str) -> None:
    path = _dedupe_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    seen = (_load_seen() + [key])[-60:]
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(seen, f, ensure_ascii=False, indent=2)


def _dedupe_key(snaps: list[dict], test: bool) -> str:
    """按「运行日」去重（不是数据日）。

    这点很关键：周一 09:05 运行时，最新交易日还是上周五，如果按数据日去重，
    周一就会被判成「已推送」而静默跳过——心跳的意义就没了。
    同一天重复运行只发一条；同一天若从「无强信号」升级为「有强信号」，key 变了会再发一条。
    """
    if test:
        return f"TEST|{datetime.now():%Y-%m-%d %H:%M}"
    today = f"{datetime.now():%Y-%m-%d}"
    strong = sorted(f"{s['code']}:{s['sig']['kind']}:{s['sig']['grade']}"
                    for s in snaps if _is_strong(s["sig"]))
    return f"{today}|" + ("STRONG|" + ",".join(strong) if strong else "HB")


# --------------------------------------------------------------------------- #
# 对外主入口
# --------------------------------------------------------------------------- #
def notify_daily(data: dict, st: dict | None = None, test: bool = False,
                 force: bool = False, quiet: bool = False) -> str:
    """每日早报：无论有没有信号都发一条。

    data 需包含 indices / flow / shares / nav（run.py 与 load_inputs 都有）。
    返回 "sent" / "skip" / "fail"。
    """
    snaps = collect(data)
    if not snaps:
        print("[推送] 无可用标的快照，跳过。")
        return "skip"

    key = _dedupe_key(snaps, test)
    if not force and not test and already_pushed(key):
        if not quiet:
            print(f"[推送] 该内容今日已推送过（{key}），跳过。如需重发用 --force。")
        return "skip"

    title, body = format_report(snaps, st, test=test)
    if not quiet:
        print(f"[推送] 准备发送：{title}")
    ok = send(title, body)
    if ok and not test:
        mark_pushed(key)
    return "sent" if ok else "fail"


def _print_preview(snaps: list[dict], st: dict | None, test: bool) -> None:
    title, body = format_report(snaps, st, test=test)
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)
    print(body)
    print("=" * 78 + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="GJD 每日早报微信推送")
    ap.add_argument("--test", action="store_true", help="发送一条【测试消息】验证通道")
    ap.add_argument("--refresh", action="store_true", help="忽略缓存全量重抓")
    ap.add_argument("--preview", action="store_true", help="只在终端打印消息，不发送")
    ap.add_argument("--force", action="store_true", help="忽略当日去重记录，强制发送")
    args = ap.parse_args()

    print("[推送] 加载数据 ...")
    inputs = load_inputs(refresh=args.refresh, quiet=not args.test)
    st = compute_status(inputs)
    snaps = collect(inputs["data"])

    print(f"[推送] 最新交易日 {snaps[0]['date']:%Y-%m-%d}　"
          f"强信号 {sum(1 for s in snaps if _is_strong(s['sig']))} 个")
    for s in snaps:
        print(f"       {s['name']:<8} {s['close']:>9.2f} {_pct(s['ret']):>8}　"
              f"MA20 {'站上' if s['above'] else '跌破'}　今日 {_label(s['sig'])}")

    if args.preview:
        _print_preview(snaps, st, args.test)
        return 0

    if args.test:
        status = notify_daily(inputs["data"], st, test=True, force=True)
        _print_preview(snaps, st, test=True)
        print("[推送] 测试消息" + ("发送成功，请查看手机微信。" if status == "sent"
                                   else "发送失败，请检查 token。"))
        return 0 if status == "sent" else 1

    status = notify_daily(inputs["data"], st, force=args.force)
    if status == "fail":
        print("[推送] 发送失败，请检查 token / 网络。")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
