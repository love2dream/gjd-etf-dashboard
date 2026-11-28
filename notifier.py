# -*- coding: utf-8 -*-
"""
微信推送模块：策略3 信号 → 手机微信（PushPlus / Server酱）。

用法：
    python notifier.py --test        # 立刻发一条【测试消息】，附带当前真实数据
    python notifier.py               # 独立跑一次：抓数 → 判定 → 有信号就推
    python run.py                    # 正常流程里会自动调用（有信号才推）

配置（config.py 或环境变量，环境变量优先，方便 GitHub Actions）：
    PUSHPLUS_TOKEN     PushPlus 的 token（https://www.pushplus.plus）
    SERVERCHAN_KEY     Server酱 SendKey（https://sct.ftqq.com）

两个都配时优先 PushPlus；都没配则只打印到终端，不报错。
同一交易日同一事件只会推送一次（记录在 cache/last_push.json），避免重复刷屏。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime

import numpy as np
import pandas as pd

import config as C
import strategy3 as s3

PUSHPLUS_API = "https://www.pushplus.plus/send"
SERVERCHAN_API = "https://sctapi.ftqq.com/{key}.send"

TRIGGER_STATES = ("buy", "sell", "watch")


# --------------------------------------------------------------------------- #
# 数据
# --------------------------------------------------------------------------- #
def load_inputs(refresh: bool = False, quiet: bool = True) -> dict:
    """抓数 → 上证指数信号 df、510300 开盘/收盘价、ETF 资金流。"""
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
# 消息排版
# --------------------------------------------------------------------------- #
def _amt_txt(amt: float, day) -> str:
    if not np.isfinite(amt):
        return "—"
    when = f"（{day:%Y-%m-%d}）" if day is not None else ""
    sign = "净流入" if amt >= 0 else "净流出"
    return f"**{abs(amt):.1f} 亿元** {sign}{when}"


def format_markdown(st: dict, test: bool = False) -> tuple[str, str]:
    """返回 (标题, Markdown 正文)。"""
    title_main, _ = s3.banner_text(st)
    emoji = st.get("emoji") or "📌"
    tag = "【测试消息】" if test else ""
    title = f"{tag}{emoji} GJD 策略3 · {st['state_txt']} · {st['date']:%m-%d}"

    chan = "—"
    if st["state"] == "buy":
        chan = "通道A（强/超强信号直接买）" if st["chan"] == "A" else "通道B（弱信号 + 站上 MA20 确认）"
    elif st["state"] == "watch":
        chan = "通道B（弱信号已出现，等待 MA20 确认）"
    elif st["state"] == "sell":
        chan = "卖出通道（保留卖出·强/超强）"

    grade = {1: "弱", 2: "强", 3: "超强"}.get(st["grade"], "—")
    if st["state"] == "watch" and st["win"]:
        grade = f"弱（观察第 {st['win']['day']}/{st['win']['total']} 天）"

    ma_cmp = "✅ 收盘在 MA20 之上" if st["above"] else "❌ 收盘在 MA20 之下"
    p = st["position"]
    if p:
        word = "浮盈" if p["ret"] > 0 else "浮亏"
        pos_txt = (f"持有中　入场 {p['entry']:%Y-%m-%d} @ {p['px']:.3f}　"
                   f"{word} **{p['ret'] * 100:+.2f}%**　已持有 {p['days']} 天")
    else:
        pos_txt = "空仓"

    body = "\n".join([
        f"### {emoji} {title_main}",
        "",
        "---",
        "",
        f"| 项目 | 内容 |",
        f"| :--- | :--- |",
        f"| **触发动作** | {st['state_txt']} |",
        f"| **触发通道** | {chan} |",
        f"| **信号等级** | {grade} |",
        f"| **交易日** | {st['date']:%Y-%m-%d} |",
        f"| **昨日 ETF 资金** | {_amt_txt(st['amt'], st['amt_day'])} |",
        f"| **{st['trade_name']}** | 收盘 **{st['close']:.3f}** / MA20 **{st['ma20']:.3f}** |",
        f"| **均线位置** | {ma_cmp} |",
        f"| **策略模拟仓位** | {pos_txt} |",
        "",
        "---",
        "",
        f"**操作建议**：{st['advice']}",
        "",
        f"> 策略3 规则：强/超强信号当日买；弱信号需 15 个交易日内站上 MA20 才买；"
        f"只有「保留卖出·强/超强」才清仓。取消卖出（灰叉）忽略。",
        "",
        f"<sub>生成时间 {datetime.now():%Y-%m-%d %H:%M:%S}　标的 {st['trade_name']}　"
        f"数据源 AKShare</sub>",
    ])
    return title, body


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
        print("[推送] 配置方法：在 config.py 填 token，或设置同名环境变量。")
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


def already_pushed(key: str) -> bool:
    path = _dedupe_path()
    if not os.path.exists(path):
        return False
    try:
        with open(path, encoding="utf-8") as f:
            seen = json.load(f)
    except Exception:                          # noqa: BLE001
        return False
    return key in seen


def mark_pushed(key: str) -> None:
    path = _dedupe_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    seen = []
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                seen = json.load(f)
        except Exception:                      # noqa: BLE001
            seen = []
    seen = (seen + [key])[-60:]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(seen, f, ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------- #
# 对外主入口
# --------------------------------------------------------------------------- #
def notify_if_triggered(st: dict, test: bool = False, force: bool = False,
                        quiet: bool = False) -> bool:
    """有触发才推送；返回是否真的发出去了。

    「观察窗口期」只在**首次进入**那天推送（第 1/15 天），窗口内的后续交易日不重复刷屏；
    真正突破 MA20 时会转为「买入信号」，那时再推一次。
    """
    if not test and st["state"] not in TRIGGER_STATES:
        if not quiet:
            print(f"[推送] 最新状态「{st['state_txt']}」，无新信号，不推送。")
        return False

    if not test and st["state"] == "watch" and st["win"] and st["win"]["day"] > 1:
        if not quiet:
            print(f"[推送] 仍在观察窗口内（第 {st['win']['day']}/{st['win']['total']} 天），"
                  f"非首次进入，不重复推送。")
        return False

    if test:
        key = f"TEST|{datetime.now():%Y-%m-%d %H:%M}"
    elif st["state"] == "watch" and st["win"]:
        key = f"{st['win']['sig_day']:%Y-%m-%d}|watch"
    else:
        key = f"{st['date']:%Y-%m-%d}|{st['state']}|{st['grade']}|{st['chan']}"

    if not force and not test and already_pushed(key):
        if not quiet:
            print(f"[推送] 该事件今日已推送过（{key}），跳过。")
        return False

    title, body = format_markdown(st, test=test)
    if not quiet:
        print(f"[推送] 准备发送：{title}")
    ok = send(title, body)
    if ok and not test:
        mark_pushed(key)
    return ok


def _print_preview(st: dict, test: bool) -> None:
    title, body = format_markdown(st, test=test)
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)
    print(body)
    print("=" * 78 + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="GJD 策略3 微信推送")
    ap.add_argument("--test", action="store_true", help="发送一条【测试消息】验证通道")
    ap.add_argument("--refresh", action="store_true", help="忽略缓存全量重抓")
    ap.add_argument("--preview", action="store_true", help="只在终端打印消息，不发送")
    ap.add_argument("--force", action="store_true", help="忽略当日去重记录，强制发送")
    args = ap.parse_args()

    print("[推送] 加载数据 ...")
    inputs = load_inputs(refresh=args.refresh, quiet=not args.test)
    st = compute_status(inputs)

    print(f"[推送] 最新交易日 {st['date']:%Y-%m-%d}　状态 {st['state_txt']}　"
          f"收盘 {st['close']:.3f} / MA20 {st['ma20']:.3f}")

    if args.preview:
        _print_preview(st, args.test)
        return 0

    if args.test:
        # 测试消息：把当前状态包装成一条「买入警报演练」
        demo = dict(st)
        demo.update({
            "state": "buy", "state_txt": s3.STATE_TXT["buy"],
            "emoji": s3.STATE_EMOJI["buy"],
            "grade": 2, "chan": "A", "win": None, "position": None,
        })
        demo["advice"] = ("【演练】这只是测试消息，不代表真实信号。若真收到此消息，"
                          "说明推送通道正常，可以按纪律当日收盘建仓。")
        title, body = format_markdown(demo, test=True)
        print("\n" + "=" * 78)
        print(title)
        print("=" * 78)
        print(body)
        print("=" * 78 + "\n")
        ok = send(title, body)
        print("[推送] 测试消息" + ("发送成功，请查看手机微信。" if ok else "发送失败，请检查 token。"))
        return 0 if ok else 1

    sent = notify_if_triggered(st, force=args.force)
    return 0 if (sent or st["state"] not in TRIGGER_STATES) else 1


if __name__ == "__main__":
    sys.exit(main())
