# -*- coding: utf-8 -*-
"""
入口：抓数 -> 计算 -> 策略3 判定 -> 渲染交互看板 -> 微信每日早报 -> 打开浏览器。

用法：
    python run.py              # 增量缓存，首次约 3~6 分钟
    python run.py --refresh    # 忽略缓存全量重抓
    python run.py --no-open    # 只生成 HTML 不打开浏览器
    python run.py --no-push    # 不发送微信推送
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import webbrowser

import pandas as pd

import config as C
import dashboard
import data_loader as dl
import notifier
import signals as sg
import strategy3 as s3


def _coverage(long_df: pd.DataFrame) -> pd.DataFrame:
    """每个 ETF 的份额覆盖情况，便于确认"上市较晚"的缺失没有被砍掉。"""
    if long_df is None or long_df.empty:
        return pd.DataFrame()
    g = long_df.groupby("code")["date"].agg(["min", "max", "count"])
    g.index.name = "代码"
    g.columns = ["份额起始", "份额截止", "样本数"]
    g["简称"] = [C.ETF_POOL.get(c, ("?", ""))[0] for c in g.index]
    return g[["简称", "份额起始", "份额截止", "样本数"]]


def main() -> int:
    ap = argparse.ArgumentParser(description="GJD 宽基 ETF 资金流背离指标")
    ap.add_argument("--refresh", action="store_true", help="忽略本地缓存，全量重抓")
    ap.add_argument("--no-open", action="store_true", help="不自动打开浏览器")
    ap.add_argument("--no-push", action="store_true", help="不发送微信推送")
    args = ap.parse_args()

    print("=" * 78)
    print("国家队（GJD）宽基 ETF 资金流背离指标 · 交互看板")
    print("=" * 78)

    # ---------------- 1. 数据 ----------------
    indices = {}
    for code, name in C.INDEX_CODES.items():
        indices[code] = dl.fetch_index(refresh=args.refresh, code=code)
        print(f"[数据] {name} {indices[code].index.min():%Y-%m-%d} ~ "
              f"{indices[code].index.max():%Y-%m-%d}，共 {len(indices[code])} 个交易日")

    days = indices[C.INDEX_CODE].index

    sse = dl.fetch_shares_sse(days, refresh=args.refresh)
    szse = dl.fetch_shares_szse(days, refresh=args.refresh)
    shares_long = pd.concat([sse, szse], ignore_index=True) if len(sse) or len(szse) else pd.DataFrame(
        columns=["date", "code", "shares"]
    )

    nav_long = dl.fetch_nav(days, refresh=args.refresh)

    have_nav = set() if nav_long.empty else set(nav_long["code"].unique())
    need_close = [c for c in C.ETF_POOL if c not in have_nav]
    close_long = (
        dl.fetch_close_fallback(need_close, days, refresh=args.refresh)
        if need_close
        else pd.DataFrame(columns=["date", "code", "close"])
    )

    cov = _coverage(shares_long)
    if not cov.empty:
        print("\n[数据] ETF 份额覆盖：")
        print(cov.to_string())

    # ---------------- 2. 计算 ----------------
    print("\n[计算] 资金流 / T+1 对齐 / 滚动分位背离 ...")
    shares, nav = sg.build_panels(indices[C.INDEX_CODE], shares_long, nav_long, close_long)
    flow = sg.compute_flow(shares, nav)

    # 控制台摘要（默认组合：背离口径 · 滚动5D 2.5% · 上证指数）
    df = sg.build_indicator(indices[C.INDEX_CODE], flow, shares, nav)
    stats = sg.summarize(df)
    print("\n[结果] " + "　".join(f"{k} {v}" for k, v in stats.items()))

    # 看板所需的全部组合
    print("[计算] 生成 口径 × 周期 × 标的 信号矩阵 ...")
    payload = sg.build_variants(indices, flow, shares, nav)
    n_sig = sum(len(v["buy"]) + len(v["sell"])
                for cal in payload["signals"].values()
                for per in cal.values()
                for v in per.values())
    print(f"[结果] {len(payload['signals'])} 种口径 × {len(sg.PERIODS)} 种周期 × "
          f"{len(indices)} 个标的，原始信号合计 {n_sig} 个")

    # ---------------- 3. 策略3 判定 ----------------
    print("\n[策略3] 黄金组合版判定 ...")
    etf = dl.fetch_etf_qfq(C.S3_TRADE_CODE, refresh=args.refresh)
    px = etf["close"].reindex(df.index).ffill()
    op = etf["open"].reindex(df.index).ffill()
    op = op.where(op.notna(), px)
    st = s3.status(df, px, flow, op=op)
    print(f"[策略3] 最新交易日 {st['date']:%Y-%m-%d}　状态：{st['state_txt']}")
    print(f"[策略3] {C.S3_TRADE_NAME} 收盘 {st['close']:.3f} / MA20 {st['ma20']:.3f}"
          f"（{'站上' if st['above'] else '下方'}）")
    if st["position"]:
        p = st["position"]
        print(f"[策略3] 模拟仓位：{p['entry']:%Y-%m-%d} 入场 @{p['px']:.3f}，"
              f"浮动 {p['ret'] * 100:+.2f}%，持有 {p['days']} 天")
    else:
        print("[策略3] 模拟仓位：空仓")

    # ---------------- 4. 输出 ----------------
    # 看板只放行情 K 线 + 指标 + 信号，不注入任何持仓/盈亏信息
    out = os.path.abspath(C.OUTPUT_HTML)
    dashboard.render(payload, out)
    size_mb = os.path.getsize(out) / 1024 / 1024
    print(f"\n[输出] 已生成 {out}（{size_mb:.1f} MB，自包含可离线打开）")

    if C.OUTPUT_ALIAS:
        alias = os.path.join(os.path.dirname(out), C.OUTPUT_ALIAS)
        shutil.copyfile(out, alias)
        print(f"[输出] 已同步一份 {C.OUTPUT_ALIAS}（可直接当 GitHub Pages 首页）")

    # ---------------- 5. 微信推送（每日心跳，有无信号都发） ----------------
    if not args.no_push and C.PUSH_ENABLED:
        print("\n[推送] 发送每日早报（三大标的 + 强信号覆盖）...")
        try:
            status = notifier.notify_daily(
                {"indices": indices, "flow": flow, "shares": shares, "nav": nav},
                st,
            )
            if status == "skip":
                print("[推送] 本次未发送（未配置 token，或该内容今日已推送过）。")
            elif status == "fail":
                print("[推送] 发送失败，已忽略，不影响出图。")
        except Exception as e:                 # noqa: BLE001
            print(f"[推送] 异常，已忽略，不影响出图：{type(e).__name__}: {e}")

    if not args.no_open:
        webbrowser.open("file:///" + out.replace("\\", "/"))
        print("[输出] 已在默认浏览器中打开")
    return 0


if __name__ == "__main__":
    sys.exit(main())
