# -*- coding: utf-8 -*-
"""
数据层：从 AKShare 抓取指数、ETF 份额、ETF 单位净值，并做本地缓存。

AKShare 版本敏感，接口在 1.20.x 有过更名/改参，这里做了兼容与降级：
  * 指数日线: index_zh_daily_sina  （旧名 stock_zh_index_daily 已废弃）
  * 上交所 ETF 份额: fund_etf_scale_sse(date=YYYYMMDD)   按日全量，逐日抓取 + 线程池
  * 深交所 ETF 份额: fund_scale_daily_szse(start,end,symbol="ETF")  区间查询，单次 <= 6 个月
  * ETF 单位净值: fund_exchange_nav_hist_em(fund, start, end)
"""

from __future__ import annotations

import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime

import akshare as ak
import pandas as pd

import config as C


# --------------------------------------------------------------------------- #
# 限流保护：请求节流 + 退避重试
#   东方财富 push2 服务器对同一 IP 的短时请求量很敏感，冷启动全量回抓
#   （1700 个交易日）会直接 Push2RateLimitError。仓库里带上 cache/ 底库后，
#   云端每次只需补最近 1~3 天，再叠加下面的随机休眠就非常安全。
# --------------------------------------------------------------------------- #
def _polite() -> None:
    """每次外部请求前小幅随机休眠，打散请求节奏。"""
    time.sleep(random.uniform(C.REQUEST_SLEEP_MIN, C.REQUEST_SLEEP_MAX))


def _backoff(attempt: int) -> None:
    """指数退避 + 抖动：1.2s / 2.4s / 4.8s 左右。"""
    time.sleep(C.RETRY_BACKOFF * (2 ** attempt) + random.uniform(0, 0.4))


def _is_rate_limited(err: Exception) -> bool:
    """识别东财限流异常（不同 akshare 版本异常类名不一致，按关键字兜底）。"""
    name = type(err).__name__.lower()
    msg = str(err).lower()
    return ("ratelimit" in name or "rate_limit" in name
            or "限流" in str(err) or "429" in msg or "too many" in msg)


# --------------------------------------------------------------------------- #
# 缓存工具
# --------------------------------------------------------------------------- #
def _cache_path(name: str) -> str:
    os.makedirs(C.CACHE_DIR, exist_ok=True)
    return os.path.join(C.CACHE_DIR, name)


def _cache_stale(df: pd.DataFrame | None, col: str = "date") -> bool:
    """缓存末日是否已落后于「最近一个可能的交易日」。

    判定口径：缓存最大日期 < 今天 - CACHE_STALE_DAYS 天即视为需要刷新。
    这样周一早上会自动补上周五之后的数据，周末运行则不会白跑一次请求。
    """
    if df is None or df.empty or col not in df.columns:
        return True
    last = _as_dates(df[col]).max()
    if pd.isna(last):
        return True
    cutoff = pd.Timestamp.today().normalize() - pd.Timedelta(days=C.CACHE_STALE_DAYS)
    return last.normalize() < cutoff


def _read_cache(name: str, parse_dates: tuple = ("date",)) -> pd.DataFrame | None:
    path = _cache_path(name)
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path, dtype={"code": str})
        for col in parse_dates:
            if col in df.columns:
                # errors="coerce"：缓存被手工改坏/写进字符串时退化成 NaT 而不是抛异常
                df[col] = pd.to_datetime(df[col], errors="coerce")
                df = df[df[col].notna()]
        return df
    except Exception:
        return None


def _write_cache(name: str, df: pd.DataFrame) -> None:
    # lineterminator="\n"：Windows 下 pandas 默认写 CRLF，会让 git 每次都判成已修改
    df.to_csv(_cache_path(name), index=False, encoding="utf-8-sig", lineterminator="\n")


# --------------------------------------------------------------------------- #
# 日期类型安全工具
#   交易所接口在「区间内无数据」时会返回空表，空表的 date 列是 object dtype，
#   直接 pd.concat 后再 .dt.normalize() 会抛
#   AttributeError: Can only use .dt accessor with datetimelike values。
#   所有拼接 / 取日期集合的地方统一走下面两个函数。
# --------------------------------------------------------------------------- #
def _as_dates(series: pd.Series) -> pd.Series:
    """任意列 → datetime64（无法解析的置 NaT）。空表 / object 列都安全。"""
    return pd.to_datetime(series, errors="coerce")


def _concat_frames(frames, cols) -> pd.DataFrame:
    """合并若干长表片段：丢掉空表、按列对齐、date 强制转 datetime。"""
    cols = list(cols)
    valid = [f for f in frames if f is not None and not f.empty]
    valid = [f for f in valid if all(c in f.columns for c in cols)]
    if not valid:
        return pd.DataFrame(columns=cols)
    df = pd.concat([f[cols] for f in valid], ignore_index=True)
    df["date"] = _as_dates(df["date"])
    return df.dropna(subset=["date"])


def _norm_date_set(frames, col: str = "date") -> set:
    """从若干 DataFrame 里安全取出「已归一化到日」的日期集合。"""
    valid = [f for f in frames
             if f is not None and not f.empty and col in f.columns]
    if not valid:
        return set()
    s = pd.concat([f[[col]] for f in valid], ignore_index=True)[col]
    s = _as_dates(s).dropna()
    return set(s.dt.normalize())


# ---- 已抓取日期标记：避免对"交易所当日无数据"的日期反复请求 ----
def _load_covered(fname: str, data_df: pd.DataFrame | None = None) -> set:
    path = _cache_path(fname)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return {pd.Timestamp(x.strip()) for x in f if x.strip()}
    # 首次迁移：用已有数据缓存中的日期回填
    if data_df is not None and not data_df.empty:
        return _norm_date_set([data_df])
    return set()


def _save_covered(fname: str, dates) -> None:
    path = _cache_path(fname)
    old = _load_covered(fname)
    all_d = sorted(old | {pd.Timestamp(d).normalize() for d in dates})
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(d.strftime("%Y-%m-%d") for d in all_d))



# --------------------------------------------------------------------------- #
# 1. 指数
# --------------------------------------------------------------------------- #
def fetch_index(refresh: bool = False, code: str | None = None) -> pd.DataFrame:
    """指数日线，返回 DatetimeIndex + [open, high, low, close, volume]。

    缓存命中且未过期时直接用；落后于最新交易日才补抓一次（单请求，成本极低）。
    """
    code = code or C.INDEX_CODE
    name = f"index_{code}.csv"
    df = None if refresh else _read_cache(name)

    if df is None or df.empty or _cache_stale(df):
        print(f"[数据] 抓取 {C.INDEX_CODES.get(code, code)} 日线 ...")
        for attempt in range(C.RETRY_TIMES):
            try:
                _polite()
                try:
                    raw = ak.index_zh_daily_sina(symbol=code)
                except Exception:                           # 兼容旧版 AKShare
                    raw = ak.stock_zh_index_daily(symbol=code)
                df = raw.rename(columns={"date": "date"})
                df["date"] = _as_dates(df["date"])
                df = df.dropna(subset=["date"])
                _write_cache(name, df)
                break
            except Exception as e:                          # noqa: BLE001
                if attempt == C.RETRY_TIMES - 1:
                    if df is None or df.empty:
                        raise
                    print(f"[数据] {code} 刷新失败（{type(e).__name__}），沿用旧缓存")
                else:
                    _backoff(attempt)
        if df is None or df.empty:
            raise RuntimeError(f"{code} 日线抓取失败且无可用缓存")

    df = df[df["date"] >= pd.Timestamp(C.START_DATE)].copy()
    df = df.sort_values("date").drop_duplicates("date").set_index("date")
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df[["open", "high", "low", "close", "volume"]].dropna(subset=["close"])


# --------------------------------------------------------------------------- #
# 2. 上交所 ETF 份额（逐日全量）
# --------------------------------------------------------------------------- #
# 抓取失败的哨兵：与「该日确实无数据」区分开，失败日不能标记为已覆盖，
# 否则一次限流就会把上千个交易日永久写成「已抓过」，数据再也补不回来。
_FAIL = object()


def _fetch_sse_one(day: str):
    """抓取某一天上交所全部 ETF 份额。

    返回：DataFrame（有数据）/ None（该日无数据）/ _FAIL（请求失败，需重试）
    """
    for attempt in range(C.RETRY_TIMES):
        try:
            _polite()
            raw = ak.fund_etf_scale_sse(date=day)
            if raw is None or raw.empty:
                return None
            out = raw.rename(columns={"统计日期": "date", "基金代码": "code", "基金份额": "shares"})
            out = out[["date", "code", "shares"]].copy()
            out["date"] = _as_dates(out["date"])
            out = out.dropna(subset=["date"])
            out["code"] = out["code"].astype(str).str.zfill(6)
            out["shares"] = pd.to_numeric(out["shares"], errors="coerce")
            return out.dropna(subset=["shares"])
        except Exception as e:                              # noqa: BLE001
            if attempt == C.RETRY_TIMES - 1:
                return _FAIL
            # 限流时退避更久，别把失败当「无数据」
            _backoff(attempt + (1 if _is_rate_limited(e) else 0))
    return _FAIL


def fetch_shares_sse(trading_days: pd.DatetimeIndex, refresh: bool = False) -> pd.DataFrame:
    """返回长表 [date, code, shares]，仅保留池内的上交所 ETF。"""
    codes = {c for c, (_, ex) in C.ETF_POOL.items() if ex == "SSE"}
    name = "shares_sse.csv"
    cached = None if refresh else _read_cache(name)

    frames = []
    if cached is not None and not cached.empty:
        frames.append(cached)

    covered = set() if refresh else _load_covered("covered_sse.txt", cached)
    # 首次从数据缓存迁移：把已覆盖日期落盘，避免每次运行都重新试探这些日期
    if covered and not os.path.exists(_cache_path("covered_sse.txt")):
        _save_covered("covered_sse.txt", sorted(covered))
    todo = [d for d in trading_days if d.normalize() not in covered]
    if todo:
        print(f"[数据] 抓取上交所 ETF 份额：待补 {len(todo)} 个交易日")
        got, done_days, failed = [], [], []
        with ThreadPoolExecutor(max_workers=C.SSE_WORKERS) as ex:
            futs = {ex.submit(_fetch_sse_one, d.strftime("%Y%m%d")): d for d in todo}
            done = 0
            for fut in as_completed(futs):
                done += 1
                d = futs[fut]
                try:
                    res = fut.result()
                except Exception:                           # noqa: BLE001
                    res = _FAIL
                if res is _FAIL:
                    failed.append(d)
                else:
                    done_days.append(d)
                    if res is not None:
                        got.append(res)
                if done % 100 == 0 or done == len(todo):
                    print(f"       进度 {done}/{len(todo)}", flush=True)
        if got:
            frames.append(pd.concat(got, ignore_index=True))
        # 只把「成功返回」或「确认该日无数据」的日期记为已覆盖；
        # 失败日期留给下一轮重试，避免限流时丢数据。
        if done_days:
            _save_covered("covered_sse.txt", done_days)
        if failed:
            print(f"[数据] {len(failed)} 个交易日抓取失败，已留待下次重试"
                  f"（{failed[0]:%Y-%m-%d} … {failed[-1]:%Y-%m-%d}）")

    if not frames:
        return pd.DataFrame(columns=["date", "code", "shares"])

    df = _concat_frames(frames, ("date", "code", "shares"))
    if df.empty:
        return pd.DataFrame(columns=["date", "code", "shares"])
    df = df[df["code"].isin(codes)]
    df = df.drop_duplicates(subset=["date", "code"], keep="last").sort_values(["date", "code"])
    _write_cache(name, df)
    return df


# --------------------------------------------------------------------------- #
# 3. 深交所 ETF 份额（区间，单次 <= 6 个月）
# --------------------------------------------------------------------------- #
def _szse_range(a: pd.Timestamp, b: pd.Timestamp) -> pd.DataFrame | None:
    """抓取深交所某区间的 ETF 份额；返回 None 表示彻底失败（不标记覆盖，下次重试）。"""
    for attempt in range(C.RETRY_TIMES):
        try:
            _polite()
            raw = ak.fund_scale_daily_szse(
                start_date=a.strftime("%Y%m%d"),
                end_date=b.strftime("%Y%m%d"),
                symbol="ETF",
            )
            if raw is None or raw.empty:
                return pd.DataFrame(columns=["date", "code", "shares"])
            out = raw.rename(columns={"日期": "date", "基金代码": "code", "基金份额": "shares"})
            out = out[["date", "code", "shares"]].copy()
            out["date"] = _as_dates(out["date"])
            out = out.dropna(subset=["date"])
            out["code"] = out["code"].astype(str).str.zfill(6)
            out["shares"] = pd.to_numeric(out["shares"], errors="coerce")
            return out.dropna(subset=["shares"])
        except Exception as e:                              # noqa: BLE001
            if attempt == C.RETRY_TIMES - 1:
                return None
            _backoff(attempt + (1 if _is_rate_limited(e) else 0))
    return None


def _chunks(start: pd.Timestamp, end: pd.Timestamp, months: int = 3):
    """按月切块（深交所接口单次跨度有上限，过长会静默截断首段数据）。"""
    out, cur = [], start
    while cur <= end:
        nxt = (cur + pd.offsets.MonthBegin(months)) - pd.Timedelta(days=1)
        out.append((cur, min(nxt, end)))
        cur = nxt + pd.Timedelta(days=1)
    return out


def fetch_shares_szse(trading_days: pd.DatetimeIndex, refresh: bool = False) -> pd.DataFrame:
    codes = {c for c, (_, ex) in C.ETF_POOL.items() if ex == "SZSE"}
    name = "shares_szse.csv"
    cached = None if refresh else _read_cache(name)

    frames = []
    if cached is not None and not cached.empty:
        frames.append(cached)

    covered = set() if refresh else _load_covered("covered_szse.txt", cached)
    todo = sorted({d.normalize() for d in trading_days} - covered)

    if todo:
        print(f"[数据] 抓取深交所 ETF 份额：待补 {len(todo)} 个交易日")
        chunks = _chunks(min(todo), max(todo), months=3)
        for i, (a, b) in enumerate(chunks, 1):
            res = _szse_range(a, b)
            if res is not None:
                frames.append(res)
                _save_covered("covered_szse.txt", [d for d in todo if a <= d <= b])
            else:
                print(f"       区间 {a.date()}~{b.date()} 抓取失败，下次重试")
            if i % 8 == 0 or i == len(chunks):
                print(f"       进度 {i}/{len(chunks)}  {a.date()} ~ {b.date()}", flush=True)

        # 缺口补抓：长区间会被接口截断，对仍缺失的交易日用 ±5 天窄窗口再要一次
        # 注意：空返回的片段（object dtype 空表）不能直接 concat 后 .dt，统一走安全函数
        have = _norm_date_set(frames)
        missing = [d for d in todo if d not in have][:40]
        if missing:
            print(f"[数据] 补抓 {len(missing)} 个缺口交易日 ...")
            for d in missing:
                res = _szse_range(d - pd.Timedelta(days=5), d + pd.Timedelta(days=5))
                if res is not None and not res.empty:
                    frames.append(res)

    if not frames:
        return pd.DataFrame(columns=["date", "code", "shares"])

    df = _concat_frames(frames, ("date", "code", "shares"))
    if df.empty:
        return pd.DataFrame(columns=["date", "code", "shares"])
    df = df[df["code"].isin(codes)]
    df = df.drop_duplicates(subset=["date", "code"], keep="last").sort_values(["date", "code"])
    _write_cache(name, df)
    return df



# --------------------------------------------------------------------------- #
# 4. ETF 单位净值
# --------------------------------------------------------------------------- #
def fetch_nav(trading_days: pd.DatetimeIndex, refresh: bool = False) -> pd.DataFrame:
    """长表 [date, code, nav]；只保留池内 ETF。"""
    name = "etf_nav.csv"
    cached = None if refresh else _read_cache(name)
    last_day = trading_days.max().normalize()

    frames = []
    if cached is not None and not cached.empty:
        frames.append(cached)

    for code in C.ETF_POOL:
        sub = None if cached is None or cached.empty else cached[cached["code"] == code]
        # 缓存已覆盖到最新交易日（容忍 CACHE_STALE_DAYS 个自然日）则跳过
        sub_last = None if sub is None or sub.empty else _as_dates(sub["date"]).max()
        if (sub_last is not None and pd.notna(sub_last)
                and sub_last >= last_day - pd.Timedelta(days=C.CACHE_STALE_DAYS)):
            continue
        # 增量抓取：从缓存末日往前留 10 天缓冲开始，避免每次都把 2019 年至今
        # 全历史翻一遍（该接口按页返回，全量约 97 页/只，10 只就会跑满 10 分钟超时）
        if sub_last is not None and pd.notna(sub_last):
            start = (sub_last.normalize() - pd.Timedelta(days=10)).strftime("%Y%m%d")
        else:
            start = C.START_DATE.replace("-", "")
        print(f"[数据] 抓取 {code} 单位净值（自 {start}）...")
        ok = False
        for attempt in range(C.RETRY_TIMES):
            try:
                _polite()
                raw = ak.fund_exchange_nav_hist_em(
                    fund=code,
                    start_date=start,
                    end_date=datetime.now().strftime("%Y%m%d"),
                )
                if raw is not None and not raw.empty:
                    out = raw.rename(columns={"净值日期": "date", "单位净值": "nav"})[["date", "nav"]]
                    out["date"] = _as_dates(out["date"])
                    out = out.dropna(subset=["date"])
                    out["code"] = code
                    out["nav"] = pd.to_numeric(out["nav"], errors="coerce")
                    # 不再整只丢弃旧数据：新片段追加在后面，末尾 keep="last" 去重时新值胜出
                    frames.append(out.dropna(subset=["nav"]))
                    ok = True
                break
            except Exception as e:                          # noqa: BLE001
                if attempt == C.RETRY_TIMES - 1:
                    print(f"       {code} 净值抓取失败：{type(e).__name__}")
                _backoff(attempt + (1 if _is_rate_limited(e) else 0))
        if not ok:
            print(f"       {code} 无净值数据，将用收盘价兜底")

    if not frames:
        return pd.DataFrame(columns=["date", "code", "nav"])

    # 列顺序沿用磁盘上的 date,nav,code，避免每次重写都把整文件算成 diff
    df = _concat_frames(frames, ("date", "nav", "code"))
    if df.empty:
        return pd.DataFrame(columns=["date", "code", "nav"])
    df = df[df["code"].isin(C.ETF_POOL)]
    df = df.drop_duplicates(subset=["date", "code"], keep="last").sort_values(["date", "code"])
    _write_cache(name, df)
    return df


# --------------------------------------------------------------------------- #
# 5. ETF 收盘价（净值缺失时的兜底）
# --------------------------------------------------------------------------- #
def fetch_close_fallback(codes, trading_days, refresh: bool = False) -> pd.DataFrame:
    name = "etf_close.csv"
    cached = None if refresh else _read_cache(name)
    frames = [] if cached is None or cached.empty else [cached]
    have = set() if cached is None or cached.empty else set(cached["code"].unique())

    for code in codes:
        if code in have:
            continue
        print(f"[数据] 抓取 {code} 收盘价（净值兜底）...")
        try:
            _polite()
            raw = ak.fund_etf_hist_em(
                symbol=code, period="daily",
                start_date=C.START_DATE.replace("-", ""),
                end_date=datetime.now().strftime("%Y%m%d"), adjust="",
            )
            out = raw.rename(columns={"日期": "date", "收盘": "close"})[["date", "close"]]
            out["date"] = _as_dates(out["date"])
            out = out.dropna(subset=["date"])
            out["code"] = code
            out["close"] = pd.to_numeric(out["close"], errors="coerce")
            frames.append(out.dropna(subset=["close"]))
        except Exception as e:                              # noqa: BLE001
            print(f"       {code} 收盘价抓取失败：{type(e).__name__}")

    if not frames:
        return pd.DataFrame(columns=["date", "code", "close"])
    df = _concat_frames(frames, ("date", "code", "close"))
    if df.empty:
        return pd.DataFrame(columns=["date", "code", "close"])
    df = df.drop_duplicates(subset=["date", "code"], keep="last")
    _write_cache(name, df)
    return df


# --------------------------------------------------------------------------- #
# 6. 回测用标的：ETF 前复权收盘价
# --------------------------------------------------------------------------- #
def fetch_etf_qfq(code: str = "510300", refresh: bool = False) -> pd.DataFrame:
    """前复权日线（含分红再投资效果），返回 DatetimeIndex + [close]。"""
    name = f"etf_{code}_qfq.csv"
    df = None if refresh else _read_cache(name)
    if df is None or df.empty or _cache_stale(df):
        print(f"[数据] 抓取 {code} 前复权日线 ...")
        for attempt in range(C.RETRY_TIMES):
            try:
                _polite()
                raw = ak.fund_etf_hist_em(
                    symbol=code, period="daily",
                    start_date=C.START_DATE.replace("-", ""),
                    end_date=datetime.now().strftime("%Y%m%d"),
                    adjust="qfq",
                )
                new = raw.rename(columns={"日期": "date", "收盘": "close", "开盘": "open"})
                new["date"] = _as_dates(new["date"])
                new = new.dropna(subset=["date"])
                df = new
                _write_cache(name, df)
                break
            except Exception as e:                          # noqa: BLE001
                if attempt == C.RETRY_TIMES - 1:
                    if df is None or df.empty:
                        raise
                    print(f"[数据] {code} 前复权刷新失败（{type(e).__name__}），沿用旧缓存")
                else:
                    _backoff(attempt + (1 if _is_rate_limited(e) else 0))
        if df is None or df.empty:
            raise RuntimeError(f"{code} 前复权日线抓取失败且无可用缓存")

    df = df[df["date"] >= pd.Timestamp(C.START_DATE)].copy()
    df = df.sort_values("date").drop_duplicates("date").set_index("date")
    for col in ("close", "open"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df[[c for c in ("open", "close") if c in df.columns]].dropna(subset=["close"])
