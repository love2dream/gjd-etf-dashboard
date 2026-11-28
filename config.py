# -*- coding: utf-8 -*-
"""
全局参数配置：ETF 池、指标窗口、分位阈值、配色。

所有"魔法数字"集中在此，便于回测调参。
"""

import os

# ---------------- 标的 ----------------
INDEX_CODE = "sh000001"          # 默认标的（新浪代码）
INDEX_NAME = "上证指数"
INDEX_CODES = {                  # 看板可切换的标的
    "sh000001": "上证指数",
    "sh000300": "沪深300",
    "sh000688": "科创50",        # 基日 2019-12-31，首个交易日 2020-01-02，早期按 null 对齐
}
START_DATE = "2019-01-01"        # 数据起点

# 标的 -> 对应宽基 ETF（推送里告诉"该看哪只 ETF"，仅作参考代理）
# 上证指数没有直接跟踪的 ETF，用规模最大的上证50ETF(510050)作代理
TARGET_ETF = {
    "sh000001": ("510050", "上证50ETF华夏"),
    "sh000300": ("510300", "沪深300ETF华泰柏瑞"),
    "sh000688": ("588000", "科创50ETF华夏"),
}

# 头部宽基 ETF 池：code -> (简称, 交易所)
# 交易所决定份额数据取自上交所还是深交所接口
ETF_POOL = {
    "510300": ("沪深300ETF华泰柏瑞", "SSE"),
    "510310": ("沪深300ETF易方达", "SSE"),
    "510330": ("沪深300ETF华夏", "SSE"),
    "510500": ("中证500ETF南方", "SSE"),
    "159922": ("中证500ETF嘉实", "SZSE"),
    "512100": ("中证1000ETF南方", "SSE"),
    "159845": ("中证1000ETF广发", "SZSE"),
    "588000": ("科创50ETF华夏", "SSE"),
    "588080": ("科创板50ETF易方达", "SSE"),
    "510050": ("上证50ETF华夏", "SSE"),
}

# ---------------- 资金流 / 背离 ----------------
FLOW_SMOOTH = 5          # 背离度的平滑窗口（5 日）
QUANT_WINDOW = 500       # 滚动分位数窗口（交易日）
QUANT_MIN_PERIODS = 250  # 分位数最少样本（不足则不出信号，避免早期噪声）
TAIL = 0.025             # 双侧 2.5% 尾部
SHIFT_DAYS = 1           # 份额 T+1 盘前披露 -> 资金流与指数涨跌同步平移 1 个交易日
DIVERGENCE_MODE = "spread"  # "spread"：背离度 = 昨日资金流率 − 昨日指数涨跌；"flow"：仅用资金流率
REQUIRE_FLOW_SIGN = True    # 买入需昨日实际净流入、卖出需昨日实际净流出（背离的业务前提）

# ---------------- 事件过滤（卖出分色） ----------------
EVENT_LOOKBACK = 150     # 上证指数 150 日收益率：>0 标绿（保留卖出），否则灰叉（取消卖出）

# ---------------- 份额拆分 / 合并识别 ----------------
# 份额突变但基金规模连续 => 拆分或合并，并非真实申赎，资金流按 0 处理
SPLIT_SHARE_MOVE = 0.20  # 份额单日变动超过 20%
SPLIT_AUM_TOL = 0.10     # 且规模变动小于 10%

# ---------------- 密度分级 / 去重 ----------------
DENSITY_WINDOW = 5       # 近 5 个交易日同向信号次数
DENSITY_STRONG = 2       # 2 次 = 强
DENSITY_SUPER = 3        # >=3 次 = 超强
CLUSTER_GAP = 3          # 同向信号间隔 <= 3 个交易日视为同一簇

# ---------------- 输出 ----------------
OUTPUT_HTML = "gjd_dashboard.html"
OUTPUT_ALIAS = "index.html"      # 同时写一份 index.html，方便 GitHub Pages 直接当首页
CACHE_DIR = "cache"

# ---------------- 抓数限流保护 ----------------
# 东方财富 push2 行情服务器对同一 IP 的短时并发很敏感，冷启动全量回抓会直接
# 返回 Push2RateLimitError。这里做两件事：请求之间加随机休眠 + 降低并发。
REQUEST_SLEEP_MIN = 0.3          # 每次外部请求前随机休眠下限（秒）
REQUEST_SLEEP_MAX = 0.8          # 上限（秒）
SSE_WORKERS = 4                  # 上交所逐日抓取的线程数（原 8，降到 4 更稳）
RETRY_TIMES = 3                  # 单个请求最多重试次数
RETRY_BACKOFF = 1.2              # 重试退避基数：sleep(BACKOFF * 2**n + 随机抖动)
CACHE_STALE_DAYS = 1             # 缓存末日落后今日超过该天数则自动增量刷新

# ---------------- 微信推送 ----------------
# 取值优先级：已存在的环境变量 > 项目根目录 .env > 空字符串
# 仓库里不保存任何密钥：本地写 .env（已 gitignore），
# GitHub Actions 里由 Repository Secrets 注入 PUSHPLUS_TOKEN / SERVERCHAN_KEY。
def _load_dotenv(filename: str = ".env") -> None:
    """极简 .env 读取：只补空缺，不覆盖真实环境变量（Secrets 永远优先）。"""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
    if not os.path.exists(path):
        return
    try:
        with open(path, encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip().lstrip("export ").strip()
                val = val.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = val
    except OSError:
        pass          # .env 不可读不影响主流程


_load_dotenv()

PUSHPLUS_TOKEN = os.getenv("PUSHPLUS_TOKEN", "").strip()
SERVERCHAN_KEY = os.getenv("SERVERCHAN_KEY", "").strip()
PUSH_ENABLED = True              # 总开关，置 False 则 run.py 只出网页不推送
PUSH_DEDUPE_FILE = "cache/last_push.json"   # 同一交易日同一事件只推一次

# ---------------- 策略3 · 黄金组合版 ----------------
S3_TRADE_CODE = "510300"         # 交易标的（沪深300ETF）
S3_TRADE_NAME = "沪深300ETF(510300)"
S3_START = "2020-01-02"          # 策略回放起点（与回测一致）
S3_MA_WINDOW = 20                # 通道B 的确认均线
S3_CH_B_WINDOW = 15              # 通道B 的观察窗口（交易日，含信号当日）

# ---------------- 配色（全站统一美股惯例：绿涨/绿买，红跌/红卖） ----------------
COLOR = {
    "bg": "#ffffff",
    "plot_bg": "#ffffff",
    "grid": "#e8eaed",
    "text": "#20242b",
    "subtext": "#5f6672",
    "index_line": "#1f3b73",
    "index_fill": "rgba(31,59,115,0.08)",
    "up": "#10b981",           # 阳线（涨）绿
    "down": "#ef4444",         # 阴线（跌）红
    "buy": "#24875a",          # 买入 = 绿
    "sell_keep": "#d9483b",    # 保留卖出 = 红
    "sell_cancel": "#9aa0a6",  # 灰叉
    "inflow": "#10b981",
    "outflow": "#ef4444",
    "q_hi": "rgba(16,185,129,0.55)",
    "q_lo": "rgba(239,68,68,0.55)",
}

# 分级 -> (名称, 标记大小)
GRADE_STYLE = {
    1: ("弱", 11),
    2: ("强", 15),
    3: ("超强", 21),
}

# 信号标记相对价格线的上下偏移（买入下移、卖出上移，避免压线看不清）
MARKER_OFFSET = 0.022
