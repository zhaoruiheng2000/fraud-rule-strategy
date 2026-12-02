#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
TalkingData 点击反作弊规则测算引擎
====================================

功能
----
1. 读取 00_原始数据/train_sample.csv（TalkingData 公开真实预览样本）。
2. 计算 12 条反作弊规则，逐条输出命中样本数、命中率、误拒率（代理上限）、通过率。
3. 对 7 条核心规则做阈值敏感性扫描。
4. 生成 3 份 Markdown 报告与项目 README。

指标定义（全文统一）
--------------------
- 总样本数 N：清洗后可计算的有效点击样本数。
- 命中样本数 hit_count：规则判定为命中的样本行数；同一行可被多条规则同时命中。
- 命中率 hit_rate = hit_count / N。
- 误拒样本数 false_reject_count：命中样本中 is_attributed=1 的数量。
- 误拒率 false_reject_rate = false_reject_count / 全部 is_attributed=1 的样本数。
  该指标是“规则可能误伤转化”的上限代理，不是严格意义上的真实误拒率：
  规则命中只代表进入复核/拦截候选，不代表最终一定拒绝；且没有申诉、人工复核与
  真实欺诈标签，无法区分“真欺诈负样本”和“会转化的正样本”。
- 通过样本数 pass_count = N - hit_count。
- 通过率 pass_rate = 1 - hit_rate。

重要口径
--------
- 所有时间窗口均为“截至当前点击、包含当前点击”的回看窗口。窗口条件成立时，
  标记窗口末端的当前点击；IP/设备/渠道级汇总规则命中后，标记该实体的全部点击。
- click_time 按 UTC 解释；“UTC 0–5 点”实现为 00:00–05:59（hour < 6）。
- 数据中的 device 是“设备机型编码”，不是唯一设备 ID；os 是系统版本编码。
  因此“同设备多账号/设备指纹”只能用 ip + device + app/channel/os 做弱代理。
- TalkingData 为编码数据，没有账号 ID、设备指纹 ID、安装/激活事件、渠道成本、
  人工复核或欺诈处置标签。本脚本只做规则测算，不做真实欺诈收益承诺。

运行
----
    python rules_engine.py
    python rules_engine.py --log D:\\path\\run_log.txt

脚本只依赖 pandas、numpy 和 Python 标准库；路径以脚本所在项目根目录为基准，
可在 Windows（C:\\Users\\...\\fraud_project）或 macOS/Linux（~/fraud_project）复用。
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 路径与常量
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "00_原始数据" / "train_sample.csv"
INTERMEDIATE_DIR = PROJECT_ROOT / "02_中间结果"
REPORT_DIR = PROJECT_ROOT / "03_报告"
README_DIR = PROJECT_ROOT / "04_项目说明"
RULE_HITS_PATH = INTERMEDIATE_DIR / "rule_hits.csv"
SENSITIVITY_PATH = INTERMEDIATE_DIR / "threshold_sensitivity.csv"
STRATEGY_REPORT_PATH = REPORT_DIR / "反作弊规则策略表.md"
TUNING_REPORT_PATH = REPORT_DIR / "阈值调优记录.md"
REVIEW_REPORT_PATH = REPORT_DIR / "策略效果复盘报告.md"
README_PATH = README_DIR / "README.md"

REQUIRED_COLUMNS = [
    "ip",
    "app",
    "device",
    "os",
    "channel",
    "click_time",
    "attributed_time",
    "is_attributed",
]
RULE_HIT_COLUMNS = [
    "rule_id",
    "rule_name",
    "hit_count",
    "hit_rate",
    "false_reject_count",
    "false_reject_rate",
    "pass_count",
    "pass_rate",
]
SENSITIVITY_COLUMNS = [
    "rule_id",
    "window_minutes_or_seconds",
    "threshold_value",
    "hit_rate",
    "false_reject_rate",
    "pass_rate",
]

# 数据来源信息：最终报告会原样引用。此处记录指定的两个直链的探测结果，
# 以及最终使用的、与 Kaggle 原版 4,076,438 字节预览文件完全同尺寸的公开镜像。
DATA_SOURCE_URL = (
    "https://raw.githubusercontent.com/Atashnezhad/Fraud_Detection_Pyspark/"
    "master/Dataset/train_sample.csv"
)
# 规则 8 的“集中”缺少原生阈值，本项目显式定义为：UTC 00:00–05:59 的点击占比 ≥ 50%。
NIGHT_START_HOUR = 0
NIGHT_END_HOUR = 6
NIGHT_SHARE_THRESHOLD = 0.50

# 规则 12 的组合零转化，按“组合在全样本内”的转化数判断；频次按 5 分钟回看窗口判断。
COMBO_WINDOW_MINUTES = 5
COMBO_MIN_CLICKS = 10


# ---------------------------------------------------------------------------
# 日志与格式化工具
# ---------------------------------------------------------------------------


class RunLogger:
    """同时输出到控制台和可选日志文件的轻量日志器。"""

    def __init__(self, log_path: Path | None = None) -> None:
        self._handle = None
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = log_path.open("w", encoding="utf-8", newline="\n")

    def info(self, message: str) -> None:
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}"
        print(line)
        if self._handle is not None:
            self._handle.write(line + "\n")
            self._handle.flush()

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None


def pct(value: float, digits: int = 4) -> str:
    """把 0–1 的比例格式化为百分比字符串。"""
    return f"{value * 100:.{digits}f}%"


def num(value: int | float) -> str:
    """整数千分位格式。"""
    return f"{int(value):,}"


def md_table(headers: Iterable[str], rows: Iterable[Iterable[object]]) -> str:
    """生成 Markdown 表格；单元格内的换行/竖线会被转义。"""
    header_list = list(headers)
    lines = [
        "| " + " | ".join(str(h) for h in header_list) + " |",
        "| " + " | ".join("---" for _ in header_list) + " |",
    ]
    for row in rows:
        cells = [str(c).replace("|", "\\|").replace("\n", "<br>") for c in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


# ---------------------------------------------------------------------------
# 数据加载与校验
# ---------------------------------------------------------------------------


@dataclass
class DataMeta:
    path: Path
    file_size: int
    sha256: str
    rows: int
    positive_count: int
    positive_rate: float
    date_min: str
    date_max: str
    null_required: int
    duplicate_rows: int
    positive_with_attributed_time: int
    unique_ips: int
    unique_devices: int
    unique_apps: int
    unique_channels: int
    unique_os: int


def load_data(logger: RunLogger) -> tuple[pd.DataFrame, DataMeta]:
    """读取、校验、清洗数据，并输出数据质量摘要。"""
    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"未找到原始数据：{RAW_PATH}\n"
            "请确认文件位于 00_原始数据/train_sample.csv，且包含 8 个约定字段。"
        )
    if RAW_PATH.stat().st_size < 100 * 1024:
        raise ValueError(f"原始数据小于 100KB，疑似下载失败：{RAW_PATH}")

    # 先读取表头，给出精确的缺列提示，避免 pandas 的泛化报错。
    header = pd.read_csv(RAW_PATH, nrows=0)
    missing = [c for c in REQUIRED_COLUMNS if c not in header.columns]
    if missing:
        raise ValueError(f"原始数据缺少字段：{missing}；实际字段：{list(header.columns)}")
    extra = [c for c in header.columns if c not in REQUIRED_COLUMNS]
    if extra:
        logger.info(f"提示：原始数据存在额外字段，将忽略：{extra}")

    df = pd.read_csv(RAW_PATH, usecols=REQUIRED_COLUMNS)
    if df.empty:
        raise ValueError("原始数据为空。")

    for col in ["ip", "app", "device", "os", "channel", "is_attributed"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["click_time"] = pd.to_datetime(df["click_time"], errors="coerce", utc=True)
    df["attributed_time"] = pd.to_datetime(
        df["attributed_time"], errors="coerce", utc=True
    )

    # 计算型字段无法缺失；缺失行无法归因，直接剔除并记录。
    before = len(df)
    df = df.dropna(subset=["ip", "app", "device", "os", "channel", "click_time", "is_attributed"])
    dropped = before - len(df)
    if dropped:
        logger.info(f"清洗：剔除 {dropped} 行关键字段缺失样本。")
    if df.empty:
        raise ValueError("清洗后无有效样本。")

    for col in ["ip", "app", "device", "os", "channel"]:
        df[col] = df[col].astype("int64")
    df["is_attributed"] = df["is_attributed"].astype("int64")
    if not df["is_attributed"].isin([0, 1]).all():
        raise ValueError("is_attributed 只能为 0/1。")

    df = df.sort_values(
        ["click_time", "ip", "app", "device", "channel"],
        kind="mergesort",
    ).reset_index(drop=True)

    positives = int(df["is_attributed"].sum())
    pos_with_attr = int(
        df.loc[df["is_attributed"] == 1, "attributed_time"].notna().sum()
    )
    meta = DataMeta(
        path=RAW_PATH,
        file_size=RAW_PATH.stat().st_size,
        sha256=sha256_file(RAW_PATH),
        rows=len(df),
        positive_count=positives,
        positive_rate=positives / len(df),
        date_min=df["click_time"].min().strftime("%Y-%m-%d %H:%M:%S UTC"),
        date_max=df["click_time"].max().strftime("%Y-%m-%d %H:%M:%S UTC"),
        null_required=int(df[REQUIRED_COLUMNS[:-1]].isna().sum().sum()),
        duplicate_rows=int(df.duplicated().sum()),
        positive_with_attributed_time=pos_with_attr,
        unique_ips=int(df["ip"].nunique()),
        unique_devices=int(df["device"].nunique()),
        unique_apps=int(df["app"].nunique()),
        unique_channels=int(df["channel"].nunique()),
        unique_os=int(df["os"].nunique()),
    )

    logger.info("数据来源：TalkingData 公开真实预览样本")
    logger.info(f"数据文件：{meta.path}")
    logger.info(f"文件大小：{meta.file_size:,} bytes；SHA256={meta.sha256}")
    logger.info(
        f"样本数：{meta.rows:,}；正样本：{meta.positive_count:,} "
        f"（{pct(meta.positive_rate, 6)}）"
    )
    logger.info(f"时间范围：{meta.date_min} 至 {meta.date_max}")
    logger.info(
        f"唯一值：IP={meta.unique_ips:,}, device={meta.unique_devices:,}, "
        f"app={meta.unique_apps:,}, channel={meta.unique_channels:,}, os={meta.unique_os:,}"
    )
    logger.info(
        f"正样本 attributed_time 完整数：{pos_with_attr:,}/{positives:,}；"
        f"重复行：{meta.duplicate_rows:,}"
    )
    return df, meta


# ---------------------------------------------------------------------------
# 12 条规则的可复用判定函数
# ---------------------------------------------------------------------------
# 说明：所有函数返回与 df 行索引严格对齐的 numpy bool 数组。
# 时间窗口均为“截至当前点击”的回看窗口（包含当前点击）。
# ---------------------------------------------------------------------------


def _window_delta(seconds: float) -> np.timedelta64:
    return np.timedelta64(int(round(seconds * 1_000_000)), "us")


def rule1_ip_frequency(
    df: pd.DataFrame, window_minutes: float = 5, min_clicks: int = 20
) -> np.ndarray:
    """规则 1：同 IP 在 window_minutes 内点击 ≥ min_clicks。"""
    hit = np.zeros(len(df), dtype=bool)
    window = _window_delta(window_minutes * 60)
    for _, group in df.groupby("ip", sort=False):
        group = group.sort_values("click_time", kind="mergesort")
        times = group["click_time"].to_numpy()
        idx = group.index.to_numpy()
        left = 0
        for right in range(len(group)):
            while times[right] - times[left] > window:
                left += 1
            if right - left + 1 >= min_clicks:
                hit[idx[right]] = True
    return hit


def _trailing_distinct_hits(
    df: pd.DataFrame,
    group_cols: list[str],
    value_col: str,
    window_minutes: float,
    min_distinct: int,
) -> np.ndarray:
    """同组在回看窗口内不同 value_col 数 ≥ 阈值时，标记窗口末端点击。"""
    hit = np.zeros(len(df), dtype=bool)
    window = _window_delta(window_minutes * 60)
    for _, group in df.groupby(group_cols, sort=False):
        group = group.sort_values("click_time", kind="mergesort")
        times = group["click_time"].to_numpy()
        values = group[value_col].to_numpy()
        idx = group.index.to_numpy()
        counts: dict[int, int] = {}
        distinct = 0
        left = 0
        for right in range(len(group)):
            value = int(values[right])
            counts[value] = counts.get(value, 0) + 1
            if counts[value] == 1:
                distinct += 1
            while times[right] - times[left] > window:
                old = int(values[left])
                counts[old] -= 1
                if counts[old] == 0:
                    del counts[old]
                    distinct -= 1
                left += 1
            if distinct >= min_distinct:
                hit[idx[right]] = True
    return hit


def rule2_ip_device_apps(
    df: pd.DataFrame, window_minutes: float = 10, min_apps: int = 5
) -> np.ndarray:
    """规则 2：同 IP+device 在窗口内出现 ≥ min_apps 个不同 app。"""
    return _trailing_distinct_hits(
        df, ["ip", "device"], "app", window_minutes, min_apps
    )


def rule3_ip_device_channels(
    df: pd.DataFrame, window_minutes: float = 10, min_channels: int = 5
) -> np.ndarray:
    """规则 3：同 IP+device 在窗口内出现 ≥ min_channels 个不同 channel。"""
    return _trailing_distinct_hits(
        df, ["ip", "device"], "channel", window_minutes, min_channels
    )


def rule4_same_second(
    df: pd.DataFrame, min_clicks: int = 3
) -> np.ndarray:
    """规则 4：同 IP 同一秒内点击 ≥ min_clicks，整组标记。"""
    second = df["click_time"].dt.floor("s")
    counts = df.assign(_second=second).groupby(["ip", "_second"])["ip"].transform("size")
    return (counts >= min_clicks).to_numpy()


def rule5_ip_median_interval(
    df: pd.DataFrame, max_median_seconds: float = 1.0
) -> np.ndarray:
    """规则 5：同 IP 相邻点击间隔中位数 < max_median_seconds，标记该 IP 全部点击。"""
    hit = np.zeros(len(df), dtype=bool)
    for _, group in df.groupby("ip", sort=False):
        if len(group) < 2:
            continue
        diffs = (
            group.sort_values("click_time", kind="mergesort")["click_time"]
            .diff()
            .dt.total_seconds()
            .dropna()
        )
        if len(diffs) > 0 and float(diffs.median()) < max_median_seconds:
            hit[group.index.to_numpy()] = True
    return hit


def rule6_ip_cross_app_rapid(
    df: pd.DataFrame, max_gap_seconds: float = 1.0, min_occurrences: int = 10
) -> np.ndarray:
    """规则 6：同 IP 相邻点击中，跨 app 且间隔 < max_gap_seconds 的累计次数 ≥ 阈值。"""
    hit = np.zeros(len(df), dtype=bool)
    for _, group in df.groupby("ip", sort=False):
        group = group.sort_values("click_time", kind="mergesort")
        gap = group["click_time"].diff().dt.total_seconds()
        app_changed = group["app"].ne(group["app"].shift())
        occurrences = int(((gap < max_gap_seconds) & app_changed).sum())
        if occurrences >= min_occurrences:
            hit[group.index.to_numpy()] = True
    return hit


def rule7_device_multi_os(
    df: pd.DataFrame, window_minutes: float = 60, min_os: int = 3
) -> np.ndarray:
    """规则 7：同 device 在窗口内出现 ≥ min_os 个不同 os。"""
    return _trailing_distinct_hits(df, ["device"], "os", window_minutes, min_os)


def rule8_ip_night_concentration(
    df: pd.DataFrame,
    min_total_clicks: int = 50,
    night_share_threshold: float = NIGHT_SHARE_THRESHOLD,
) -> np.ndarray:
    """规则 8：同 IP 总点击 ≥50，且 UTC 00:00–05:59 占比 ≥ 阈值，标记该 IP 全部点击。"""
    hours = df["click_time"].dt.hour
    df_tmp = df.assign(
        _night=((hours >= NIGHT_START_HOUR) & (hours < NIGHT_END_HOUR)).astype(int)
    )
    grouped = df_tmp.groupby("ip", sort=False).agg(
        total=("is_attributed", "size"), night=("_night", "sum")
    )
    qualified = grouped[
        (grouped["total"] >= min_total_clicks)
        & (grouped["night"] / grouped["total"] >= night_share_threshold)
    ].index
    return df["ip"].isin(qualified).to_numpy()


def rule9_low_cvr_channel(
    df: pd.DataFrame, min_clicks: int = 200, max_cvr: float = 0.001
) -> np.ndarray:
    """规则 9：同 channel 点击 ≥200 且 is_attributed 转化率 < max_cvr，标记该渠道全部点击。"""
    grouped = df.groupby("channel", sort=False)["is_attributed"].agg(["size", "mean"])
    qualified = grouped[(grouped["size"] >= min_clicks) & (grouped["mean"] < max_cvr)].index
    return df["channel"].isin(qualified).to_numpy()


def rule10_ip_multi_device(
    df: pd.DataFrame, min_devices: int = 20
) -> np.ndarray:
    """规则 10：同 IP 关联的不同 device 数 ≥20，标记该 IP 全部点击。"""
    grouped = df.groupby("ip", sort=False)["device"].nunique()
    qualified = grouped[grouped >= min_devices].index
    return df["ip"].isin(qualified).to_numpy()


def rule11_ip_multi_app(
    df: pd.DataFrame, min_apps: int = 20
) -> np.ndarray:
    """规则 11：同 IP 关联的不同 app 数 ≥20，标记该 IP 全部点击。"""
    grouped = df.groupby("ip", sort=False)["app"].nunique()
    qualified = grouped[grouped >= min_apps].index
    return df["ip"].isin(qualified).to_numpy()


def rule12_zero_conversion_combo(
    df: pd.DataFrame,
    window_minutes: float = COMBO_WINDOW_MINUTES,
    min_clicks: int = COMBO_MIN_CLICKS,
) -> np.ndarray:
    """
    规则 12：同 IP+device+app 组合在全样本内 is_attributed=1 次数为 0，
    且存在 5 分钟回看窗口点击 ≥10 次；标记满足频次条件的窗口末端点击。
    """
    hit = np.zeros(len(df), dtype=bool)
    window = _window_delta(window_minutes * 60)
    for _, group in df.groupby(["ip", "device", "app"], sort=False):
        if int(group["is_attributed"].sum()) != 0:
            continue
        group = group.sort_values("click_time", kind="mergesort")
        times = group["click_time"].to_numpy()
        idx = group.index.to_numpy()
        left = 0
        for right in range(len(group)):
            while times[right] - times[left] > window:
                left += 1
            if right - left + 1 >= min_clicks:
                hit[idx[right]] = True
    return hit


# ---------------------------------------------------------------------------
# 规则元数据、计算与指标
# ---------------------------------------------------------------------------

RULE_DEFINITIONS: list[dict[str, object]] = [
    {
        "rule_id": 1,
        "rule_name": "同IP 5分钟高频点击",
        "definition": "同 IP 在截至当前点击的 5 分钟窗口内点击 ≥20 次。",
        "hit_logic": "窗口计数≥20，标记窗口末端点击",
        "proxy": "频次型代理；NAT/企业出口、共享 Wi-Fi 可能误伤，需叠加 IP 信誉。",
    },
    {
        "rule_id": 2,
        "rule_name": "同IP+设备多App",
        "definition": "同 IP+device 在 10 分钟内出现 ≥5 个不同 app。",
        "hit_logic": "窗口内不同 app 数≥5，标记窗口末端点击",
        "proxy": "以 ip+device+多 app 代理“同设备多账号/批量注册”；device 实为机型编码，不是唯一设备 ID。",
    },
    {
        "rule_id": 3,
        "rule_name": "同IP+设备多渠道",
        "definition": "同 IP+device 在 10 分钟内出现 ≥5 个不同 channel。",
        "hit_logic": "窗口内不同 channel 数≥5，标记窗口末端点击",
        "proxy": "以多 channel 代理渠道套利/薅羊毛；投放策略与渠道归因会混杂。",
    },
    {
        "rule_id": 4,
        "rule_name": "同IP同秒密集点击",
        "definition": "同 IP 在同一秒内出现 ≥3 次点击。",
        "hit_logic": "同 IP+秒分组计数≥3，整组标记",
        "proxy": "自动化脚本的强信号；日志重复、CDN 重放也可能造成假阳性。",
    },
    {
        "rule_id": 5,
        "rule_name": "同IP点击间隔中位数<1秒",
        "definition": "同 IP 相邻点击间隔的中位数 <1 秒。",
        "hit_logic": "IP 级中位数<1 秒，标记该 IP 全部点击",
        "proxy": "IP 级节奏异常；共享出口会稀释，机器流量会放大。",
    },
    {
        "rule_id": 6,
        "rule_name": "同IP跨App秒级点击",
        "definition": "同 IP 相邻点击跨 app 且间隔 <1 秒的累计次数 ≥10。",
        "hit_logic": "IP 级累计次数≥10，标记该 IP 全部点击",
        "proxy": "批量注册/爬虫的跨 app 切换代理；依赖完整、未抽样的点击序列。",
    },
    {
        "rule_id": 7,
        "rule_name": "同设备多OS指纹异常",
        "definition": "同 device 在 1 小时内出现 ≥3 个不同 os。",
        "hit_logic": "窗口内不同 os 数≥3，标记窗口末端点击",
        "proxy": "以 device 机型编码代理设备指纹，口径最弱；一个机型天然覆盖多个 OS 版本。",
    },
    {
        "rule_id": 8,
        "rule_name": "同IP凌晨点击集中",
        "definition": "同 IP 总点击 ≥50，且 UTC 00:00–05:59 点击占比 ≥50%。",
        "hit_logic": "IP 级双条件满足，标记该 IP 全部点击",
        "proxy": "以凌晨点击占比代理异常时段；海外用户、时区错配会误伤。",
    },
    {
        "rule_id": 9,
        "rule_name": "低转化渠道",
        "definition": "同 channel 点击 ≥200，且 is_attributed 转化率 <0.1%。",
        "hit_logic": "渠道级双条件满足，标记该渠道全部点击",
        "proxy": "渠道级低转化代理作弊；受 app 组合、样本量、归因延迟混杂，本样本严重过宽。",
    },
    {
        "rule_id": 10,
        "rule_name": "同IP多设备",
        "definition": "同 IP 关联的不同 device 数 ≥20。",
        "hit_logic": "IP 级不同 device 数≥20，标记该 IP 全部点击",
        "proxy": "以 IP 关联机型数代理设备农场；机型不是唯一设备，抽样会低估。",
    },
    {
        "rule_id": 11,
        "rule_name": "同IP多App",
        "definition": "同 IP 关联的不同 app 数 ≥20。",
        "hit_logic": "IP 级不同 app 数≥20，标记该 IP 全部点击",
        "proxy": "以 IP 关联 app 数代理批量注册/广撒网；大厂/NAT 出口可能天然多 app。",
    },
    {
        "rule_id": 12,
        "rule_name": "同IP+设备+App零转化高频组合",
        "definition": (
            "同 IP+device+app 组合在全样本内 is_attributed=1 次数为 0，"
            "且 5 分钟内点击 ≥10 次。"
        ),
        "hit_logic": "组合零转化且窗口计数≥10，标记窗口末端点击",
        "proxy": "精度导向组合规则；依赖完整序列与足够长的转化归因窗口。",
    },
]


def compute_all_rules(
    df: pd.DataFrame, logger: RunLogger
) -> tuple[pd.DataFrame, dict[int, np.ndarray]]:
    """按默认阈值计算 12 条规则，并输出 rule_hits.csv。"""
    calculators: dict[int, Callable[[pd.DataFrame], np.ndarray]] = {
        1: rule1_ip_frequency,
        2: rule2_ip_device_apps,
        3: rule3_ip_device_channels,
        4: rule4_same_second,
        5: rule5_ip_median_interval,
        6: rule6_ip_cross_app_rapid,
        7: rule7_device_multi_os,
        8: rule8_ip_night_concentration,
        9: rule9_low_cvr_channel,
        10: rule10_ip_multi_device,
        11: rule11_ip_multi_app,
        12: rule12_zero_conversion_combo,
    }
    total = len(df)
    total_pos = int(df["is_attributed"].sum())
    rows: list[dict[str, object]] = []
    hit_masks: dict[int, np.ndarray] = {}

    for definition in RULE_DEFINITIONS:
        rule_id = int(definition["rule_id"])
        mask = calculators[rule_id](df)
        if len(mask) != total:
            raise ValueError(f"规则 {rule_id} 返回的命中数组长度异常。")
        hit_count = int(mask.sum())
        false_reject_count = int((mask & (df["is_attributed"].to_numpy() == 1)).sum())
        hit_masks[rule_id] = mask
        rows.append(
            {
                "rule_id": rule_id,
                "rule_name": definition["rule_name"],
                "hit_count": hit_count,
                "hit_rate": hit_count / total,
                "false_reject_count": false_reject_count,
                "false_reject_rate": (
                    false_reject_count / total_pos if total_pos else 0.0
                ),
                "pass_count": total - hit_count,
                "pass_rate": 1 - hit_count / total,
            }
        )
        logger.info(
            f"规则 {rule_id:02d} {definition['rule_name']}：命中 {hit_count:,} "
            f"({pct(hit_count / total)})，误拒上限 {false_reject_count:,} "
            f"({pct(false_reject_count / total_pos if total_pos else 0.0)})"
        )

    rule_hits = pd.DataFrame(rows, columns=RULE_HIT_COLUMNS)
    rule_hits["priority"] = rule_hits.apply(assign_priority, axis=1)
    INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)
    # 交付 CSV 严格保留用户指定的 8 个字段；优先级仅用于报告。
    rule_hits[RULE_HIT_COLUMNS].to_csv(
        RULE_HITS_PATH, index=False, encoding="utf-8-sig", float_format="%.8f"
    )
    logger.info(f"已写出：{RULE_HITS_PATH}")
    return rule_hits, hit_masks


def assign_priority(row: pd.Series) -> str:
    """
    规则优先级仅依据本样本的覆盖与正样本触达，不代表永久业务优先级。

    - 高：命中率 0.05%–5%，且误拒率 ≤10%，覆盖可运营、误伤上限较低。
    - 中：命中率 0.005%–0.05% 且误拒率 ≤20%（覆盖偏窄），或 5%–20% 且误拒率 ≤10%（覆盖偏宽）。
    - 低：零命中（本样本无法验证），或命中率 >20%，或误拒率 >20%（过宽/高误伤）。
    """
    if int(row["hit_count"]) == 0:
        return "低"
    hit_rate = float(row["hit_rate"])
    false_reject_rate = float(row["false_reject_rate"])
    if hit_rate > 0.20 or false_reject_rate > 0.20:
        return "低"
    if 0.0005 <= hit_rate <= 0.05 and false_reject_rate <= 0.10:
        return "高"
    if (
        0.00005 <= hit_rate < 0.0005 and false_reject_rate <= 0.20
    ) or (0.05 < hit_rate <= 0.20 and false_reject_rate <= 0.10):
        return "中"
    return "低"


# ---------------------------------------------------------------------------
# 阈值敏感性扫描
# ---------------------------------------------------------------------------


@dataclass
class SensitivitySpec:
    rule_id: int
    window_label: str
    threshold_value: float
    calculator: Callable[[], np.ndarray]
    window_value: float | None = None
    threshold_kind: str = "count"


def build_sensitivity_specs(df: pd.DataFrame) -> list[SensitivitySpec]:
    """构建 7 条规则的阈值网格（46 组）。"""
    specs: list[SensitivitySpec] = []

    # 规则 1：窗口 × 频次
    for window in [3, 5, 10]:
        for threshold in [10, 20, 30]:
            specs.append(
                SensitivitySpec(
                    1,
                    f"{window}min",
                    threshold,
                    lambda w=window, t=threshold: rule1_ip_frequency(df, w, t),
                    window,
                    "同IP窗口点击次数",
                )
            )

    # 规则 2：窗口 × 不同 app 数
    for window in [5, 10, 15]:
        for threshold in [3, 5, 8]:
            specs.append(
                SensitivitySpec(
                    2,
                    f"{window}min",
                    threshold,
                    lambda w=window, t=threshold: rule2_ip_device_apps(df, w, t),
                    window,
                    "不同app数",
                )
            )

    # 规则 4：同秒次数
    for threshold in [2, 3, 5]:
        specs.append(
            SensitivitySpec(
                4,
                "1s",
                threshold,
                lambda t=threshold: rule4_same_second(df, t),
                1,
                "同IP同秒次数",
            )
        )

    # 规则 6：跨 app 间隔 × 累计次数
    for gap in [0.5, 1, 2]:
        for threshold in [5, 10, 15]:
            specs.append(
                SensitivitySpec(
                    6,
                    f"{gap:g}s",
                    threshold,
                    lambda g=gap, t=threshold: rule6_ip_cross_app_rapid(df, g, t),
                    gap,
                    "秒级跨app累计次数",
                )
            )

    # 规则 7：窗口 × 不同 OS 数
    for window in [30, 60, 120]:
        for threshold in [2, 3, 4]:
            specs.append(
                SensitivitySpec(
                    7,
                    f"{window}min",
                    threshold,
                    lambda w=window, t=threshold: rule7_device_multi_os(df, w, t),
                    window,
                    "不同os数",
                )
            )

    # 规则 9：渠道 CVR 阈值（固定点击≥200）
    for threshold in [0.0005, 0.001, 0.002, 0.005]:
        specs.append(
            SensitivitySpec(
                9,
                "全样本",
                threshold,
                lambda t=threshold: rule9_low_cvr_channel(df, 200, t),
                None,
                "渠道CVR上限",
            )
        )

    # 规则 11：IP 关联 app 数
    for threshold in [10, 20, 30]:
        specs.append(
            SensitivitySpec(
                11,
                "全样本",
                threshold,
                lambda t=threshold: rule11_ip_multi_app(df, t),
                None,
                "不同app数",
            )
        )

    return specs


def compute_sensitivity(df: pd.DataFrame, logger: RunLogger) -> pd.DataFrame:
    """执行阈值扫描并写出 threshold_sensitivity.csv。"""
    total = len(df)
    total_pos = int(df["is_attributed"].sum())
    rows: list[dict[str, object]] = []
    for spec in build_sensitivity_specs(df):
        mask = spec.calculator()
        if len(mask) != total:
            raise ValueError(f"敏感性规则 {spec.rule_id} 返回长度异常。")
        hit_count = int(mask.sum())
        false_reject_count = int((mask & (df["is_attributed"].to_numpy() == 1)).sum())
        rows.append(
            {
                "rule_id": spec.rule_id,
                "window_minutes_or_seconds": spec.window_label,
                "threshold_value": spec.threshold_value,
                "hit_rate": hit_count / total,
                "false_reject_rate": (
                    false_reject_count / total_pos if total_pos else 0.0
                ),
                "pass_rate": 1 - hit_count / total,
                # 以下字段不写入 CSV，仅用于报告阅读。
                "_hit_count": hit_count,
                "_false_reject_count": false_reject_count,
                "_threshold_kind": spec.threshold_kind,
                "_window_value": spec.window_value,
            }
        )
    all_columns = SENSITIVITY_COLUMNS + [
        "_hit_count",
        "_false_reject_count",
        "_threshold_kind",
        "_window_value",
    ]
    sensitivity = pd.DataFrame(rows, columns=all_columns)
    INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)
    sensitivity[SENSITIVITY_COLUMNS].to_csv(
        SENSITIVITY_PATH, index=False, encoding="utf-8-sig", float_format="%.8f"
    )
    logger.info(f"已写出：{SENSITIVITY_PATH}（{len(sensitivity)} 组阈值）")
    return sensitivity


# ---------------------------------------------------------------------------
# 报告辅助
# ---------------------------------------------------------------------------


def rule_meta(rule_id: int) -> dict[str, object]:
    return next(d for d in RULE_DEFINITIONS if int(d["rule_id"]) == rule_id)


def enrich(rule_hits: pd.DataFrame) -> pd.DataFrame:
    """把可读定义/代理说明并入规则结果，便于报告生成。"""
    result = rule_hits.copy()
    result["definition"] = result["rule_id"].map(
        lambda x: rule_meta(int(x))["definition"]
    )
    result["hit_logic"] = result["rule_id"].map(
        lambda x: rule_meta(int(x))["hit_logic"]
    )
    result["proxy"] = result["rule_id"].map(lambda x: rule_meta(int(x))["proxy"])
    return result


def priority_counts(rule_hits: pd.DataFrame) -> dict[str, int]:
    return {level: int((rule_hits["priority"] == level).sum()) for level in ["高", "中", "低"]}


def sensitivity_range(
    sensitivity: pd.DataFrame, rule_id: int
) -> tuple[float, float, float, float]:
    subset = sensitivity[sensitivity["rule_id"] == rule_id]
    return (
        float(subset["hit_rate"].min()),
        float(subset["hit_rate"].max()),
        float(subset["false_reject_rate"].min()),
        float(subset["false_reject_rate"].max()),
    )


def fmt_threshold(rule_id: int, value: float, kind: str = "") -> str:
    """把敏感性阈值格式化为业务可读文本。"""
    if rule_id == 9:
        return f"CVR<{value * 100:.2f}%"
    if kind == "不同app数":
        return f"{int(value)} 个app"
    if kind == "不同os数":
        return f"{int(value)} 个OS"
    if kind == "同IP窗口点击次数":
        return f"{int(value)} 次"
    if kind == "同IP同秒次数":
        return f"{int(value)} 次"
    if kind == "秒级跨app累计次数":
        return f"{int(value)} 次"
    return f"{value:g}"


# ---------------------------------------------------------------------------
# 报告一：反作弊规则策略表
# ---------------------------------------------------------------------------


def build_strategy_report(
    df: pd.DataFrame,
    meta: DataMeta,
    rule_hits: pd.DataFrame,
    logger: RunLogger,
) -> None:
    enriched = enrich(rule_hits)
    total = len(df)

    rows = []
    for _, row in enriched.iterrows():
        rows.append(
            [
                int(row["rule_id"]),
                f"**{row['rule_name']}**",
                f"{row['definition']}<br>判定：{row['hit_logic']}",
                str(row["proxy"]),
                num(row["hit_count"]),
                pct(float(row["hit_rate"])),
                num(row["false_reject_count"]),
                pct(float(row["false_reject_rate"])),
                pct(float(row["pass_rate"])),
                row["priority"],
            ]
        )
    table = md_table(
        [
            "ID",
            "规则名称",
            "定义与判定口径",
            "代理口径 / 主要风险",
            "命中数",
            "命中率",
            "误拒数",
            "误拒率<br>（上限）",
            "通过率",
            "优先级",
        ],
        rows,
    )
    high = int((rule_hits["priority"] == "高").sum())
    medium = int((rule_hits["priority"] == "中").sum())
    low = int((rule_hits["priority"] == "低").sum())
    zero = int((rule_hits["hit_count"] == 0).sum())

    content = f"""# 反作弊规则策略表

> **数据来源：TalkingData 公开真实预览样本**
>
> **真实性标注：真实数据 100%；合成/虚构数据 0%。本报告未使用任何合成样本。**
>
> 样本文件：`00_原始数据/train_sample.csv`；样本量 **{num(total)}**；正样本 **{num(meta.positive_count)}**（{pct(meta.positive_rate, 6)}）；时间范围 {meta.date_min} – {meta.date_max}。

## 1. 指标与判定口径

| 指标 | 定义 | 本报告中的解释 |
| --- | --- | --- |
| 命中率 | 规则命中样本数 ÷ 总样本数 | 规则的覆盖范围；不是准确率，也不是欺诈召回率。 |
| 误拒率（代理上限） | 命中样本中 `is_attributed=1` 的数量 ÷ 全部 `is_attributed=1` 的数量 | **可能误伤转化的上限估计**。规则命中不等于最终拒绝；没有人工复核、申诉和真实欺诈标签，无法得到严格误拒率。 |
| 通过率 | 1 − 命中率 | 未被该规则触发的样本占比。 |
| 命中数 | 规则判定的样本行数 | 同一行可以同时命中多条规则，不能把 12 条规则命中数直接相加当作去重人数。 |

**统一实现口径：**

1. 所有时间窗口都是“截至当前点击、包含当前点击”的回看窗口；条件成立时标记窗口末端的当前点击。
2. IP/设备/渠道级汇总规则命中后，标记该实体的全部点击。
3. `click_time` 按 UTC 解释；规则 8 的“UTC 0–5 点”实现为 **00:00–05:59**（`hour < 6`），并要求凌晨点击占比 **≥50%**。
4. `device` 是设备机型编码，不是唯一设备 ID；`os` 是系统版本编码。所有“同设备”规则都只能算弱代理。
5. 规则 12 的“零转化”按组合在**全样本**内 `is_attributed=1` 的次数为 0 判断，频次按 5 分钟回看窗口判断。

## 2. 12 条规则策略表

{table}

**优先级分布：** 高 {high} 条 / 中 {medium} 条 / 低 {low} 条；样本内零命中 {zero} 条。

## 3. 优先级判定规则

| 优先级 | 判定条件（仅基于本样本覆盖与正样本触达） | 运营含义 |
| --- | --- | --- |
| 高 | 命中率 0.05%–5%，误拒率 ≤10% | 覆盖可运营，且可能误伤转化的上限较低，可优先进入影子模式/人工复核。 |
| 中 | 命中率 0.005%–0.05% 且误拒率 ≤20%；或命中率 5%–20% 且误拒率 ≤10% | 覆盖偏窄或偏宽，需要补充证据或分群后再用。 |
| 低 | 零命中；或命中率 >20%；或误拒率 >20% | 本样本无法验证，或规则过宽、误伤上限过高，不应直接上线。 |

> 优先级是**本样本上的运营排序**，不是规则永久好坏。零命中可能来自随机抽样把高频序列“抽稀”，也可能来自阈值与业务不匹配；需要全量未抽样日志复核。

## 4. 策略解读

- **可优先复核：** 规则 2、3 命中率分别为 {pct(float(rule_hits.loc[rule_hits.rule_id == 2, "hit_rate"].iloc[0]))}、{pct(float(rule_hits.loc[rule_hits.rule_id == 3, "hit_rate"].iloc[0]))}，样本内未触达任何转化正样本，适合作为低容量人工复核队列；但不能据此宣称已抓到真实欺诈。
- **需要谨慎：** 规则 11 覆盖 {pct(float(rule_hits.loc[rule_hits.rule_id == 11, "hit_rate"].iloc[0]))} 的流量，触达 {num(int(rule_hits.loc[rule_hits.rule_id == 11, "false_reject_count"].iloc[0]))} 个正样本，属于“有信号但偏宽”的规则，应叠加 app/渠道/时间分群。
- **不建议直接上线：** 规则 7 命中率 {pct(float(rule_hits.loc[rule_hits.rule_id == 7, "hit_rate"].iloc[0]))}、规则 9 命中率 {pct(float(rule_hits.loc[rule_hits.rule_id == 9, "hit_rate"].iloc[0]))}，接近全量拦截；且规则 7 的 `device` 只是机型，代理口径不成立。
- **本样本零命中：** 规则 {", ".join(str(int(x)) for x in rule_hits.loc[rule_hits.hit_count == 0, "rule_id"])}。其中 1/4/6/12 依赖高频或同秒序列，100,000 行随机抽样会显著抽稀这些模式；零命中不能直接推导为规则无效，但也不能作为上线依据。

## 5. 使用边界

本策略表是**规则测算与策略设计练习**，不是生产欺诈损失承诺。上线前至少需要：未抽样点击序列、真实欺诈处置标签、人工复核结果、渠道成本、申诉数据和按天/渠道的稳定性评估。
"""
    STRATEGY_REPORT_PATH.write_text(content, encoding="utf-8", newline="\n")
    logger.info(f"已写出：{STRATEGY_REPORT_PATH}")


# ---------------------------------------------------------------------------
# 报告二：阈值调优记录
# ---------------------------------------------------------------------------


def build_tuning_report(
    df: pd.DataFrame,
    meta: DataMeta,
    rule_hits: pd.DataFrame,
    sensitivity: pd.DataFrame,
    logger: RunLogger,
) -> None:
    total = len(df)
    total_pos = meta.positive_count

    tuned_ids = [1, 2, 4, 6, 7, 9, 11]
    specs = {
        1: ("窗口 × 同 IP 点击次数", "窗口", "次"),
        2: ("窗口 × 不同 app 数", "窗口", "个 app"),
        4: ("同 IP 同秒次数", "固定 1 秒", "次"),
        6: ("跨 app 间隔 × 累计次数", "间隔", "次"),
        7: ("窗口 × 不同 OS 数", "窗口", "个 OS"),
        9: ("渠道 CVR 阈值（固定点击≥200）", "全样本", "CVR 上限"),
        11: ("IP 关联不同 app 数", "全样本", "个 app"),
    }

    summary_rows = []
    detail_sections: list[str] = []
    for rule_id in tuned_ids:
        subset = sensitivity[sensitivity["rule_id"] == rule_id].copy()
        hit_min, hit_max, fr_min, fr_max = sensitivity_range(sensitivity, rule_id)
        grid_name = specs[rule_id][0]
        if hit_max == 0:
            observation = "全网格零命中，样本内地板效应，无法识别拐点"
        elif hit_max < 0.0005:
            observation = "近零命中地板，调参信息量极低"
        elif hit_min >= 0.80:
            observation = "全网格高覆盖/近饱和，代理失效"
        else:
            observation = "阈值变化可改变覆盖，需结合审核产能选点"
        summary_rows.append(
            [
                f"规则 {rule_id}",
                grid_name,
                f"{pct(hit_min)}–{pct(hit_max)}",
                f"{pct(fr_min)}–{pct(fr_max)}",
                observation,
            ]
        )

        table_rows = []
        for _, row in subset.iterrows():
            table_rows.append(
                [
                    row["window_minutes_or_seconds"],
                    fmt_threshold(
                        rule_id,
                        float(row["threshold_value"]),
                        str(row["_threshold_kind"]),
                    ),
                    pct(float(row["hit_rate"])),
                    pct(float(row["false_reject_rate"])),
                    pct(float(row["pass_rate"])),
                ]
            )
        detail_sections.append(
            f"""### 规则 {rule_id}：{rule_meta(rule_id)['rule_name']}

**网格：** {grid_name}。

{md_table(["窗口", "阈值", "命中率", "误拒率（上限）", "通过率"], table_rows)}

{threshold_comment(rule_id, subset, total, total_pos)}
"""
        )

    summary_table = md_table(
        ["规则", "扫描网格", "命中率范围", "误拒率范围", "观测"],
        summary_rows,
    )
    r2_max_fr = float(
        sensitivity.loc[sensitivity["rule_id"] == 2, "false_reject_rate"].max()
    )
    detail_block = "\n".join(detail_sections)

    content = f"""# 阈值调优记录

> **数据来源：TalkingData 公开真实预览样本（真实数据 100%，合成数据 0%）**
>
> 样本量 {num(total)}；正样本 {num(total_pos)}；本文件所有比率均以该样本为分母。阈值扫描共 {len(sensitivity)} 组，覆盖 7 条规则。

## 1. 先明确：阈值方向与权衡

> **权衡结论（必读）：在本报告“阈值数值上调 = 放宽”的记录口径下：阈值放宽 → 命中率下降、误拒率下降；阈值收紧 → 命中率上升、误拒率上升。**
>
> 该句描述的是数值阈值与命中量的机械关系，不代表风险策略变宽松。对“时间窗口”参数方向相反：窗口变长是放宽时间条件，命中率与误拒率会同时上升；窗口变短则同时下降。

更完整的业务表述应是：

- **次数/数量/CVR 类阈值**：阈值调高 → 更多样本被放过 → 命中率下降、误拒率下降、通过率上升；阈值调低 → 命中率上升、误拒率上升、通过率下降。
- **时间窗口**：窗口调长 → 更多样本被覆盖 → 命中率上升、误拒率上升、通过率下降；窗口调短 → 反之。
- **代价不是线性的**：覆盖变大时，新增命中往往以负样本为主，误拒率可能上升得比命中率慢；但当规则代理失效时，会出现“高命中 + 高误拒”的近饱和状态（本样本的规则 7、9）。

## 2. 调优总览

{summary_table}

## 3. 逐规则阈值网格

{detail_block}

## 4. 推荐阈值与理由

{recommendation_table(rule_hits)}

## 5. 调优结论

1. **规则 1、4、6 在本样本只有“近零命中地板”**：规则 6 全网格零命中；规则 1 仅在 10 分钟/10 次时命中 2 条；规则 4 仅在门槛降到 2 次时命中 46 条。三者的可调信息量都极低，不能据此选择“最优阈值”，只能保留业务默认值，等待未抽样序列复核。
2. **规则 2 的覆盖随窗口变长、app 数阈值降低而上升**，默认 10 分钟/5 个 app 未触达正样本，但放宽到 15 分钟/3 个 app 时误拒率升至 {pct(r2_max_fr)}；它适合做小容量复核，不适合承担主要拦截量。
3. **规则 7 在 30–120 分钟、2–4 个 OS 的网格内均接近全量命中**，不是阈值选点问题，而是 `device` 为机型编码导致的代理失效；继续调阈值没有意义。
4. **规则 9 没有安全拐点**：CVR 阈值从 0.05% 放宽到 0.5%，覆盖始终处于高位，且正样本触达很低；渠道级 CVR 直接用于拦截会把大量正常低转化渠道一起卷入。
5. **规则 11 是唯一可通过阈值明显换取覆盖的规则**：20→30 个 app 会降低覆盖，也会减少正样本触达；如果审核产能有限，优先用 30 个 app 做初筛，20 个 app 作为放宽档。
"""
    TUNING_REPORT_PATH.write_text(content, encoding="utf-8", newline="\n")
    logger.info(f"已写出：{TUNING_REPORT_PATH}")


def threshold_comment(
    rule_id: int, subset: pd.DataFrame, total: int, total_pos: int
) -> str:
    """为单条规则的敏感性表生成动态解读。"""
    hit_min, hit_max, fr_min, fr_max = (
        float(subset["hit_rate"].min()),
        float(subset["hit_rate"].max()),
        float(subset["false_reject_rate"].min()),
        float(subset["false_reject_rate"].max()),
    )
    if rule_id == 1:
        nonzero = subset[subset["_hit_count"] > 0]
        if nonzero.empty:
            detail = "9 组阈值全部零命中"
        else:
            parts = [
                f"{row['window_minutes_or_seconds']} 窗口 / {int(row['threshold_value'])} 次"
                f"（{int(row['_hit_count'])} 条，{pct(float(row['hit_rate']))}）"
                for _, row in nonzero.iterrows()
            ]
            detail = "9 组中仅 " + "、".join(parts) + "，其余组合均为 0"
        most_hits = int(subset["_hit_count"].max())
        return (
            f"**解读：** {detail}。即使把窗口拉到 10 分钟、门槛降到 10 次，也只有 "
            f"{most_hits} 条命中；说明该随机样本中同 IP 高频序列被严重抽稀，调参信息量极低。"
            "推荐保留 5 分钟/20 次作为待验证基线，不要用本表证明规则无效或有效。"
        )
    if rule_id == 2:
        max_row = subset.loc[subset["hit_rate"].idxmax()]
        default_row = subset[
            (subset["window_minutes_or_seconds"] == "10min")
            & (subset["threshold_value"] == 5)
        ].iloc[0]
        return (
            f"**解读：** 命中率在 {pct(hit_min)}–{pct(hit_max)} 之间，误拒率在 "
            f"{pct(fr_min)}–{pct(fr_max)} 之间。窗口越长、app 数阈值越低，覆盖越大；"
            f"最宽组合（{max_row['window_minutes_or_seconds']} / {int(max_row['threshold_value'])} 个 app）"
            f"把误拒率推到 {pct(float(max_row['false_reject_rate']))}。"
            f"默认 10 分钟/5 个 app 命中 {int(default_row['_hit_count'])} 条且误拒率为 0，"
            "适合低容量复核；但不能把“默认点零误拒”外推为整个网格零误伤。"
        )
    if rule_id == 4:
        nonzero = subset[subset["_hit_count"] > 0]
        if nonzero.empty:
            detail = "三档阈值均零命中"
        else:
            detail = "；".join(
                f"阈值 {int(row['threshold_value'])} 次：命中 {int(row['_hit_count'])} 条"
                f"（{pct(float(row['hit_rate']))}）"
                for _, row in nonzero.iterrows()
            )
        most_hits = int(subset["_hit_count"].max())
        return (
            f"**解读：** {detail}。把同秒门槛从 3 次放宽到 2 次，也只有 {most_hits} 条命中，"
            "仍不足 0.05%；100,000 行随机抽样把同秒重复点击抽散，规则 4 在本样本只能算"
            "“近零命中地板”，生产中应使用未抽样的原始点击流重新验证。"
        )
    if rule_id == 6:
        return (
            "**解读：** 9 组网格全部零命中。跨 app、<1 秒的连续对在随机样本中几乎不存在；"
            "推荐保留 1 秒/10 次默认值，并把“完整序列”列为上线前置条件。"
        )
    if rule_id == 7:
        return (
            f"**解读：** 所有组合命中率 {pct(hit_min)}–{pct(hit_max)}，误拒率 "
            f"{pct(fr_min)}–{pct(fr_max)}，接近全量拦截。不是阈值太松，而是 `device` "
            "是机型编码，同一机型天然出现多个 OS 版本。该规则应停用或改用真实设备指纹 ID。"
        )
    if rule_id == 9:
        return (
            f"**解读：** 4 档 CVR 阈值的命中率 {pct(hit_min)}–{pct(hit_max)}，误拒率 "
            f"{pct(fr_min)}–{pct(fr_max)}。渠道级转化率受 app 组合与样本量混杂，"
            "且整体正样本率仅 0.227%，0.1% 的绝对阈值已接近基线；没有可用的保守拐点。"
        )
    if rule_id == 11:
        return (
            f"**解读：** 阈值 10→30 个 app 时，命中率由 {pct(hit_max)} 降至 {pct(hit_min)}，"
            f"误拒率由 {pct(fr_max)} 降至 {pct(fr_min)}。这是本样本中方向最清晰、可运营性最好的一条；"
            "但 `device`/`ip` 仍是弱标识，需叠加注册与安装行为。"
        )
    return ""


def recommendation_table(rule_hits: pd.DataFrame) -> str:
    """推荐阈值表（数字由主结果动态填入）。"""
    rh = rule_hits.set_index("rule_id")

    def metric(rule_id: int, col: str) -> str:
        value = rh.loc[rule_id, col]
        if col.endswith("rate"):
            return pct(float(value))
        return num(int(value))

    rows = [
        [
            "1",
            "5 分钟 / 20 次",
            "保留业务基线，不作样本内最优结论",
            f"命中 {metric(1, 'hit_count')}，误拒上限 {metric(1, 'false_reject_count')}；9 组网格仅 10 分钟/10 次命中 2 条，需未抽样序列复核。",
        ],
        [
            "2",
            "10 分钟 / 5 个 app",
            "低容量人工复核",
            f"命中 {metric(2, 'hit_count')}（{metric(2, 'hit_rate')}），误拒率 {metric(2, 'false_reject_rate')}；覆盖小、可解释，适合影子模式。",
        ],
        [
            "3",
            "10 分钟 / 5 个 channel",
            "与规则 2 并列复核",
            f"命中 {metric(3, 'hit_count')}（{metric(3, 'hit_rate')}），误拒率 {metric(3, 'false_reject_rate')}；渠道维度需排除投放策略导致的天然多 channel。",
        ],
        [
            "4",
            "同秒 / 3 次",
            "保留默认值",
            "默认 3 次零命中；放宽到 2 次仅 46 条（0.0460%）且无正样本，仍不可验证；生产环境必须用原始流。",
        ],
        [
            "5",
            "中位间隔 <1 秒",
            "保留默认值",
            f"命中 {metric(5, 'hit_count')}（{metric(5, 'hit_rate')}），覆盖极窄；可作为辅助证据而非独立拦截。",
        ],
        [
            "6",
            "间隔 <1 秒 / 10 次",
            "保留默认值",
            "全网格零命中；依赖完整序列，本样本不可验证。",
        ],
        [
            "7",
            "停用（原 60 分钟 / 3 个 OS）",
            "代理失效，不建议上线",
            f"命中 {metric(7, 'hit_count')}（{metric(7, 'hit_rate')}），误拒率 {metric(7, 'false_reject_rate')}；接近全量，且 device 是机型不是唯一设备。",
        ],
        [
            "8",
            "UTC 00:00–05:59 占比 ≥50% 且总量 ≥50",
            "保留观察，不直接拦截",
            f"命中 {metric(8, 'hit_count')}；本样本无 IP 同时满足总量与凌晨集中条件。",
        ],
        [
            "9",
            "停用（原 CVR<0.1% 且点击≥200）",
            "渠道级代理过宽",
            f"命中 {metric(9, 'hit_count')}（{metric(9, 'hit_rate')}），误拒率 {metric(9, 'false_reject_rate')}；会卷入绝大多数流量。",
        ],
        [
            "10",
            "20 个 device",
            "保留观察，需真实设备 ID",
            f"命中 {metric(10, 'hit_count')}；用机型数代替设备数，口径不成立。",
        ],
        [
            "11",
            "30 个 app（初筛）/ 20 个 app（放宽）",
            "按审核产能选点",
            f"20 个 app：命中 {metric(11, 'hit_count')}（{metric(11, 'hit_rate')}），误拒率 {metric(11, 'false_reject_rate')}；30 个 app 覆盖更低，适合小产能。",
        ],
        [
            "12",
            "5 分钟 / 10 次 + 组合零转化",
            "保留为高精度候选，待全量验证",
            f"命中 {metric(12, 'hit_count')}；组合条件理论上精度高，但随机样本中无满足组合。",
        ],
    ]
    return md_table(["规则", "推荐阈值", "使用方式", "理由（本样本）"], rows)


# ---------------------------------------------------------------------------
# 报告三：策略效果复盘报告
# ---------------------------------------------------------------------------


def build_review_report(
    df: pd.DataFrame,
    meta: DataMeta,
    rule_hits: pd.DataFrame,
    sensitivity: pd.DataFrame,
    hit_masks: dict[int, np.ndarray],
    logger: RunLogger,
) -> None:
    total = len(df)
    total_pos = meta.positive_count
    union_mask = np.logical_or.reduce([hit_masks[i] for i in range(1, 13)])
    union_hits = int(union_mask.sum())
    union_fr = int((union_mask & (df["is_attributed"].to_numpy() == 1)).sum())
    union_rate = union_hits / total
    union_fr_rate = union_fr / total_pos if total_pos else 0.0

    avg_hit = float(rule_hits["hit_rate"].mean())
    avg_fr = float(rule_hits["false_reject_rate"].mean())
    avg_pass = float(rule_hits["pass_rate"].mean())
    high, medium, low = (
        int((rule_hits["priority"] == "高").sum()),
        int((rule_hits["priority"] == "中").sum()),
        int((rule_hits["priority"] == "低").sum()),
    )
    zero_rules = ", ".join(
        str(int(x)) for x in rule_hits.loc[rule_hits["hit_count"] == 0, "rule_id"]
    )

    summary_rows = []
    for _, row in rule_hits.iterrows():
        summary_rows.append(
            [
                int(row["rule_id"]),
                row["rule_name"],
                num(int(row["hit_count"])),
                pct(float(row["hit_rate"])),
                num(int(row["false_reject_count"])),
                pct(float(row["false_reject_rate"])),
                pct(float(row["pass_rate"])),
                row["priority"],
            ]
        )
    summary_table = md_table(
        ["ID", "规则", "命中数", "命中率", "误拒数", "误拒率", "通过率", "优先级"],
        summary_rows,
    )

    r2 = rule_hits.set_index("rule_id").loc[2]
    r3 = rule_hits.set_index("rule_id").loc[3]
    r5 = rule_hits.set_index("rule_id").loc[5]
    r7 = rule_hits.set_index("rule_id").loc[7]
    r9 = rule_hits.set_index("rule_id").loc[9]
    r11 = rule_hits.set_index("rule_id").loc[11]

    # 规则 2/3 的并集，避免重复计算同一行。
    pair_mask = hit_masks[2] | hit_masks[3]
    pair_hits = int(pair_mask.sum())
    pair_fr = int((pair_mask & (df["is_attributed"].to_numpy() == 1)).sum())

    # 规则 7/9 的并集用于说明“组合拦截”的过宽程度。
    broad_mask = hit_masks[7] | hit_masks[9]
    broad_hits = int(broad_mask.sum())
    broad_fr = int((broad_mask & (df["is_attributed"].to_numpy() == 1)).sum())

    hit_min_r1, hit_max_r1, _, _ = sensitivity_range(sensitivity, 1)
    hit_min_r2, hit_max_r2, _, _ = sensitivity_range(sensitivity, 2)
    hit_min_r7, hit_max_r7, fr_min_r7, fr_max_r7 = sensitivity_range(sensitivity, 7)
    hit_min_r9, hit_max_r9, fr_min_r9, fr_max_r9 = sensitivity_range(sensitivity, 9)
    hit_min_r11, hit_max_r11, fr_min_r11, fr_max_r11 = sensitivity_range(sensitivity, 11)
    r1_nonzero = sensitivity[
        (sensitivity["rule_id"] == 1) & (sensitivity["_hit_count"] > 0)
    ]
    r4_nonzero = sensitivity[
        (sensitivity["rule_id"] == 4) & (sensitivity["_hit_count"] > 0)
    ]
    r1_detail = "、".join(
        f"{row['window_minutes_or_seconds']}/{int(row['threshold_value'])} 次"
        f"（{int(row['_hit_count'])} 条）"
        for _, row in r1_nonzero.iterrows()
    )
    r4_detail = "、".join(
        f"阈值 {int(row['threshold_value'])} 次（{int(row['_hit_count'])} 条）"
        for _, row in r4_nonzero.iterrows()
    )
    r2_max_fr = float(
        sensitivity.loc[sensitivity["rule_id"] == 2, "false_reject_rate"].max()
    )

    content = f"""# 策略效果复盘报告

> **真实性标注（醒目）：真实数据 100.0%（{num(total)}/{num(total)} 行）；合成/虚构数据 0.0%。**
>
> **数据来源：TalkingData 公开真实预览样本。** 本报告没有生成或混入合成样本。
>
> 文件：`00_原始数据/train_sample.csv`；大小 {num(meta.file_size)} bytes；SHA256 `{meta.sha256}`。

---

## 一、数据来源与真实性标注

### 1.1 真实性比例

| 项目 | 数值 | 说明 |
| --- | --- | --- |
| 真实样本占比 | **100.0%** | 全部 {num(total)} 行来自公开 TalkingData 预览文件。 |
| 合成/虚构样本占比 | **0.0%** | 未使用兜底合成数据。 |
| 正样本数 / 正样本率 | {num(meta.positive_count)} / {pct(meta.positive_rate, 6)} | `is_attributed=1` 为点击后下载归因。 |
| 时间范围 | {meta.date_min} – {meta.date_max} | `click_time` 为 UTC。 |

### 1.2 下载与选源记录（透明披露）

| 顺序 | 地址 | 结果 | 处理 |
| --- | --- | --- | --- |
| 1 | `raw.githubusercontent.com/tobegit3hub/OpenMLDB/.../train_sample.csv` | HTTP 200，397,110 bytes，10,000 行，但**缺少 `attributed_time`** | 该镜像只是原数据前 10,000 行，无法满足 8 字段完整校验，未作为最终数据。 |
| 2 | `raw.githubusercontent.com/Coqueiro/.../data/train_sample.csv` | HTTP 404 | 跳过。 |
| 3 | `raw.githubusercontent.com/Atashnezhad/Fraud_Detection_Pyspark/master/Dataset/train_sample.csv` | HTTP 200，**4,076,438 bytes，100,000 行，8 字段齐全** | 采用；其文件大小与 Kaggle 原版 `train_sample.csv` 的 4.08MB 预览口径一致。 |

最终采用直链：`{DATA_SOURCE_URL}`

**结论：** 最终数据是公开真实数据，不是按兜底逻辑生成的合成数据。规则 1/4/6 等零命中，主要应按“随机抽样的序列稀疏性”解释，而不是伪造正样本去凑命中。

### 1.3 数据质量摘要

- 8 个字段齐全：`ip, app, device, os, channel, click_time, attributed_time, is_attributed`。
- 正样本 `attributed_time` 完整数：{num(meta.positive_with_attributed_time)}/{num(meta.positive_count)}，符合“转化才有归因时间”的预期。
- 关键字段缺失：0；重复行：{num(meta.duplicate_rows)}。
- 唯一值：IP {num(meta.unique_ips)}、device {num(meta.unique_devices)}、app {num(meta.unique_apps)}、channel {num(meta.unique_channels)}、os {num(meta.unique_os)}。
- **关键限制：** `device` 是机型编码（如 iPhone 型号），不是唯一设备 ID；这直接决定了规则 7/10 的代理强度。

---

## 二、12 条规则的整体命中率、误拒率、通过率

### 2.1 总体口径

单条规则指标见下表。由于同一行可被多条规则命中，**不能把 12 条命中数相加**；整体另给“规则并集”和“简单平均”两种口径。

| 整体口径 | 命中数 | 命中率 | 误拒数 | 误拒率（上限） | 通过率 |
| --- | --- | --- | --- | --- | --- |
| 12 条规则并集（任一条命中） | {num(union_hits)} | {pct(union_rate)} | {num(union_fr)} | {pct(union_fr_rate)} | {pct(1 - union_rate)} |
| 12 条规则简单平均 | — | {pct(avg_hit)} | — | {pct(avg_fr)} | {pct(avg_pass)} |

- 优先级分布：**高 {high} 条 / 中 {medium} 条 / 低 {low} 条**。
- 样本内零命中规则：**{zero_rules}**（共 {len(zero_rules.split(',')) if zero_rules else 0} 条）。
- 并集几乎覆盖全量，是规则 7 与规则 9 的高覆盖叠加所致，不代表 12 条规则都有用；必须看单规则。

### 2.2 单规则汇总

{summary_table}

### 2.3 直接读出的三个事实

1. **覆盖极不均衡：** 规则 7 命中 {pct(float(r7['hit_rate']))}、规则 9 命中 {pct(float(r9['hit_rate']))}；规则 2、3、5 的命中率都低于 0.2%。
2. **误伤上限差异大：** 规则 7 触达 {num(int(r7['false_reject_count']))}/{num(total_pos)} 个正样本（{pct(float(r7['false_reject_rate']))}），规则 9 触达 {num(int(r9['false_reject_count']))}/{num(total_pos)}（{pct(float(r9['false_reject_rate']))}）；规则 2、3、5 为 0。
3. **零命中不等于无价值：** {zero_rules} 号规则在本样本全部为 0，其中 1/4/6/12 依赖高频、同秒或完整序列；随机抽样会系统性低估这些规则，必须用未抽样日志复核。

---

## 三、阈值敏感性核心发现

1. **规则 1、4、6 呈现“近零命中地板”，不是调参能解决的问题。** 规则 1 的 9 组网格命中率 {pct(hit_min_r1)}–{pct(hit_max_r1)}，仅 {r1_detail}；规则 4 仅有{r4_detail}，其余为 0；规则 6 的 9 组全为 0。100,000 行随机样本把短时间内的高频点击抽散，时间窗口类规则失去可辨识性。
2. **规则 2 的覆盖对窗口和 app 数敏感，但扩大覆盖会带来误伤。** 网格命中率 {pct(hit_min_r2)}–{pct(hit_max_r2)}；默认 10 分钟/5 个 app 的误拒率为 0，但放宽到更长的窗口或更低的 app 数阈值后，误拒率最高升至 {pct(r2_max_fr)}。它更适合“小队列复核”，而不是承担大规模拦截。
3. **规则 7 在所有阈值下都接近饱和，属于代理失效。** 30–120 分钟、2–4 个 OS 的 9 组组合命中率 {pct(hit_min_r7)}–{pct(hit_max_r7)}，误拒率 {pct(fr_min_r7)}–{pct(fr_max_r7)}。根因是 `device` 表示机型而非唯一设备，同机型出现多个 OS 版本是正常现象，继续调阈值没有业务意义。
4. **规则 9 没有安全拐点。** CVR 阈值从 0.05% 到 0.5% 的 4 档命中率 {pct(hit_min_r9)}–{pct(hit_max_r9)}，误拒率 {pct(fr_min_r9)}–{pct(fr_max_r9)}；渠道级低转化率被 app 组合和样本量严重混杂，不能直接作为拦截条件。
5. **规则 11 是唯一可用阈值换覆盖的规则。** 10→30 个 app 时命中率 {pct(hit_max_r11)}→{pct(hit_min_r11)}，误拒率 {pct(fr_max_r11)}→{pct(fr_min_r11)}；若审核产能有限，30 个 app 的初筛档更稳，20 个 app 作为放宽档。

---

## 四、拦截收益 vs 误伤成本的权衡结论

### 4.1 先说明“收益”在本数据里只能怎么算

TalkingData 没有“真实欺诈”标签，只有 `is_attributed`（是否下载归因）。因此本报告**不能**计算真实拦截收益、资损下降或 ROI。可计算的代理只有：

- **疑似拦截量 / 复核工作量**：规则命中数（可能包含大量正常点击）。
- **可能误伤转化的上限**：命中样本中 `is_attributed=1` 的数量 ÷ 全部正样本。
- **覆盖成本**：通过率下降意味着更多流量进入复核/拦截，运营成本上升。

### 4.2 具体数字对比

| 方案 | 命中/复核量 | 占全量 | 可能触达正样本 | 正样本误伤上限 | 判断 |
| --- | --- | --- | --- | --- | --- |
| 规则 2 + 3 并集 | {num(pair_hits)} | {pct(pair_hits / total)} | {num(pair_fr)} | {pct(pair_fr / total_pos if total_pos else 0)} | 体量小、可人工复核；但样本内未捕获转化，无法证明收益。 |
| 规则 11（20 app） | {num(int(r11['hit_count']))} | {pct(float(r11['hit_rate']))} | {num(int(r11['false_reject_count']))} | {pct(float(r11['false_reject_rate']))} | 体量偏大；误伤上限低但非零，需要分群。 |
| 规则 9（CVR<0.1%） | {num(int(r9['hit_count']))} | {pct(float(r9['hit_rate']))} | {num(int(r9['false_reject_count']))} | {pct(float(r9['false_reject_rate']))} | 85% 流量进入复核，运营不可承受；误伤上限虽低，但绝对正样本触达不为 0。 |
| 规则 7（60 分钟/3 OS） | {num(int(r7['hit_count']))} | {pct(float(r7['hit_rate']))} | {num(int(r7['false_reject_count']))} | {pct(float(r7['false_reject_rate']))} | 接近全量拦截，误伤上限极高，不可用。 |
| 规则 7 + 9 并集 | {num(broad_hits)} | {pct(broad_hits / total)} | {num(broad_fr)} | {pct(broad_fr / total_pos if total_pos else 0)} | 进一步证明“宽规则叠加”只会扩大复核池，不产生可用策略。 |

### 4.3 结论

- **本样本不支持“大范围拦截”策略。** 规则 7/9 的覆盖分别达到 {pct(float(r7['hit_rate']))} 和 {pct(float(r9['hit_rate']))}，并集 {pct(broad_hits / total)}；在没有真实欺诈标签的情况下，这种覆盖更像“把绝大多数流量送审”，不是精准反作弊。
- **可落地的是“窄规则 + 人工复核”。** 规则 2+3 并集仅 {num(pair_hits)} 条（{pct(pair_hits / total)}），且样本内未触达正样本，适合作为低成本影子规则；但它是否真的抓到欺诈，仍需人工标注验证。
- **规则 11 只能作为分层信号。** 20 个 app 覆盖 {pct(float(r11['hit_rate']))}，高于规则 2/3 两个数量级；若直接拦截，会显著增加复核成本。建议把规则 11 与 channel、app 集中度、注册行为组合后再评估。
- **规则 5 覆盖极窄（{num(int(r5['hit_count']))} 条，{pct(float(r5['hit_rate']))}），不能单独承担拦截。** 它可以作为其他规则的辅助证据。
- **收益侧目前是空白，不是正收益。** 由于缺少欺诈处置标签，任何“拦截收益”数字都会是臆造；本报告只报告可复核的覆盖与误伤上限。

---

## 五、代理口径与局限性

1. **TalkingData 是编码数据，没有真实账号 ID。** “同设备多账号/批量注册”只能用 `ip + device + 多 app` 代理；同一 IP 可能是 NAT/企业出口/校园网，多 app 也可能来自正常用户。
2. **`device` 不是唯一设备 ID，而是设备机型编码。** 因此规则 7“同 device 多 OS”和规则 10“同 IP 多 device”都不能等同于真实设备指纹或设备农场识别；规则 7 在本样本接近全量命中，已经证明该代理不可用。
3. **误拒率是上限估计，不是真实误拒率。** 本报告把“命中样本中的 `is_attributed=1`”全部视为可能被误伤的转化；真实业务中规则命中通常先进入复核，只有最终拒绝且用户申诉/确认后才算误拒。该分母是全部正样本，因此是保守上限。
4. **没有真实欺诈标签。** `is_attributed=0` 不等于欺诈；它可能只是未下载、归因丢失或跨设备转化。规则命中也不等于欺诈确认。因此不能计算 precision/recall/AUC 或资损收益。
5. **随机抽样破坏序列密度。** 100,000 行来自更大规模点击流的随机预览；同一 IP 的连续点击被抽稀，规则 1/4/6/12 会系统性低估。全量未抽样日志上的命中率可能显著不同。
6. **渠道 CVR 受混杂影响。** 不同 channel 的 app 组合、地域、投放目的、归因窗口不同；`<0.1%` 的绝对阈值又接近整体 0.227% 的基线，容易把正常低转化渠道一并标记。
7. **规则 8 的“集中”缺少原生定义。** 本项目显式采用“UTC 00:00–05:59 占比 ≥50% 且总点击 ≥50”；换一个占比阈值，结果会变化。
8. **时间边界和归因延迟。** 所有窗口按 `click_time` 回看，未考虑点击到下载的延迟；规则 12 的“零转化”在全样本上判断，生产化时会引入未来信息，需要改成历史窗口内的已知转化状态。

---

## 六、迁移到真实业务的建议

### 6.1 建议补充的字段

| 字段类别 | 具体字段 | 用途 |
| --- | --- | --- |
| 账号/设备标识 | 账号 ID、真实设备指纹 ID、IDFA/OAID、安装 ID | 替代 ip+机型弱代理，直接识别多账号/设备农场。 |
| 行为序列 | 未抽样的点击流、页面停留、安装/激活/注册、首次打开 | 计算真实频率、节奏、跨 app 切换与转化路径。 |
| 归因与成本 | 渠道成本、展示/点击/安装/付费、归因窗口、退款/拒付 | 计算真实 ROI、拦截收益与渠道质量。 |
| 风险标签 | 人工复核结论、封禁/申诉、黑名单、IP 信誉、代理/VPN 标记 | 计算 precision/recall、真实误拒与召回。 |
| 设备环境 | OS 版本、机型、传感器/模拟器信号、Root/越狱、设备完整性 | 替代“同机型多 OS”这类无效代理。 |
| 时间与地域 | 请求时区、GPS/注册地、ASN、运营商 | 解释凌晨集中、跨境流量，降低时区误伤。 |

### 6.2 下一步动作（按优先级）

1. **先做数据底座，不急着上线规则。** 取 7–14 天未抽样日志，按天/渠道分层，保留完整 `ip + device + app + click_time` 序列；用同一套 `rules_engine.py` 重跑，比较随机样本与全量序列的命中差异。
2. **建立人工复核闭环。** 对规则 2/3/11 的命中样本做 200–500 条分层抽样标注，得到真实欺诈率、误拒率和复核成本；在此之前，所有“收益”只能标为待验证。
3. **把规则 7/9 退回重做。** 规则 7 改用真实设备指纹 ID；规则 9 改为“渠道 CVR 相对基线 + 最小样本量 + 贝叶斯收缩/置信区间”，并与 app 组合分层，不再用单一绝对阈值。
4. **规则 1/4/6/12 等待完整序列验证。** 在未抽样数据上重新做阈值扫描；如果仍为零命中，再考虑降低阈值或改为图/序列模型。
5. **建立影子模式与分层预算。** 先以 1%–5% 流量做影子评估，按“复核产能”反推阈值；监控每日命中率、正样本触达率、申诉率和渠道成本，避免规则漂移。
6. **组合规则去重。** 生产环境对同一 `ip+device+app+时间窗` 只生成一个案件，避免 12 条规则重复计数造成“虚假覆盖率”。

---

## 附：一句话结论

**在真实但随机抽样的 100,000 行 TalkingData 预览数据上，12 条规则里只有规则 2/3/11 具备可讨论的运营覆盖；规则 7/9 因代理失效接近全量拦截，规则 1/4/6/8/10/12 在本样本零命中。当前最有价值的产出不是“抓住多少欺诈”，而是证明了哪些代理口径不能直接上线，以及下一步必须补齐哪些字段和标签。**
"""
    REVIEW_REPORT_PATH.write_text(content, encoding="utf-8", newline="\n")
    logger.info(f"已写出：{REVIEW_REPORT_PATH}")


# ---------------------------------------------------------------------------
# README
# ---------------------------------------------------------------------------


def build_readme(
    df: pd.DataFrame,
    meta: DataMeta,
    rule_hits: pd.DataFrame,
    sensitivity: pd.DataFrame,
    logger: RunLogger,
) -> None:
    total = len(df)
    high = int((rule_hits["priority"] == "高").sum())
    medium = int((rule_hits["priority"] == "中").sum())
    low = int((rule_hits["priority"] == "低").sum())
    zero = int((rule_hits["hit_count"] == 0).sum())

    rows = []
    for _, row in rule_hits.iterrows():
        rows.append(
            [
                int(row["rule_id"]),
                rule_meta(int(row["rule_id"]))["rule_name"],
                num(int(row["hit_count"])),
                pct(float(row["hit_rate"])),
                pct(float(row["false_reject_rate"])),
                pct(float(row["pass_rate"])),
                row["priority"],
            ]
        )
    metric_table = md_table(
        ["ID", "规则", "命中数", "命中率", "误拒率", "通过率", "优先级"], rows
    )

    rule_lines = "\n".join(
        f"{int(d['rule_id'])}. **{d['rule_name']}**：{d['definition']}"
        for d in RULE_DEFINITIONS
    )

    content = f"""# TalkingData 点击反作弊规则测算项目

## 项目一句话描述

> 用一份公开真实的 TalkingData 点击预览样本，完成 12 条反作弊规则的命中测算、阈值敏感性分析和策略复盘。

## 数据来源与真实性

| 项目 | 内容 |
| --- | --- |
| 数据来源 | **TalkingData 公开真实预览样本**（Kaggle AdTracking `train_sample.csv` 的 GitHub 公开镜像） |
| 真实性比例 | **真实 100.0% / 合成 0.0%** |
| 文件 | `00_原始数据/train_sample.csv`（{num(meta.file_size)} bytes） |
| 样本量 | {num(total)} 行；正样本 {num(meta.positive_count)}（{pct(meta.positive_rate, 6)}） |
| 时间范围 | {meta.date_min} – {meta.date_max} |
| 字段 | `ip, app, device, os, channel, click_time, attributed_time, is_attributed` |
| SHA256 | `{meta.sha256}` |

> **本项目为个人学习/转行作品，数据为公开数据或合成演示数据。** 本项目最终使用的是公开真实预览数据，未生成合成样本；所有规则结论仅用于方法演示，不构成生产欺诈损失承诺。

## 12 条规则

{rule_lines}

## 核心指标表（来自 `02_中间结果/rule_hits.csv`）

{metric_table}

**汇总：** 高优先级 {high} 条 / 中 {medium} 条 / 低 {low} 条；样本内零命中 {zero} 条。命中率 = 命中数 / {num(total)}；误拒率 = 命中样本中 `is_attributed=1` 的数量 / 全部 {num(meta.positive_count)} 个正样本，是**可能误伤转化的上限代理**，不是严格误拒率。

## 阈值敏感性结论摘要

- 扫描 **7 条规则、{len(sensitivity)} 组阈值**，输出在 `02_中间结果/threshold_sensitivity.csv`。
- **规则 1/4/6 近零命中地板：** 规则 1 仅 10 分钟/10 次命中 2 条，规则 4 仅同秒 2 次命中 46 条，规则 6 全为 0；随机抽样把高频、同秒序列抽稀，网格内无法识别有效拐点。
- **规则 2 可调但容量小：** 命中率随窗口变长、app 数阈值降低而上升，适合低容量人工复核。
- **规则 7 代理失效：** 30–120 分钟、2–4 个 OS 的组合均接近全量命中；根因是 `device` 为机型编码，不是唯一设备 ID。
- **规则 9 无安全拐点：** 渠道 CVR 从 0.05% 到 0.5% 均覆盖大部分流量，不能直接用于拦截。
- **规则 11 可换覆盖：** 10→30 个 app 能明显降低覆盖与正样本触达，适合按审核产能选 20 或 30。
- **方向性提醒：** 数值阈值上调 → 命中率下降、误拒率下降、通过率上升；时间窗口调长 → 命中率与误拒率同时上升。两者不可用一个方向口号概括。

## 文件目录

```text
fraud_project/
├─ 00_原始数据/
│  └─ train_sample.csv                 # TalkingData 公开真实预览样本（100,000 行）
├─ 01_代码/
│  └─ rules_engine.py                  # 数据校验、12 条规则、阈值扫描、报告生成
├─ 02_中间结果/
│  ├─ rule_hits.csv                    # 12 条规则的命中/误拒/通过指标
│  └─ threshold_sensitivity.csv        # 7 条规则、{len(sensitivity)} 组阈值扫描
├─ 03_报告/
│  ├─ 反作弊规则策略表.md
│  ├─ 阈值调优记录.md
│  └─ 策略效果复盘报告.md
└─ 04_项目说明/
   └─ README.md
```

## 运行方式

```bash
# 在项目根目录运行；依赖 pandas、numpy
python 01_代码/rules_engine.py

# 可选：把运行日志写到项目外的临时位置
python 01_代码/rules_engine.py --log /tmp/fraud_project_run.log
```

脚本以自身所在目录的父目录为项目根目录，因此 Windows 的 `C:\\Users\\<user>\\Desktop\\fraud_project` 和 macOS/Linux 的 `~/fraud_project` 均可直接复用。

## 关键口径与限制（简版）

- 所有时间窗口为“截至当前点击”的回看窗口；窗口条件成立时标记窗口末端点击。
- `click_time` 按 UTC；规则 8 的“0–5 点”实现为 00:00–05:59，夜间占比阈值 ≥50%。
- **误拒率是上限估计**：规则命中只代表进入复核候选，不代表最终拒绝；缺少人工复核、申诉与真实欺诈标签。
- **device 是机型编码，不是唯一设备 ID**；“同设备多账号”用 `ip + device + 多 app` 弱代理。
- **TalkingData 是编码数据，没有账号 ID**；`is_attributed=0` 也不等于欺诈。
- **随机抽样会低估高频规则**：规则 1/4/6/12 的零命中主要是样本稀疏，不是规则必然无效。
- 规则 7/9 在本样本接近全量命中，不应直接上线；规则 2/3 仅适合小容量影子复核。

## 免责声明

**本项目为个人学习/转行作品，数据为公开数据或合成演示数据。** 报告中的命中率、误拒率和收益讨论均为方法演示，不构成对任何真实业务效果的承诺；上线前必须用未抽样日志、真实欺诈标签和人工复核结果重新校准。
"""
    README_PATH.write_text(content, encoding="utf-8", newline="\n")
    logger.info(f"已写出：{README_PATH}")


# ---------------------------------------------------------------------------
# 自检
# ---------------------------------------------------------------------------


def self_check(
    df: pd.DataFrame,
    meta: DataMeta,
    rule_hits: pd.DataFrame,
    sensitivity: pd.DataFrame,
    logger: RunLogger,
) -> None:
    """检查输出文件存在、非空、字段和行数正确，并打印清单。"""
    expected = [
        RAW_PATH,
        PROJECT_ROOT / "01_代码" / "rules_engine.py",
        RULE_HITS_PATH,
        SENSITIVITY_PATH,
        STRATEGY_REPORT_PATH,
        TUNING_REPORT_PATH,
        REVIEW_REPORT_PATH,
        README_PATH,
    ]
    errors: list[str] = []
    for path in expected:
        if not path.exists():
            errors.append(f"缺失文件：{path}")
        elif path.stat().st_size == 0:
            errors.append(f"空文件：{path}")

    persisted = pd.read_csv(RULE_HITS_PATH)
    if len(persisted) != 12:
        errors.append(f"rule_hits.csv 行数应为 12，实际 {len(persisted)}")
    if list(persisted.columns) != RULE_HIT_COLUMNS:
        errors.append(f"rule_hits.csv 字段不符：{list(persisted.columns)}")
    if not persisted["rule_id"].tolist() == list(range(1, 13)):
        errors.append("rule_hits.csv 的 rule_id 不是 1–12")
    if int(persisted["hit_count"].sum()) < 0:
        errors.append("rule_hits.csv 命中数异常")
    if not np.allclose(
        persisted["pass_rate"], 1 - persisted["hit_rate"], atol=1e-7
    ):
        errors.append("rule_hits.csv 的通过率不等于 1−命中率")
    if not np.allclose(
        (persisted["hit_count"] + persisted["pass_count"]), meta.rows
    ):
        errors.append("rule_hits.csv 的命中数+通过数不等于总样本数")
    expected_fr_rate = persisted["false_reject_count"] / meta.positive_count
    if not np.allclose(
        persisted["false_reject_rate"], expected_fr_rate, atol=1e-7
    ):
        errors.append("rule_hits.csv 的误拒率与计数不一致")

    sens = pd.read_csv(SENSITIVITY_PATH)
    if len(sens) < 4:
        errors.append("threshold_sensitivity.csv 行数过少")
    if list(sens.columns) != SENSITIVITY_COLUMNS:
        errors.append(f"threshold_sensitivity.csv 字段不符：{list(sens.columns)}")
    if sens["rule_id"].nunique() < 4:
        errors.append("敏感性分析覆盖规则少于 4 条")
    if not np.allclose(sens["pass_rate"], 1 - sens["hit_rate"], atol=1e-7):
        errors.append("threshold_sensitivity.csv 的通过率不等于 1−命中率")

    # 报告关键内容抽检，防止模板渲染漏段。
    checks = {
        STRATEGY_REPORT_PATH: ["12 条规则策略表", "误拒率", "优先级"],
        TUNING_REPORT_PATH: ["阈值放宽 → 命中率下降", "推荐阈值"],
        REVIEW_REPORT_PATH: ["真实性标注", "代理口径与局限性"],
        README_PATH: ["个人学习/转行作品", "核心指标表"],
    }
    for path, keywords in checks.items():
        if path.exists():
            text = path.read_text(encoding="utf-8")
            for keyword in keywords:
                if keyword not in text:
                    errors.append(f"{path.name} 缺少关键内容：{keyword}")

    if errors:
        for error in errors:
            logger.info(f"自检失败：{error}")
        raise RuntimeError("自检失败，请修复后重新运行。")

    logger.info("=" * 72)
    logger.info("自检通过：所有输出文件存在、非空，CSV 字段与行数符合约定。")
    logger.info("输出文件清单（行数）：")
    for path in expected:
        line_count = len(path.read_text(encoding="utf-8", errors="replace").splitlines())
        logger.info(f"  - {path}  |  {line_count} 行  |  {path.stat().st_size:,} bytes")
    logger.info("=" * 72)


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TalkingData 12 条反作弊规则测算")
    parser.add_argument(
        "--log",
        type=Path,
        default=None,
        help="可选日志文件路径；不传则只打印到控制台。",
    )
    return parser.parse_args()


def main() -> int:
    # Windows 控制台常见 cp936 编码会把中文日志显示为乱码；统一用 UTF-8 输出，
    # 日志文件本身也始终以 UTF-8 写入。
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass
    args = parse_args()
    logger = RunLogger(args.log)
    try:
        INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        README_DIR.mkdir(parents=True, exist_ok=True)
        logger.info("项目根目录：" + str(PROJECT_ROOT))
        df, meta = load_data(logger)
        rule_hits, hit_masks = compute_all_rules(df, logger)
        sensitivity = compute_sensitivity(df, logger)
        build_strategy_report(df, meta, rule_hits, logger)
        build_tuning_report(df, meta, rule_hits, sensitivity, logger)
        build_review_report(df, meta, rule_hits, sensitivity, hit_masks, logger)
        build_readme(df, meta, rule_hits, sensitivity, logger)
        self_check(df, meta, rule_hits, sensitivity, logger)
        logger.info("全部完成。")
        return 0
    finally:
        logger.close()


if __name__ == "__main__":
    sys.exit(main())
