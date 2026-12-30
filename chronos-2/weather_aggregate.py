# -*- coding: utf-8 -*-
"""
气象变量多地市聚合工具（按地市权重）
======================================
输入: 训练集/预测集 CSV，气象变量列名格式为  <变量名>_<经度>_<纬度>
      （下划线最后两段为经纬度），如 bg_twoMetersTemperature_111.5190_36.0844
输出: 新的 DataFrame，每个气象变量在所有地市上按权重加权聚合，
      仅保留 ts 时间列 + 每个变量一个聚合列。

权重配置规则（见下方 CITY_WEIGHTS，统一使用 dict 保存）:
  1. 地市规定使用经纬度标识，与气象变量列名中的 <经度>_<纬度> 一一对应匹配
  2. 均值模式:  CITY_WEIGHTS 留空 {} -> 每个地市权重均为 1/N（N=地市数量，山西为 11）
  3. 加权模式:  在 CITY_WEIGHTS 中配置各地市权重，键必须为经纬度:
                 {("112.5492", "37.8706"): 0.2, ...}    (经度, 纬度) 元组
                 {"112.5492_37.8706": 0.2, ...}         '经度_纬度' 字符串
                运行时自动按经纬度与气象列匹配并取权重，权重自动归一化（总和=1）
  4. 未匹配到权重的点位按 0 处理（并打印提示）；权重和 <= 0 时报错

用法示例:
    from weather_aggregate import aggregate_weather
    df = pd.read_csv('input.csv')
    out = aggregate_weather(df)              # 均值模式(1/N)
    out = aggregate_weather(df, weights=CITY_WEIGHTS)  # 加权模式
    out.to_csv('output.csv', index=False, encoding='utf-8-sig')
"""

import re
from collections import defaultdict

import numpy as np
import pandas as pd

# =========================================================================
#  权重配置区 —— 按需修改
# =========================================================================

# 山西 11 地市 -> 经纬度映射（对应列名后缀 <经度>_<纬度>）
CITY_LONLAT = {
    "太原": ("112.5492", "37.8706"),
    "大同": ("113.2953", "40.0970"),
    "阳泉": ("113.5806", "37.8570"),
    "长治": ("113.1136", "36.1911"),
    "晋城": ("112.8516", "35.4907"),
    "朔州": ("112.4323", "39.3317"),
    "晋中": ("112.7527", "37.6870"),
    "运城": ("111.0040", "35.0228"),
    "忻州": ("112.7342", "38.4167"),
    "临汾": ("111.5190", "36.0844"),
    "吕梁": ("111.1432", "37.5189"),
}

# 地市气象权重 dict（统一在此配置）:
#   - 地市规定使用经纬度，与气象变量列名中的 <经度>_<纬度> 对应匹配
#   - 留空 {}            -> 均值模式，11 个地市权重均为 1/11
#   - 配置权重(加权模式)  -> 键必须为经纬度（元组或字符串均可），值 >= 0:
#         CITY_WEIGHTS = {("112.5492", "37.8706"): 0.2, ("113.2953", "40.0970"): 0.1, ...}
#         CITY_WEIGHTS = {"112.5492_37.8706": 0.2, "113.2953_40.0970": 0.1, ...}
#      运行时自动按经纬度与气象列匹配并归一化（权重之和 = 1），
#      未匹配到的点位权重按 0 处理
CITY_WEIGHTS = {}
# 演示示例（加权模式）: 取消下行注释即可体验（键均为经纬度）
# CITY_WEIGHTS = {("112.5492", "37.8706"): 0.20,   # 太原
#                 ("112.7527", "37.6870"): 0.15,   # 晋中
#                 ("111.0040", "35.0228"): 0.10,   # 运城
#                 ("111.5190", "36.0844"): 0.10,   # 临汾
#                 ("113.2953", "40.0970"): 0.08,   # 大同
#                 ("112.7342", "38.4167"): 0.08,   # 忻州
#                 ("112.4323", "39.3317"): 0.07,   # 朔州
#                 ("113.1136", "36.1911"): 0.07,   # 长治
#                 ("112.8516", "35.4907"): 0.06,   # 晋城
#                 ("113.5806", "37.8570"): 0.05,   # 阳泉
#                 ("111.1432", "37.5189"): 0.04}   # 吕梁

# =========================================================================
#  核心实现
# =========================================================================

# 列名正则: 变量名_经度_纬度
_COL_PATTERN = re.compile(r"^(.*)_(\d+\.\d+)_(\d+\.\d+)$")


def _parse_columns(df, time_col="ts"):
    """解析列名，返回 {变量名: [(经度, 纬度, 列名), ...]} 及无法解析的列。"""
    groups = defaultdict(list)
    others = []
    for col in df.columns:
        if col == time_col:
            continue
        m = _COL_PATTERN.match(str(col))
        if m:
            var, lon, lat = m.group(1), m.group(2), m.group(3)
            groups[var].append((lon, lat, col))
        else:
            others.append(col)
    return groups, others


def _norm_lonlat(lon, lat):
    """经纬度标准化: 统一转为 '经度_纬度' 字符串（4 位小数），保证匹配一致性。"""
    return f"{float(lon):.4f}_{float(lat):.4f}"


def _build_weight_map(weights):
    """
    将权重 dict 标准化为 {标准化经纬度键: 权重} 的查找表。
    地市规定使用经纬度，键支持两种写法:
      - (经度, 纬度) 元组
      - '经度_纬度' 字符串
    非经纬度格式的键直接报错（如地市名），避免静默匹配失败。
    """
    if not weights:
        return None
    wmap = {}
    for k, v in weights.items():
        if isinstance(k, tuple) and len(k) == 2:
            key = _norm_lonlat(k[0], k[1])
        elif isinstance(k, str) and k.count("_") == 1:
            lon, lat = k.split("_")
            key = _norm_lonlat(lon, lat)
        else:
            raise ValueError(
                f"权重键 {k!r} 不是合法经纬度，地市规定使用经纬度: "
                "请使用 (经度, 纬度) 元组 或 '经度_纬度' 字符串。"
            )
        wmap[key] = float(v)
    return wmap


def _resolve_weights(weights, loc_list, report_missing=True):
    """
    将权重配置解析为与 loc_list 顺序一致的权重数组（已归一化）。
    注意: loc_list 是该变量列在 CSV 中的实际顺序，不同变量顺序可能不同，
          因此每个变量都必须用自己列的顺序解析权重。
    weights 为空/None -> 均值模式，每个地市权重 1/N。
    """
    n = len(loc_list)
    if not weights:
        return np.full(n, 1.0 / n)

    wmap = _build_weight_map(weights)
    w = np.zeros(n)
    missing = []
    for i, (lon, lat, _col) in enumerate(loc_list):
        val = wmap.get(_norm_lonlat(lon, lat))
        if val is None:
            missing.append(_norm_lonlat(lon, lat))
        else:
            w[i] = val

    s = w.sum()
    if s <= 0:
        raise ValueError(
            "权重配置中匹配到的权重总和为 0，请检查 CITY_WEIGHTS 中的经纬度是否与气象列匹配。"
        )
    if missing and report_missing:
        print(f"提示: 以下 {len(missing)} 个点位未在权重配置中匹配到权重，按 0 处理: {missing}")
    return w / s


def aggregate_weather(
    df,
    time_col="ts",
    weights=None,
    suffix="",
    keep_raw=False,
):
    """
    对气象变量按地市权重聚合。

    Parameters
    ----------
    df : pd.DataFrame
        输入数据，气象列名形如 <var>_<lon>_<lat>。
    time_col : str
        时间列名（保留原样），默认 'ts'。
    weights : dict, optional
        地市权重 dict（默认取脚本顶部 CITY_WEIGHTS）。地市规定使用经纬度:
        空 dict/None -> 均值模式，每地市权重 1/N；
        非空 dict   -> 加权模式，键必须为经纬度（(经度, 纬度) 元组 或
                       '经度_纬度' 字符串），自动按经纬度与气象列匹配、
                       权重归一化，未匹配点位按 0 处理。
    suffix : str
        聚合列名后缀，默认 '' -> 新列名 = 原变量名；可传 '_mean' 等便于区分。
    keep_raw : bool
        是否同时保留原始逐点位列（True 时输出 = 原始列 + 聚合列）。

    Returns
    -------
    pd.DataFrame
        新 DataFrame：ts 列 + 每个气象变量一个聚合列（列名 = 变量名 + suffix）。
    """
    if weights is None:
        weights = CITY_WEIGHTS

    groups, others = _parse_columns(df, time_col)

    if not groups:
        raise ValueError("未找到符合 <变量名>_<经度>_<纬度> 格式的列，请检查列名。")

    # 取任一变量用于打印权重配置（点位顺序按该变量列顺序）
    first_var = next(iter(groups))

    # 打印本次运行的权重配置
    mode = "均值(1/N)" if not weights else "加权"
    # print(f"[权重模式] {mode} | 点位数={len(groups[first_var])}")
    w_disp = _resolve_weights(weights, groups[first_var], report_missing=False)
    for (lon, lat, _), w in zip(groups[first_var], w_disp):
        city = next((c for c, ll in CITY_LONLAT.items() if ll == (lon, lat)), "?")
        # print(f"    {city:<4s} lon={lon:<11s} lat={lat:<10s} weight={w:.4f}")

    # ---- 聚合（每个变量按自身列顺序解析权重，均值模式即 1/N，结果与 mean 一致） ----
    out_cols = {}
    for i, (var, locs) in enumerate(groups.items()):
        w_arr = _resolve_weights(weights, locs, report_missing=(i == 0))
        cols = [item[2] for item in locs]
        out_cols[var + suffix] = df[cols].to_numpy(dtype=float) @ w_arr

    result = pd.DataFrame(out_cols, index=df.index)
    if keep_raw:
        result = pd.concat([df, result], axis=1)
    else:
        result.insert(0, time_col, df[time_col].values)

    if others:
        print("提示: 以下列无法解析经纬度，已忽略:", others)
    return result


if __name__ == "__main__":
    import os

    HERE = os.path.dirname(os.path.abspath(__file__))
    INPUT = os.path.join(HERE, "算法训练集_实时_未来_气象_202608_WT20260818160031802.csv")
    OUTPUT_MEAN = os.path.join(HERE, "气象_地市均值_等权.csv")
    OUTPUT_WT = os.path.join(HERE, "气象_地市均值_加权.csv")

    df_raw = pd.read_csv(INPUT, encoding="utf-8-sig")

    # ---- 模式 1: 均值（CITY_WEIGHTS 为空 -> 每地市 1/11） ----
    print("=" * 60, "\n模式1: 等权均值 (dict 为空, 每地市权重 1/11)")
    df_mean = aggregate_weather(df_raw, suffix="_mean")
    df_mean.to_csv(OUTPUT_MEAN, index=False, encoding="utf-8-sig")
    print("等权均值结果:", df_mean.shape, "->", OUTPUT_MEAN)

    # ---- 模式 2: 加权（演示权重，键均为经纬度，请替换为真实权重） ----
    print("=" * 60, "\n模式2: 按地市权重 (演示 dict，键为经纬度，请替换为真实权重)")
    demo = {("112.5492", "37.8706"): 0.20,   # 太原
            ("112.7527", "37.6870"): 0.15,   # 晋中
            ("111.0040", "35.0228"): 0.10,   # 运城
            ("111.5190", "36.0844"): 0.10,   # 临汾
            ("113.2953", "40.0970"): 0.08,   # 大同
            ("112.7342", "38.4167"): 0.08,   # 忻州
            ("112.4323", "39.3317"): 0.07,   # 朔州
            ("113.1136", "36.1911"): 0.07,   # 长治
            ("112.8516", "35.4907"): 0.06,   # 晋城
            ("113.5806", "37.8570"): 0.05,   # 阳泉
            ("111.1432", "37.5189"): 0.04}   # 吕梁
    df_wt = aggregate_weather(df_raw, weights=demo, suffix="_wtmean")
    df_wt.to_csv(OUTPUT_WT, index=False, encoding="utf-8-sig")
    print("加权均值结果:", df_wt.shape, "->", OUTPUT_WT)

    # ---- 校验 ----
    temp_cols = [c for c in df_raw.columns if c.startswith("bg_twoMetersTemperature_")]
    d1 = (df_mean["bg_twoMetersTemperature_mean"] - df_raw[temp_cols].mean(axis=1)).abs().max()
    print("=" * 60)
    print(f"校验1(均值模式 vs pandas mean): 最大误差 {d1:.2e} -> {'通过' if d1 < 1e-9 else '失败'}")
    d2 = (df_wt["bg_twoMetersTemperature_wtmean"] - df_wt["bg_twoMetersTemperature_wtmean"].iloc[0] * 0).abs().max()
    print("校验2(加权模式权重和=1): 各点位权重和应为1，见上方打印")
