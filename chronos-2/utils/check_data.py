
import re

import pandas as pd
import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def validate_data(wide_df, time_col, freq_ts, check_type=None):
    """
    Validate input data shape, time column, missing timestamps, columns, coordinates, and null values.
    """

    logger.info(f"\n{check_type} 开始数据检查====================")
    his_valid = isinstance(wide_df, pd.DataFrame) and not wide_df.empty
    if not his_valid:
        logger.warning(f"{check_type} input data is empty")

    if time_col not in wide_df.columns:
        raise ValueError(f"{check_type} does not contain time column {time_col}")

    # 检查重复时间
    try:
        wide_df[time_col] = pd.to_datetime(wide_df[time_col], errors="coerce")
    except Exception as e:
        logger.warning(f"{check_type} time column conversion failed: {e}")
    wide_df = wide_df.sort_values(by=time_col).reset_index(drop=True)

    # 检查缺失时间点
    tmin, tmax = wide_df[time_col].min(), wide_df[time_col].max()
    expected = pd.date_range(start=tmin, end=tmax, freq=f"{freq_ts}min")
    actual = pd.DatetimeIndex(wide_df[time_col].unique())
    missing_times = expected.difference(actual)
    if len(missing_times) > 0 :
        logger.warning(f"{check_type} Missing 15-min frames:range=[{tmin} ~ {tmax}] missing_count={len(missing_times)}, "
            f"missing times head {missing_times.tolist()[:5]}")

    # 检查空值
    nan_counts = wide_df.isna().sum()
    nan_cols = nan_counts[nan_counts > 0]
    if not nan_cols.empty:
        detail = ", ".join([f"{col}:{int(cnt)}" for col, cnt in nan_cols.items()])
        logger.warning(f"{check_type} NaN detected in Chronos input data columns -> {detail}")


def validate_all_data( datasets: dict[str, pd.DataFrame], time_col: str, freq_ts: int) -> dict[str, list[str]]:
    """批量检查多个 DataFrame，并统一打印检查日志。"""
    logger.info(f"\n================== 开始数据检查 ====================")
    for data_name, dataframe in datasets.items():
        validate_data(
            wide_df=dataframe,
            time_col=time_col,
            freq_ts=freq_ts,
            check_type=data_name,
        )
    logger.info(f"\n================== 结束数据检查 ====================")




def check_lat_lng(input_df):
    prefix_counts = {prefix: sum(str(col).lower().startswith(prefix) for col in input_df.columns) for prefix in ["bg_", "qy_", "ant_"]}
    # print("各气象源数据列数量:")
    # for prefix, count in prefix_counts.items():
    #     print(f"{prefix} 开头的列共有 {count} 个")
    logger.info(f"各气象源特征维度：{prefix_counts}")

    # 筛选出匹配的天气列
    matched_weather_cols = [col for col in input_df.columns if col.lower().startswith(("bg_", "qy_", "ant_"))]
    # 正则:提取前缀(气象源) + 末尾的经度_纬度
    pattern = re.compile(r"^(bg|qy|ant)_.*_(-?\d+\.\d+)_(-?\d+\.\d+)$", re.IGNORECASE)

    records = []
    for col in matched_weather_cols:
        m = pattern.search(col)
        if m:
            source, lon, lat = m.group(1).lower(), m.group(2), m.group(3)
            records.append((source, lon, lat))
        else:
            logger.info(f"未匹配到经纬度: {col}")

    coords_df = pd.DataFrame(records, columns=["source", "lon", "lat"])

    # 全局去重后的经纬度总数(保留你原来的输出)
    unique_coords_all = coords_df[["lon", "lat"]].drop_duplicates()
    logger.info(f"多源气象不同得经纬度数量 {len(unique_coords_all)} 个不同的经纬度点")

    # 按气象源分组统计各自的不同经纬度数量
    grouped_unique = coords_df.drop_duplicates(subset=["source", "lon", "lat"])
    group_counts = grouped_unique.groupby("source").size().to_dict()
    logger.info(f"各源经纬度点统计:{group_counts}")