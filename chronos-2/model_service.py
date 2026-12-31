# -*- coding: utf-8 -*-

import sys
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import os
import random
import re
import time
import torch
try:
    import torch_npu  # noqa: F401  注册 NPU 后端
except ImportError:
    torch_npu = None
import tempfile
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from chronos import Chronos2Pipeline
from tempfile import TemporaryDirectory
from chinese_calendar import is_workday,is_holiday,is_in_lieu
from peft import PeftModel
from transformers import TrainerCallback
import threading
import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

from selfconfig import (RANDOM_SEED, experiment_name, registered_name, artifact_path,
                        base_alias, wea_city_weight, model_feature, train_fit_params)
import local_test as local_config
from utils.mlflow_client import GenericMlflowClient
from utils.loader_config import BaseConfig
from weather_aggregate import aggregate_weather

config_path = CURRENT_DIR / "config" / "prod.ini"
if not config_path.is_file():
    config_path = PROJECT_ROOT / "config" / "prod.ini"
cfg = BaseConfig(str(config_path))
ml_cfg = cfg.get_config("mlflow_access")

# 跨设备对比单独限制计算精度，服务和普通脚本沿用原有精度设置。
BENCHMARK = os.environ.get("CHRONOS_BENCHMARK") == "1"
ZERO_DROPOUT = BENCHMARK and os.environ.get("CHRONOS_ZERO_DROPOUT") == "1"
_model_cache = {}
_model_lock = threading.Lock()


def configure_benchmark_precision():
    if get_runtime_device().startswith("cuda"):
        torch.backends.fp32_precision = "ieee"
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.fp32_precision = "ieee"
    elif get_runtime_device().startswith("npu"):
        torch.npu.matmul.allow_hf32 = False
        torch.npu.conv.allow_hf32 = False
    else:
        raise RuntimeError("对比实验需要 CUDA 或 NPU 设备")


def set_seed():
    """统一服务和本地实验的随机种子，在加载模型和初始化微调参数之前调用。"""
    if BENCHMARK:
        configure_benchmark_precision()
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.manual_seed_all(RANDOM_SEED)
    logger.info("随机种子 seed=%d, device=%s", RANDOM_SEED, get_runtime_device())


def get_runtime_device():
    """选择训练/推理设备：优先 NPU，其次 CUDA，最后 CPU。"""
    configured = os.environ.get("CHRONOS_DEVICE") or os.environ.get("CHRONOS2_DEVICE")
    if configured:
        return configured
    if hasattr(torch, "npu") and torch.npu.is_available():
        return "npu:0"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def ensure_relu_model(model, source=""):
    """强制 Chronos-2 使用 ReLU 激活，禁止 SiLU/GELU 等改动（训练与推理统一）。"""
    cfg = getattr(model, "config", None)
    dense_act = getattr(cfg, "dense_act_fn", None) if cfg is not None else None
    ff_proj = getattr(cfg, "feed_forward_proj", None) if cfg is not None else None
    if dense_act != "relu":
        raise ValueError(
            f"Chronos-2 仅允许 ReLU 激活：{source} 的 dense_act_fn={dense_act!r}（期望 'relu'）"
        )
    if ff_proj not in (None, "relu"):
        raise ValueError(
            f"Chronos-2 仅允许 ReLU 激活：{source} 的 feed_forward_proj={ff_proj!r}（期望 'relu'）"
        )
    bad = []
    relu_count = 0
    for name, module in model.named_modules():
        cls_name = type(module).__name__.lower()
        if isinstance(module, torch.nn.ReLU) or "relu" in cls_name:
            relu_count += 1
        elif any(tok in cls_name for tok in ("silu", "gelu", "glu", "swish", "mish", "tanh", "sigmoid")):
            bad.append(f"{name}:{type(module).__name__}")
    if relu_count == 0 or bad:
        raise ValueError(
            f"Chronos-2 仅允许 ReLU 激活模块：{source} relu_modules={relu_count} 非ReLU={bad[:5]}"
        )
    return relu_count


def clear_device_cache():
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def log_device_memory(prefix=""):
    if hasattr(torch, "npu") and torch.npu.is_available():
        try:
            torch.npu.reset_peak_memory_stats()
            logger.info(
                "%s NPU显存状态: allocated=%.2fGB, reserved=%.2fGB",
                prefix,
                torch.npu.memory_allocated() / 1024**3,
                torch.npu.memory_reserved() / 1024**3,
            )
        except Exception:
            pass
    elif torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        logger.info(
            "%s CUDA显存状态: allocated=%.2fGB, reserved=%.2fGB",
            prefix,
            torch.cuda.memory_allocated() / 1024**3,
            torch.cuda.memory_reserved() / 1024**3,
        )


def is_oom_error(exc):
    return isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower()


def infer_target_freq(target_df, time_col, target_col):
    """根据所有有效 target 时间点推断频率和时间相位。"""
    target_times = (
        pd.to_datetime(
            target_df.loc[target_df[target_col].notna(), time_col],
            errors="coerce",
        )
        .dropna()
        .drop_duplicates()
        .sort_values()
    )

    if len(target_times) < 2:
        raise ValueError("至少需要两个有效 target 时间点才能推断频率。")

    # 推断最常见的时间间隔
    target_freq = target_times.diff().dropna().mode().iloc[0]

    # 推断最常见的时间相位
    phase_values = target_times.astype("int64") % target_freq.value
    target_phase = int(phase_values.mode().iloc[0])

    # 检查有多少 target 时间点符合这个相位
    aligned_mask = phase_values == target_phase
    aligned_ratio = aligned_mask.mean()

    if aligned_ratio < 0.9:
        logger.warning(f"只有 {aligned_ratio:.1%} 的 target 时间点符合主要时间相位，数据中可能存在异常时间戳或频率不稳定。")

    return target_freq, target_phase


def keep_data_by_freq(df, time_col, freq, target_phase):
    """
    不聚合，只保留与 target 频率一致的数据点。
    anchor_time 用于确定小时级数据应取 xx:00 还是 xx:15。

    因为预测多天得时候，系统数据可能时间戳直到未来3,5天.所以要根据target得频率merge 气象得时间戳
    """
    df = df.copy()
    timestamps = pd.to_datetime(df[time_col])
    timestamp_values = timestamps.astype("int64")
    aligned_mask = timestamps.notna() & ((timestamp_values % freq.value) == target_phase)
    # aligned_mask = ((timestamps.astype("int64") - anchor_time.value) % freq.value == 0)

    return df.loc[aligned_mask].copy()


def format_data(df_list: list[pd.DataFrame],time_col: str,input_freq,target_col,input_frames=0) -> list[pd.DataFrame]:
    """
    做数据得基础规范
    例如，时间列格式转换
    数值格式规范
    时间去重
    频率规范等

    """
    formatted_list = []
    target_freq=None
    target_time=None

    for index, df in enumerate(df_list):
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"df_list[{index}] is not a DataFrame")

        # 防止修改原始 DataFrame
        formatted_df = df.copy()

        # 转换时间列
        formatted_df[time_col] = pd.to_datetime(formatted_df[time_col],errors="coerce",)

        # 将整数列转为 float，但排除时间列
        integer_columns = [column for column in formatted_df.select_dtypes(include=["integer"]).columns if column != time_col]
        if integer_columns:
            formatted_df[integer_columns] = formatted_df[integer_columns].astype(float)

        # 时间序列通常根据时间字段去重
        formatted_df = formatted_df.drop_duplicates()
        formatted_df = (formatted_df.drop_duplicates(subset=[time_col], keep="last").sort_values(time_col) .reset_index(drop=True))

        # 规范化频率
        if target_freq is None and target_col in formatted_df.columns:
            target_freq, target_time=infer_target_freq(formatted_df, time_col, target_col)
            logger.info(f"获取target的频率和开始时间{target_freq, target_time} ")

        input_freq_td = pd.Timedelta(minutes=input_freq)
        if target_freq != input_freq_td: 
            logger.warning(f"实际传入数据频率和预期不一致或未找到 搜索值::{target_freq},默认值:{input_freq_td}")
        elif target_freq is None:
            target_freq=input_freq_td
            logger.warning(f"未获取到真实得freq,使用默认值:{input_freq}")

        if target_time != input_frames:
            logger.warning(f"实际传入数据间隔点和预期不一致或未找到 搜索值:{target_time},默认值:{input_frames}")
        elif target_time is None:
            target_time=input_frames
            logger.warning(f"未获取到真实得anchor_time,使用默认值:{target_time}")
        formatted_df=keep_data_by_freq(formatted_df, time_col, target_freq, target_time)


        formatted_list.append(formatted_df)

    return formatted_list


def add_sys_feature(data,target_col):
    df = data.copy()

    #   - 竞价空间（主要为火电出力） = 统调用电负荷（预测值）- 联络线计划（预测值）-新能源出力预测
    # df["thermal_auction_space"] = df["system_load_forecast"] - df["day_ahead_interconnection_plan_total"] - df["forecast_new_energy_total"]

    # 新能源总出力告警阈值 = 4000 - 新能源总出力预测
    df['new_energy_alarm_low'] = 4000 - df['forecast_new_energy_total']

    # 风光总出力阈值判断
    df['actual_wind_solar_big_14000'] = df['actual_wind_solar_total'].apply(lambda s: 1 if s >= 14000 else 0)
    df['actual_wind_solar_big_15000'] = df['actual_wind_solar_total'].apply(lambda s: 1 if s >= 15000 else 0)
    df['actual_wind_solar_big_18000'] = df['actual_wind_solar_total'].apply(lambda s: 1 if s >= 18000 else 0)
    df['forecast_wind_solar_big_18000'] = df['forecast_new_energy_total'].apply(lambda s: 1 if s >= 18000 else 0)
    df['forecast_wind_solar_small_5000'] = df['forecast_new_energy_total'].apply(lambda s: 1 if s >= 5000 else 0)

    # # 近期N天各时点电价均值
    # recent_day_N = 2
    # for i in range(recent_day_N):
    #     recent_day_i = 96 * (i + 1)
    #     df[f'rt_price_shift_' + str(recent_day_i)] = df[target_col].shift(recent_day_i)
    # df['recent_2day_mean_price'] = df[[col_i for col_i in df.columns if 'rt_price_shift_' in col_i]].mean(axis=1,
    #                                                                                                      skipna=False)

    return df


def add_wea_feature(data):
    df = data.copy()

    # 省侧气象：各地市气象变量取均值
    df_wt = aggregate_weather(df, weights=wea_city_weight, suffix="_mean")

    return df_wt


def add_time_features(df: pd.DataFrame, time_col) -> pd.DataFrame:
    df = df.copy()
    original_cols = df.columns.tolist()

    t = pd.to_datetime(df[time_col], errors="coerce")
    dates = pd.Series(t.dt.date, index=df.index)

    df["day"] = t.dt.day.astype("int8")
    df["month"] = t.dt.month.astype("int8")
    df["hour"] = t.dt.hour.astype("int8")
    df["minute"] = t.dt.minute.astype("int8")
    df["dayofweek"] = t.dt.dayofweek.astype("int8")

    month = df["month"].astype(int)
    hour = df["hour"].astype(int)
    minute = df["minute"].astype(int)

    df["season"] = np.select(
        [month.isin([3, 4, 5]), month.isin([6, 7, 8]), month.isin([9, 10, 11])],
        [1, 2, 3],
        default=4,
    ).astype("int8")

    # ===== 中国法定节假日 =====
    ## 方式一
    # unique_dates = dates.dropna().unique()
    # try:
    #     from chinese_calendar import is_holiday, is_workday
    #     holiday_map = {d: int(is_holiday(d)) for d in unique_dates}
    #     workday_map = {d: int(is_workday(d)) for d in unique_dates}
    #     df["is_china_holiday"] = dates.map(holiday_map).fillna(0).astype("int8")
    #     df["is_china_workday"] = dates.map(workday_map).fillna(0).astype("int8")
    # except Exception:
    #     df["is_china_holiday"] = df["is_weekend"]
    #     df["is_china_workday"] = (1 - df["is_weekend"])
    # 方式二
    def get_calendar_features(dt: pd.Timestamp):
        """
        is_workday: 真实工作日：调休上班的周六日=1
        is_holiday：法定节假日，不含普通周六周末
        is_in_lieu：是否调休补班
        dt.dayofweek>=5：原始周六周末（不考虑调休）
        """
        d = dt.date()
        return pd.Series([is_workday(d), is_holiday(d), is_in_lieu(d), dt.dayofweek>=5])
    df[['is_workday', 'is_holiday', 'is_in_lieu', 'is_weekend']] = df[time_col].apply(get_calendar_features).astype(int)

    minute_of_day = hour * 60 + minute

    def in_range(sh, sm, eh, em):
        s = sh * 60 + sm
        e = eh * 60 + em
        return (minute_of_day >= s) & (minute_of_day < e)

    # ===== 按图片规则划分峰平谷 =====
    is_jan_feb_dec = month.isin([1, 2, 12])
    is_mar_may = month.isin([3, 4, 5])
    is_june = month.eq(6)
    is_jul_aug = month.isin([7, 8])
    is_sep_nov = month.isin([9, 10, 11])

    # 谷段（包含其中的深谷段）
    is_valley = (
        # 1、2、12月：02:00—06:00、10:00—15:00
            (is_jan_feb_dec & (
                    in_range(2, 0, 6, 0) |
                    in_range(10, 0, 15, 0)
            ))
            # 3—5月：10:00—15:00
            | (is_mar_may & in_range(10, 0, 15, 0))
            # 6月：07:00—11:00
            | (is_june & in_range(7, 0, 11, 0))
            # 7—8月：01:00—06:00
            | (is_jul_aug & in_range(1, 0, 6, 0))
            # 9—11月：10:00—15:00
            | (is_sep_nov & in_range(10, 0, 15, 0))
    )

    # 深谷：1—5月、9—12月的11:00—14:00
    is_deep_valley = (
            (is_jan_feb_dec | is_mar_may | is_sep_nov)
            & in_range(11, 0, 14, 0)
    )

    # 峰段（包含其中的尖峰段）
    is_peak = (
        # 1、2、12月：07:00—09:00、16:00—21:00
            (is_jan_feb_dec & (
                    in_range(7, 0, 9, 0) |
                    in_range(16, 0, 21, 0)
            ))
            # 3—5月：17:00—22:00
            | (is_mar_may & in_range(17, 0, 22, 0))
            # 6月：16:00—23:00
            | (is_june & in_range(16, 0, 23, 0))
            # 7—8月：16:00—23:00
            | (is_jul_aug & in_range(16, 0, 23, 0))
            # 9—11月：16:00—21:00
            | (is_sep_nov & in_range(16, 0, 21, 0))
    )

    # 尖峰
    is_jian = (
        # 1、2、12月：16:00—19:00
            (is_jan_feb_dec & in_range(16, 0, 19, 0))
            # 3—5月：17:00—20:00
            | (is_mar_may & in_range(17, 0, 20, 0))
            # 6月：17:00—22:00
            | (is_june & in_range(17, 0, 22, 0))
            # 7—8月：17:00—22:00
            | (is_jul_aug & in_range(17, 0, 22, 0))
            # 9—11月：17:00—19:00
            | (is_sep_nov & in_range(17, 0, 19, 0))
    )

    # 优先级：深谷 > 尖峰 > 普通峰 > 普通谷 > 平段
    df["price_period"] = np.select(
        [is_deep_valley,is_jian, is_peak, is_valley, ],
        [1,  5,   4,   2,],  ## 深谷  # 尖峰    # 峰   # 谷
        default=3,  # 平
    ).astype("int8")

    df["is_jian"] = (df["price_period"] == 5).astype("int8")
    df["is_peak"] = (df["price_period"] == 4).astype("int8")
    df["is_flat"] = (df["price_period"] == 3).astype("int8")
    df["is_valley"] = (df["price_period"] == 2).astype("int8")
    df["is_deep_valley"] = (df["price_period"] == 1).astype("int8")

    df = df.drop(columns=["day", "month", "minute"], errors="ignore")
    # new_cols = [c for c in df.columns if c not in original_cols]
    return df


def choose_inference_data(data_his, data_fut, ts_col, target_col, pre_date, seq_len, pred_len, freq_ts=None):
    """
    按指定的输入特征以及数据时间筛选数据
    :param data_his: context_data
    :param data_fut: future_data
    :param ts_col: 时间列
    :param target_col:  目标变量
    :param pre_date:    起报时间
    :param seq_len: context_length
    :param pred_len:    predict_length
    :return:
    """
    df_his = data_his.copy()
    df_fut = data_fut.copy()

    # 历史特征
    his_must_col = [ts_col, target_col]
    his_col = his_must_col + model_feature['feature_sys_his'] + model_feature['feature_wea_his']
    if set(his_col).issubset(df_his.columns):
        df_his = df_his[his_col]
    else:
        miss_his_col = [col_i for col_i in his_col if col_i not in df_his.columns]
        logger.error(f'choose inference data, missing his features :{miss_his_col}')
    # 未来特征：18 列（feature_sys_fut + feature_wea_fut，真实推理可用口径）
    fut_must_col = [ts_col]
    fut_col = fut_must_col + model_feature['feature_sys_fut'] + model_feature['feature_wea_fut']
    if set(fut_col).issubset(df_fut.columns):
        df_fut = df_fut[fut_col]
    else:
        miss_fut_col = [col_i for col_i in fut_col if col_i not in df_fut.columns]
        logger.error(f'choose inference data, missing fut features :{miss_fut_col}')

    # 数据时间筛选
    pre_date_dt = pd.to_datetime(pre_date)
    df_his[ts_col] = pd.to_datetime(df_his[ts_col])
    df_fut[ts_col] = pd.to_datetime(df_fut[ts_col])
    step = pd.Timedelta(minutes=local_config.freqTs if freq_ts is None else freq_ts)
    his_dt_start = pre_date_dt - seq_len * step
    his_dt_end = pre_date_dt - step
    fut_dt_end = pre_date_dt + (pred_len - 1) * step
    df_his = df_his[(df_his[ts_col] >= his_dt_start) & (df_his[ts_col] < pre_date_dt)].reset_index(drop=True)
    df_fut = df_fut[(df_fut[ts_col] >= pre_date_dt) & (df_fut[ts_col] <= fut_dt_end)].reset_index(drop=True)
    logger.info(f"pred date {pre_date_dt}, his data start {his_dt_start}, his data end {his_dt_end}; fut data start {pre_date_dt}, fut data end {fut_dt_end}")

    return df_his, df_fut


def choose_train_data(data_sys, data_wea, ts_col, target_col, item_id):
    df_sys = data_sys.copy()
    df_wea = data_wea.copy()

    sys_must_col = [item_id, ts_col, target_col]
    use_sys_col = model_feature['feature_sys_his']
    wea_must_col = [ts_col]
    use_wea_col = model_feature['feature_wea_his']

    sys_col = sys_must_col + use_sys_col
    if set(sys_col).issubset(df_sys.columns):
        df_sys = df_sys[sys_col]
    else:
        miss_his_col = [col_i for col_i in sys_col if col_i not in df_sys.columns]
        logger.error(f'choose train data, missing sys train features :{miss_his_col}')

    wea_col = wea_must_col + use_wea_col
    if set(wea_col).issubset(df_wea.columns):
        df_wea = df_wea[wea_col]
    else:
        miss_his_col = [col_i for col_i in wea_col if col_i not in df_wea.columns]
        logger.error(f'choose train data, missing wea train features :{miss_his_col}')
    return df_sys, df_wea


def loading_model(registered_name,alias):

    with _model_lock:
        client = GenericMlflowClient(experiment_name=experiment_name,mlflow_config=ml_cfg)

        md_version,alias_tag=client.get_model_version_and_aliases(registered_name,alias)
        cache_key = alias_tag
        if cache_key in _model_cache:
            return _model_cache[cache_key], alias_tag

        # 兼容直接上传模型目录和上传训练 output_dir 两种情况
        local_path = client.download_model_file( registered_name, alias)
        finetuned_path = local_path / "finetuned-ckpt"
        model_path = (finetuned_path if finetuned_path.exists() else local_path )
        predictor = Chronos2Pipeline.from_pretrained( str(model_path), device_map=get_runtime_device(),)
        relu_modules = ensure_relu_model(predictor.model, str(model_path))
        logger.info("模型激活校验通过: ReLU (%d 个激活模块)", relu_modules)

        _model_cache[cache_key]=predictor

        if len(_model_cache) > 2:
            oldest_key = list(_model_cache.keys())[0]
            old_tmp = _model_cache.pop(oldest_key, None)
            if old_tmp and hasattr(old_tmp, "cleanup"):
                old_tmp.cleanup()
            clear_device_cache()
    return predictor, alias_tag


def loading_model_local(registered_name, alias=None, model_path=None, base_model_path=None):
    # 参数由 local_test 指定；base 读取基模，完整版本名读取微调根目录。
    alias_tag = str(local_config.modelVersion if alias is None else alias)
    if alias_tag in ("base", "chronos2_base"):
        alias_tag = "chronos2_base"
        local_path = Path(local_config.baseChronosPath if base_model_path is None
                          else base_model_path).expanduser().resolve()
    else:
        if not re.fullmatch(r"(?:chronos2_(?:lora|full)_?)?\d{8}(?:\d{4}(?:\d{2})?)?", alias_tag):
            raise ValueError(f"modelVersion 应为 chronos2_base、时间标签或 chronos2_lora/full_时间：{alias_tag}")
        model_root = Path(local_config.modelFinetunePath if model_path is None
                          else model_path).expanduser().resolve()
        local_path = model_root / alias_tag
    if not local_path.is_dir():
        raise FileNotFoundError(f"Local Chronos model directory does not exist: {local_path}")
    with _model_lock:
        cache_key = ("local", str(local_path), alias_tag)
        if cache_key in _model_cache:
            return _model_cache[cache_key], alias_tag
        runtime_device = get_runtime_device()
        logger.info("Loading local Chronos model: %s (device=%s)", local_path, runtime_device)
        predictor = Chronos2Pipeline.from_pretrained(
            str(local_path), device_map=runtime_device,
            local_files_only=True,
        )
        if BENCHMARK:
            param = next(predictor.model.parameters())
            logger.info("模型参数 device=%s dtype=%s dropout_rate=%s", param.device, param.dtype,
                        predictor.model.config.dropout_rate)
            if param.dtype != torch.float32 or param.device.type != runtime_device.split(":")[0]:
                raise RuntimeError("基准实验的模型设备或参数精度不符")
        relu_modules = ensure_relu_model(predictor.model, str(local_path))
        logger.info("模型激活校验通过: ReLU (%d 个激活模块)", relu_modules)
        _model_cache[cache_key] = predictor
        while len(_model_cache) > 2:
            _model_cache.pop(next(iter(_model_cache)))
    return predictor, alias_tag


def model_predict(sys_his,wea_his,sys_fut,wea_fut,pre_date,seq_len,pred_len,freq_ts,time_col,target_col,model_version,model_path=None,
                  base_model_path=None):
    try:
        set_seed()
        t0 = time.time()
        logger.info(f"\n================== 开始推理 ====================")

        if seq_len <= 0 or pred_len <= 0 or freq_ts <= 0:
            raise ValueError("seq_len、pred_len 和 freq_ts 必须为正数")

        # 基础格式化数据
        sys_fut = sys_fut.drop(columns=target_col, errors="ignore")
        sys_his,wea_his,sys_fut,wea_fut=format_data([sys_his,wea_his,sys_fut,wea_fut],time_col,freq_ts,target_col)
        sys_df = pd.concat([sys_his, sys_fut], axis=0, ignore_index=True)
        wea_df = pd.concat([wea_his, wea_fut], axis=0, ignore_index=True)

        # 数据特征加工并合并
        sys_df = sys_df.sort_values(time_col).reset_index(drop=True)
        sys_df = add_sys_feature(sys_df,target_col)
        sys_df = add_time_features(sys_df,time_col)
        wea_df = add_wea_feature(wea_df)
        sys_wea_df = pd.merge(sys_df, wea_df, on=[time_col], how='outer', validate='one_to_one')
        his_input_df = sys_wea_df[sys_wea_df[time_col] < pre_date].reset_index(drop=True)
        fut_input_df = sys_wea_df[sys_wea_df[time_col] >= pre_date].reset_index(drop=True)
        logger.info(f"data process finished. input_df shape {his_input_df.shape}, future_df shape {fut_input_df.shape}")

        # 合并数据
        fut_input_df = fut_input_df.drop(columns=[target_col], errors="ignore")
        logger.info(f"data merge finished. input_df shape {his_input_df.shape}, future_df shape {fut_input_df.shape}")

        # 特征筛选
        his_input_df, fut_input_df = choose_inference_data(his_input_df,fut_input_df,time_col,target_col,pre_date,seq_len,pred_len,freq_ts)
        logger.info(f"data choose finished. input_df shape {his_input_df.shape}, future_df shape {fut_input_df.shape}")
        # logger.info(f"his data {pd.concat([his_input_df.iloc[0], his_input_df.iloc[-1]], axis=0)}")
        # logger.info(f"fut data {pd.concat([fut_input_df.iloc[0], fut_input_df.iloc[-1]], axis=0)}")

        expected_times = pd.date_range(pd.to_datetime(pre_date), periods=pred_len,
                                       freq=pd.Timedelta(minutes=freq_ts))
        fut_input_df = fut_input_df.sort_values(time_col).reset_index(drop=True)
        his_input_df = his_input_df.sort_values(time_col).reset_index(drop=True)
        actual_times = pd.DatetimeIndex(fut_input_df[time_col])
        if not actual_times.equals(expected_times):
            raise ValueError(f"未来数据时间不匹配：需要 {pred_len} 个连续的 {freq_ts} 分钟时间点，"
                             f"实际 {len(actual_times)} 条、唯一时间 {actual_times.nunique()} 个")
        if his_input_df.empty or his_input_df[time_col].duplicated().any():
            raise ValueError("历史数据为空或含重复时间")
        # 模型下载
        # predictor, version_tags = loading_model(registered_name,model_version)
        predictor, version_tags = loading_model_local(
            registered_name, model_version, model_path, base_model_path=base_model_path)
        logger.info(f"inference finished {registered_name}  对应alias={version_tags}")

        # 模型推理
        his_input_df["item_id"] = "series_0"
        fut_input_df["item_id"] = "series_0"
        forecast_df = predictor.predict_df(
            his_input_df,
            future_df=fut_input_df,
            context_length=seq_len,
            prediction_length=pred_len,
            quantile_levels=[0.2, 0.5, 0.8],
            id_column="item_id",
            timestamp_column=time_col,
            target=target_col
        )
        if len(forecast_df) != pred_len:
            raise ValueError(f"模型预测条数不匹配：期望 {pred_len}，实际 {len(forecast_df)}")
        if time_col not in forecast_df.columns or forecast_df[time_col].duplicated().any():
            raise ValueError("模型预测结果缺少时间列或存在重复时间")
        forecast_df = forecast_df.copy()
        forecast_df[time_col] = pd.to_datetime(forecast_df[time_col])
        forecast_df = forecast_df.set_index(time_col).reindex(expected_times)
        y_pred = forecast_df["predictions"].to_numpy()
        if not np.isfinite(y_pred).all():
            raise ValueError("模型预测结果时间不匹配或包含无效数值")
        # 预测值后处理，处于[0,1500]之间
        y_pred = np.clip(y_pred, a_min=0, a_max=1500)
        data = [
            {"ts": str(t), "pre_value": float(p)}
            for t, p in zip(fut_input_df[time_col], y_pred)
        ]

        logger.info(f"inference finished in {time.time() - t0}s")
        logger.info(f"\n================== 结束推理 ====================\n")

        return data, version_tags, registered_name


    except Exception as exc:
        raise ValueError(f"model inference failed: {str(exc)}")


def build_train_inputs(df, timecol, target_col, id_column):
    covariates = [i for i in df.columns if i not in [timecol, id_column, target_col]]
    # 原始口径：全部 27 个协变量均标为 known-future（future_covariates={c: None}）。
    inputs = []
    for item_id, group in df.groupby(id_column):
        inputs.append({
            "target": group[target_col].values,
            "past_covariates": {c: group[c].values for c in covariates},
            "future_covariates": {c: None for c in covariates},
        })
    return inputs


class FinetuneModeAuditCallback(TrainerCallback):
    """记录 Trainer 实际使用的模型，full 必须训练全部参数。"""
    def __init__(self, mode):
        self.mode = mode

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if BENCHMARK:
            keys = ("seed", "data_seed", "max_steps", "per_device_train_batch_size",
                    "learning_rate", "optim", "weight_decay", "adam_beta1", "adam_beta2",
                    "adam_epsilon", "max_grad_norm", "lr_scheduler_type", "warmup_steps",
                    "gradient_accumulation_steps", "dataloader_num_workers", "fp16", "bf16", "tf32")
            audit = {k: getattr(args, k) for k in keys}
            audit.update(mode=self.mode, dtype=str(next(model.parameters()).dtype))
            logger.info("BENCHMARK_TRAINER %s", json.dumps(audit, sort_keys=True))
            if args.fp16 or args.bf16 or args.tf32 or audit["dtype"] != "torch.float32":
                raise RuntimeError("训练精度与 FP32 对比设置不符")
        if ZERO_DROPOUT:
            # Chronos Attention 的 dropout 是浮点属性，其他层使用 nn.Dropout。
            rates = [m.p for m in model.modules() if isinstance(m, torch.nn.Dropout)]
            rates.extend(m.dropout for m in model.modules()
                         if isinstance(getattr(m, "dropout", None), (int, float)))
            if not rates or any(p != 0 for p in rates):
                raise ValueError("零 Dropout 实验未通过训练模型检查")
            logger.info("BENCHMARK_DROPOUT mode=%s checked=%d all_zero=true", self.mode, len(rates))
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info("实际训练方式=%s，可训练参数=%s/%s (%.2f%%)",
                    self.mode, trainable, total, 100 * trainable / total)
        if self.mode == "full" and (isinstance(model, PeftModel) or trainable != total):
            raise ValueError("full 微调要求所有模型参数可训练，不能使用冻结参数的 LoRA 模型")
        return control


def fit_with_seed(pipeline, train_inputs, fit_params):
    # Chronos 在创建 Trainer 之前就会初始化 LoRA。
    set_seed()
    params = dict(fit_params, seed=RANDOM_SEED, data_seed=RANDOM_SEED)
    if BENCHMARK:
        # Chronos 默认仅在 CUDA SM80 及以上开启 BF16 和 TF32。
        params.update(fp16=False, bf16=False, tf32=False, optim="adamw_torch_fused")
        audit = {k: v for k, v in params.items() if k not in ("callbacks", "output_dir")}
        logger.info("BENCHMARK_FIT %s", json.dumps(audit, sort_keys=True))
    return pipeline.fit(inputs=train_inputs, **params)


def make_finetune_version(model_fine_label, model_type):
    """微调模型目录名：modelFineLabel_时间，沿用原时间精度。"""
    time_format = "%Y%m%d%H%M" if model_type else "%Y%m%d"
    return f"{model_fine_label}_{datetime.now().strftime(time_format)}"


def model_train_chronos_full(sys_his,wea_his,pred_len,seq_len,freq_ts,time_col,target_col,model_type,
                model_path="/workspace/xgw/ts-models/chronos-2",
                model_finetune_path=None):
    try:
        set_seed()
        logger.info(f"\n================== 开始训练 ====================")
        logger.info("微调入口：model_train_chronos_full，finetune_mode=full，base=%s", model_path)
        t0 = time.time()

        # 基础格式化数据
        sys_his, wea_his = format_data([sys_his,wea_his],time_col,freq_ts,target_col)
        logger.info(f"data format finished. sys_his shape {sys_his.shape}, wea_his shape {wea_his.shape}")

        # 数据特征加工
        sys_his_df = sys_his.sort_values(time_col).reset_index(drop=True)
        sys_his_df = add_time_features(sys_his_df, time_col)
        sys_his_df = add_sys_feature(sys_his_df, target_col)
        item_id = "item_id"
        sys_his_df["item_id"] = 'series_0'
        wea_his_df = add_wea_feature(wea_his)
        logger.info(f"data process finished. sys_his shape {sys_his_df.shape}, wea_his shape {wea_his_df.shape}")

        # 特征筛选
        sys_his_df, wea_his_df = choose_train_data(sys_his_df,wea_his_df,time_col,target_col,item_id)
        logger.info(f"data choose finished. sys_his shape {sys_his_df.shape}, wea_his shape {wea_his_df.shape}")

        # 数据合并
        his_input_df = pd.merge(sys_his_df, wea_his_df, on=[time_col], how='left')
        logger.info(f"data merge finished. his_input_df shape {his_input_df.shape}")

        # 模型输入数据重构
        train_inputs = build_train_inputs(his_input_df, time_col, target_col, "item_id")
        logger.info(f"data build train input finished.")

        # ===== 训练前清一下显存缓存 =====
        clear_device_cache()
        log_device_memory("训练前")

        # 微调模型并按原时间版本保存到本地
        alias_version_tags = make_finetune_version("chronos2_full", model_type)
        # MLflow 微调记录和上传已停用。
        # client = GenericMlflowClient(experiment_name=experiment_name, mlflow_config=ml_cfg)
        output_root = Path(model_finetune_path if model_finetune_path is not None
                           else CURRENT_DIR / "save_model").expanduser().resolve()
        output_root.mkdir(parents=True, exist_ok=True)
        merged_model_dir = output_root / alias_version_tags
        if merged_model_dir.exists():
            raise FileExistsError(f"模型版本目录已存在，请保留后重试：{merged_model_dir}")

        t1 = time.time()
        # pipeline,_ = loading_model(registered_name,base_alias)
        pipeline,_ = loading_model_local(
            registered_name, base_alias, base_model_path=model_path)
        logger.info(f"模型加载 {time.time() - t1}s")

        _fit_cfg = dict(train_fit_params.get("chronos2_full", {}))
        _dropout = 0.0 if ZERO_DROPOUT else float(_fit_cfg.get("dropout_rate", 0.0))
        if ZERO_DROPOUT or _dropout > 0:
            # fit 内部 deepcopy model.config 后重建模型，改 config 即生效
            pipeline.model.config.dropout_rate = _dropout
            logger.info("全参微调模型 dropout_rate=%.3f", _dropout)
        with tempfile.TemporaryDirectory() as output_temp_dir:

            # ===== OOM 自动降 batch_size 重试 =====
            batch_size = 32
            min_batch_size = 4
            # 调优后的训练超参（selfconfig.train_fit_params，2026-12-30/31 搜索：E096）
            finetuned_pipeline = None

            while True:
                try:
                    fit_params = {
                        # validation_inputs=validation_inputs,
                        "output_dir": output_temp_dir,
                        "logging_steps": 50,
                        # eval_strategy=eval_strategy,
                        # eval_steps=eval_steps,
                        "report_to": "none",  # 关闭外部训练记录
                        "prediction_length": int(pred_len),
                        # "context_length": None,
                        "context_length": seq_len,
                        "num_steps": int(_fit_cfg.get("num_steps", 250)),
                        "learning_rate": float(_fit_cfg.get("learning_rate", 5e-5)),
                        "batch_size": batch_size,
                        "finetune_mode": "full",
                        "callbacks": [FinetuneModeAuditCallback("full")],
                        "weight_decay": 0.08,
                        "min_past": int(pred_len)
                    }
                    finetuned_pipeline = fit_with_seed(pipeline, train_inputs, fit_params)
                    break  # 成功就跳出重试循环

                except Exception as oom_exc:
                    if BENCHMARK or not is_oom_error(oom_exc):
                        raise
                    clear_device_cache()

                    if batch_size <= min_batch_size:
                        logger.error(f"batch_size 已降到最小值 {min_batch_size} 仍然 OOM，放弃重试")
                        raise ValueError(f"batch_size 已降到最小值 {min_batch_size} 仍然 OOM，放弃重试")

                    new_batch_size = max(batch_size // 2, min_batch_size)
                    logger.warning(f"设备 OOM，batch_size {batch_size} -> {new_batch_size}，清理显存后重试")
                    batch_size = new_batch_size

            # full 已是完整模型，直接保存全量微调后的权重。
            merged_model_dir.mkdir(exist_ok=False)
            finetuned_pipeline.save_pretrained(merged_model_dir)
            logger.info("微调模型已保存到本地：%s", merged_model_dir)

            # client.upload_artifact_model(
            #     local_model_path=merged_model_dir,
            #     model_name=registered_name,
            #     artifact_path=artifact_path,
            #     run_name=run_name,
            #     run_id=training_run_id,
            #     alias=alias_version_tags,
            #     params=params_dict,
            #     model_status=model_type
            # )


        logger.info(f"training finished in {time.time() - t0}s")
        logger.info(f"\n================== 结束训练 ====================\n")

        return [{"train": "ok"}], alias_version_tags, registered_name
    except Exception as exc:
        raise ValueError(f"model finetune failed: {str(exc)}")



def model_train_chronos_lora(sys_his,wea_his,pred_len,seq_len,freq_ts,time_col,target_col,model_type,
                model_path="/workspace/xgw/ts-models/chronos-2",
                model_finetune_path=None):
    try:
        set_seed()
        logger.info(f"\n================== 开始训练 ====================")
        logger.info("微调入口：model_train_chronos_lora，finetune_mode=lora，base=%s", model_path)
        t0 = time.time()

        # 基础格式化数据
        sys_his, wea_his = format_data([sys_his,wea_his],time_col,freq_ts,target_col)
        logger.info(f"data format finished. sys_his shape {sys_his.shape}, wea_his shape {wea_his.shape}")

        # 数据特征加工
        sys_his_df = sys_his.sort_values(time_col).reset_index(drop=True)
        sys_his_df = add_time_features(sys_his_df, time_col)
        sys_his_df = add_sys_feature(sys_his_df, target_col)
        item_id = "item_id"
        sys_his_df["item_id"] = 'series_0'
        wea_his_df = add_wea_feature(wea_his)
        logger.info(f"data process finished. sys_his shape {sys_his_df.shape}, wea_his shape {wea_his_df.shape}")

        # 特征筛选
        sys_his_df, wea_his_df = choose_train_data(sys_his_df,wea_his_df,time_col,target_col,item_id)
        logger.info(f"data choose finished. sys_his shape {sys_his_df.shape}, wea_his shape {wea_his_df.shape}")

        # 数据合并
        his_input_df = pd.merge(sys_his_df, wea_his_df, on=[time_col], how='left')
        logger.info(f"data merge finished. his_input_df shape {his_input_df.shape}")

        # 模型输入数据重构
        train_inputs = build_train_inputs(his_input_df, time_col, target_col, "item_id")
        logger.info(f"data build train input finished.")

        # ===== 训练前清一下显存缓存 =====
        clear_device_cache()
        log_device_memory("训练前")

        # 微调模型并按原时间版本保存到本地
        alias_version_tags = make_finetune_version("chronos2_lora", model_type)
        # MLflow 微调记录和上传已停用。
        # client = GenericMlflowClient(experiment_name=experiment_name, mlflow_config=ml_cfg)
        output_root = Path(model_finetune_path if model_finetune_path is not None
                           else CURRENT_DIR / "save_model").expanduser().resolve()
        output_root.mkdir(parents=True, exist_ok=True)
        merged_model_dir = output_root / alias_version_tags
        if merged_model_dir.exists():
            raise FileExistsError(f"模型版本目录已存在，请保留后重试：{merged_model_dir}")

        t1 = time.time()
        # pipeline,_ = loading_model(registered_name,base_alias)
        pipeline,_ = loading_model_local(
            registered_name, base_alias, base_model_path=model_path)
        logger.info(f"模型加载 {time.time() - t1}s")

        with tempfile.TemporaryDirectory() as output_temp_dir:

            # ===== OOM 自动降 batch_size 重试 =====
            batch_size = 32
            min_batch_size = 4
            # 调优后的训练超参（selfconfig.train_fit_params，2026-12-30 搜索：E055）
            _fit_cfg = dict(train_fit_params.get("chronos2_lora", {}))
            lora_finetuned_pipeline = None
            lora_config = {
                "r": 8,  # 秩（rank），常用 4~16
                "lora_alpha": 16,  # 缩放因子，通常设为 r 的 2 倍
                "lora_dropout": 0.0 if ZERO_DROPOUT else 0.2,
                "bias": "none",  # 不训练 bias（"none", "all", "lora_only"）
                "target_modules": ["q", "v"],  # "wi", "wo"],
            }

            while True:
                try:
                    fit_params = {
                        # validation_inputs=validation_inputs,
                        "output_dir": output_temp_dir,
                        "logging_steps": 50,
                        # eval_strategy=eval_strategy,
                        # eval_steps=eval_steps,
                        "report_to": "none",  # 关闭外部训练记录
                        "prediction_length": int(pred_len),
                        # "context_length": None,
                        "context_length": seq_len,
                        "num_steps": int(_fit_cfg.get("num_steps", 250)),
                        "learning_rate": float(_fit_cfg.get("learning_rate", 5e-5)),
                        "batch_size": batch_size,
                        "finetune_mode": "lora",
                        "callbacks": [FinetuneModeAuditCallback("lora")],
                        "lora_config": lora_config,
                        "weight_decay": 0.08,
                        "min_past": int(pred_len)
                    }
                    lora_finetuned_pipeline = fit_with_seed(pipeline, train_inputs, fit_params)
                    break  # 成功就跳出重试循环

                except Exception as oom_exc:
                    if BENCHMARK or not is_oom_error(oom_exc):
                        raise
                    clear_device_cache()

                    if batch_size <= min_batch_size:
                        logger.error(f"batch_size 已降到最小值 {min_batch_size} 仍然 OOM，放弃重试")
                        raise ValueError(f"batch_size 已降到最小值 {min_batch_size} 仍然 OOM，放弃重试")

                    new_batch_size = max(batch_size // 2, min_batch_size)
                    logger.warning(f"设备 OOM，batch_size {batch_size} -> {new_batch_size}，清理显存后重试")
                    batch_size = new_batch_size

            # 合并 LoRA 权重并保存完整模型到持久目录
            model = lora_finetuned_pipeline.model
            if hasattr(model, "merge_and_unload"):
                model = model.merge_and_unload()
            lora_finetuned_pipeline.model = model
            merged_model_dir.mkdir(exist_ok=False)
            lora_finetuned_pipeline.save_pretrained(merged_model_dir)
            logger.info("微调模型已保存到本地：%s", merged_model_dir)

            # client.upload_artifact_model(
            #     local_model_path=merged_model_dir,
            #     model_name=registered_name,
            #     artifact_path=artifact_path,
            #     run_name=run_name,
            #     run_id=training_run_id,
            #     alias=alias_version_tags,
            #     params=params_dict,
            #     model_status=model_type
            # )


        logger.info(f"training finished in {time.time() - t0}s")
        logger.info(f"\n================== 结束训练 ====================\n")

        return [{"train": "ok"}], alias_version_tags, registered_name
    except Exception as exc:
        raise ValueError(f"model finetune failed: {str(exc)}")


def model_train_old(sys_his,wea_his,pred_len,seq_len,freq_ts,time_col,target_col,model_type,
                model_path="/workspace/xgw/ts-models/chronos-2",
                model_finetune_path=None):
    try:
        set_seed()
        logger.info(f"\n================== 开始训练 ====================")
        t0 = time.time()

        # 基础格式化数据
        sys_his, wea_his = format_data([sys_his,wea_his],time_col,freq_ts,target_col)
        logger.info(f"data format finished. sys_his shape {sys_his.shape}, wea_his shape {wea_his.shape}")

        # 数据特征加工
        sys_his_df = sys_his.sort_values(time_col).reset_index(drop=True)
        sys_his_df = add_time_features(sys_his_df, time_col)
        sys_his_df = add_sys_feature(sys_his_df, target_col)
        item_id = "item_id"
        sys_his_df["item_id"] = 'series_0'
        wea_his_df = add_wea_feature(wea_his)
        logger.info(f"data process finished. sys_his shape {sys_his_df.shape}, wea_his shape {wea_his_df.shape}")

        # 特征筛选
        sys_his_df, wea_his_df = choose_train_data(sys_his_df,wea_his_df,time_col,target_col,item_id)
        logger.info(f"data choose finished. sys_his shape {sys_his_df.shape}, wea_his shape {wea_his_df.shape}")

        # 数据合并
        his_input_df = pd.merge(sys_his_df, wea_his_df, on=[time_col], how='left')
        logger.info(f"data merge finished. his_input_df shape {his_input_df.shape}")

        # 模型输入数据重构
        train_inputs = build_train_inputs(his_input_df, time_col, target_col, "item_id")
        logger.info(f"data build train input finished.")

        # ===== 训练前清一下显存缓存 =====
        clear_device_cache()
        log_device_memory("训练前")

        # 微调模型并按原时间版本保存到本地
        if model_type:
            alias_version_tags = datetime.now().strftime("%Y%m%d%H%M")
        else:
            alias_version_tags = datetime.now().strftime("%Y%m%d")
        # MLflow 微调记录和上传已停用。
        # client = GenericMlflowClient(experiment_name=experiment_name, mlflow_config=ml_cfg)
        output_root = Path(model_finetune_path if model_finetune_path is not None
                           else CURRENT_DIR / "save_model").expanduser().resolve()
        output_root.mkdir(parents=True, exist_ok=True)
        merged_model_dir = output_root / alias_version_tags
        if merged_model_dir.exists():
            raise FileExistsError(f"模型版本目录已存在，请保留后重试：{merged_model_dir}")

        t1 = time.time()
        # pipeline,_ = loading_model(registered_name,base_alias)
        pipeline,_ = loading_model_local(
            registered_name, base_alias, base_model_path=model_path)
        logger.info(f"模型加载 {time.time() - t1}s")

        with tempfile.TemporaryDirectory() as output_temp_dir:

            # ===== OOM 自动降 batch_size 重试 =====
            batch_size = 32
            min_batch_size = 4
            # 调优后的训练超参（selfconfig.train_fit_params，2026-12-30 搜索：E055）
            _fit_cfg = dict(train_fit_params.get("chronos2_lora", {}))
            lora_finetuned_pipeline = None
            lora_config = {
                "r": 8,  # 秩（rank），常用 4~16
                "lora_alpha": 16,  # 缩放因子，通常设为 r 的 2 倍
                "lora_dropout": 0.0 if ZERO_DROPOUT else 0.2,
                "bias": "none",  # 不训练 bias（"none", "all", "lora_only"）
                "target_modules": ["q", "v"],  # "wi", "wo"],
            }

            while True:
                try:
                    fit_params = {
                        # validation_inputs=validation_inputs,
                        "output_dir": output_temp_dir,
                        "logging_steps": 50,
                        # eval_strategy=eval_strategy,
                        # eval_steps=eval_steps,
                        "report_to": "none",  # 关闭外部训练记录
                        "prediction_length": int(pred_len),
                        # "context_length": None,
                        "context_length": seq_len,
                        "num_steps": int(_fit_cfg.get("num_steps", 250)),
                        "learning_rate": float(_fit_cfg.get("learning_rate", 5e-5)),
                        "batch_size": batch_size,
                        "finetune_mode": "lora",
                        "lora_config": lora_config,
                        "weight_decay": 0.08,
                        "min_past": int(pred_len)
                    }
                    lora_finetuned_pipeline = fit_with_seed(pipeline, train_inputs, fit_params)
                    break  # 成功就跳出重试循环

                except Exception as oom_exc:
                    if BENCHMARK or not is_oom_error(oom_exc):
                        raise
                    clear_device_cache()

                    if batch_size <= min_batch_size:
                        logger.error(f"batch_size 已降到最小值 {min_batch_size} 仍然 OOM，放弃重试")
                        raise ValueError(f"batch_size 已降到最小值 {min_batch_size} 仍然 OOM，放弃重试")

                    new_batch_size = max(batch_size // 2, min_batch_size)
                    logger.warning(f"设备 OOM，batch_size {batch_size} -> {new_batch_size}，清理显存后重试")
                    batch_size = new_batch_size

            # 合并 LoRA 权重并保存完整模型到持久目录
            model = lora_finetuned_pipeline.model
            if hasattr(model, "merge_and_unload"):
                model = model.merge_and_unload()
            lora_finetuned_pipeline.model = model
            merged_model_dir.mkdir(exist_ok=False)
            lora_finetuned_pipeline.save_pretrained(merged_model_dir)
            logger.info("微调模型已保存到本地：%s", merged_model_dir)

            # client.upload_artifact_model(
            #     local_model_path=merged_model_dir,
            #     model_name=registered_name,
            #     artifact_path=artifact_path,
            #     run_name=run_name,
            #     run_id=training_run_id,
            #     alias=alias_version_tags,
            #     params=params_dict,
            #     model_status=model_type
            # )


        logger.info(f"training finished in {time.time() - t0}s")
        logger.info(f"\n================== 结束训练 ====================\n")

        return [{"train": "ok"}], alias_version_tags, registered_name
    except Exception as exc:
        raise ValueError(f"model finetune failed: {str(exc)}")


def model_train(sys_his, wea_his, pred_len, seq_len, freq_ts, time_col,
                target_col, model_type, model_finetune_path=None,
                model_fine_label=None, model_path=None):
    """按 local_test.modelFineLabel 调用已有微调函数并返回结果。"""
    trainers = {
        "chronos2_lora": model_train_chronos_lora,
        "chronos2_full": model_train_chronos_full,
    }
    label = local_config.modelFineLabel if model_fine_label is None else model_fine_label
    if label not in trainers:
        raise ValueError(f"不支持的 modelFineLabel: {label}，可选：{list(trainers)}")
    output_path = local_config.modelFinetunePath if model_finetune_path is None else model_finetune_path
    base_path = local_config.baseChronosPath if model_path is None else model_path
    logger.info("微调分发：modelFineLabel=%s，函数=%s", label, trainers[label].__name__)
    return trainers[label](
        sys_his=sys_his,
        wea_his=wea_his,
        pred_len=pred_len,
        seq_len=seq_len,
        freq_ts=freq_ts,
        time_col=time_col,
        target_col=target_col,
        model_type=model_type,
        model_path=base_path,
        model_finetune_path=output_path,
    )


def upload_merge_model(base_model_dir,lora_model_dir,alias_version_tags):
    """
    上传本地"""
    def _validate_json_file(path: Path, label: str = "config.json"):
        """确保文件存在、非空、且是合法 JSON。"""
        if not path.is_file():
            raise RuntimeError(f"{label} 不存在: {path}")
        size = path.stat().st_size
        if size == 0:
            raise RuntimeError(f"{label} 是空文件 (0 字节): {path}")
        with open(path, "r", encoding="utf-8") as f:
            json.load(f)  # 格式不对这里直接抛异常
        logger.info(f"{label} 校验通过，大小 {size} 字节: {path}")


    # base_model_dir = r"/data/workspace_xw_project/workspace_xw/model/chronos2"
    # lora_model_dir = r"/data/workspace_xw_project/workspace_xw/shanxi_rtprice/result/chronos_with_zs_selfseclect_20260723_1150/lora_model/finetuned-ckpt"

    client = GenericMlflowClient(experiment_name=experiment_name, mlflow_config=ml_cfg)
    base_model_dir = Path(base_model_dir)
    lora_model_dir = Path(lora_model_dir)

    if not (base_model_dir / "config.json").is_file():
        raise FileNotFoundError(f"Base model config not found: {base_model_dir}")
    if not (lora_model_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"LoRA adapter config not found: {lora_model_dir}")

    with TemporaryDirectory() as temp_dir:
        merged_model_dir = Path(temp_dir) / "merged-model"

        pipeline = Chronos2Pipeline.from_pretrained(str(base_model_dir), device_map=get_runtime_device())
        lora_model = PeftModel.from_pretrained(pipeline.model, str(lora_model_dir))
        pipeline.model = lora_model.merge_and_unload()
        pipeline.save_pretrained(merged_model_dir)

        # ===== 上传前：本地校验，坏文件绝不上传 =====
        _validate_json_file(merged_model_dir / "config.json")
        safetensor_path = merged_model_dir / "model.safetensors"
        if not safetensor_path.is_file() or safetensor_path.stat().st_size == 0:
            raise RuntimeError(f"model.safetensors 缺失或为空: {safetensor_path}")
        logger.info(f"model.safetensors 大小 {safetensor_path.stat().st_size / 1024**2:.1f} MB")

        # alias_version_tags = client.next_available_date_alias(registered_name)
        # run_name = alias_version_tags
        # run_name = alias_version_tags ='20260723'  #datetime.now().strftime("%Y%m%d")   #'20260723'
        run_name = alias_version_tags
        client.upload_artifact_model(
            local_model_path=merged_model_dir,
            model_name=registered_name,
            artifact_path=artifact_path,
            run_name=run_name,
            alias=alias_version_tags,
            params={
                "finetune_mode": "lora_merged",
                "base_model_path": str(base_model_dir),
                "lora_adapter_path": str(lora_model_dir),
            },
        )

        # ===== 上传后：用 alias 重新下载一份，校验服务端存的是否完整 =====
        verify_local_path = client.download_model_file(registered_name, alias=alias_version_tags)
        verify_config_path = verify_local_path / "config.json"
        if not verify_config_path.is_file():
            # 有的上传方式是嵌套在 finetuned-ckpt 子目录下，兜底找一下
            candidates = list(verify_local_path.rglob("config.json"))
            if not candidates:
                raise RuntimeError(f"回读校验失败：在 {verify_local_path} 下找不到 config.json")
            verify_config_path = candidates[0]

        _validate_json_file(verify_config_path, label="上传后回读的 config.json")
        logger.info(f"上传后校验通过，服务端文件完整: {verify_config_path}")


def upload_base_model(base_model_dir):
    '''
    用于上传本地初始模型
    '''
    # base_model_dir=r"/data/workspace_xw_project/workspace_xw/model/chronos2"
  
    client = GenericMlflowClient(experiment_name=experiment_name,mlflow_config=ml_cfg)
    base_model_dir = Path(base_model_dir)

    if not (base_model_dir / "config.json").is_file():
        raise FileNotFoundError(f"Base model config not found: {base_model_dir}")

    # 4. 上传完整模型
    run_name = datetime.now().strftime("%Y%m%d")
    print(run_name)
    client.upload_artifact_model(
        local_model_path=base_model_dir,
        model_name=registered_name,
        artifact_path=artifact_path,
        run_name=run_name,
        alias=base_alias,
        params={
            "base_mode": "chronos2",
            "base_model_path": str(base_model_dir)
        },
    )
    print('upload_base_model success!')


if __name__ == "__main__":

    # 模型上传
    ## 第一步：本地原生模型上传mlflow
    base_model_dir = r"/workspace/xgw/ts-models/chronos-2"
    upload_base_model(base_model_dir)

    ## 第二步：本地微调后模型上传mlfow
    run_name = alias_version_tags = '20260901' # 多个版本更新run_name即可
    base_model_dir = r"/workspace/xgw/ts-models/chronos-2"
    lora_model_dir = r"/workspace/xgw/shanxi-da/xgw_code/sx_price/sx-daprice/model-v2"
    upload_merge_model(base_model_dir,lora_model_dir,alias_version_tags)
