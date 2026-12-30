# -*- coding: utf-8 -*-
"""本地测试/推理/微调公共配置与数据定位工具。"""

import glob
import os
import re
from pathlib import Path

import pandas as pd

CURRENT_DIR = Path(__file__).resolve().parent
INPUT_DATA_ROOT = CURRENT_DIR / "input_data" / "sx-daprice-v3"
FINE_DIR = INPUT_DATA_ROOT / "fine"
INFER_DIR = INPUT_DATA_ROOT / "infer"

timeCol = "ts"
targetCol = "day_ahead_clearing_price"
freqTs = 15  # 时间粒度（分钟）
seqLen = 96 * 14  # 上下文长度：14 天
predLen = 96 * 7  # 预测长度：7 天

modelFineLabel = "chronos2_full"  # 微调模型类型：chronos2_lora / chronos2_full
modelVersion = "chronos2_base"  # 读取模型版本
_candidate_base_paths = [
    os.environ.get("CHRONOS_BASE_MODEL_PATH", ""),
    "/data/hw-xyf/model/chronos-2",  # GPU 主机
    "/mnt/model/chronos-2",           # NPU 容器
]
baseChronosPath = next((p for p in _candidate_base_paths if p and Path(p).is_dir()), "/data/hw-xyf/model/chronos-2")  # chronos 基础模型路径
modelFinetunePath = str(CURRENT_DIR / "save_model")  # 微调模型保存路径
save_result_root_path = str(CURRENT_DIR / "output_data")  # 预测结果保存路径


def _latest(paths):
    return max(paths, key=lambda p: (os.path.getmtime(p), p))


def find_fine_files():
    """在 input_data/sx-daprice-v3/fine 下查找最新的系统/气象微调训练数据。"""
    sys_files = glob.glob(str(FINE_DIR / "*ossSysHis*.csv"))
    wea_files = glob.glob(str(FINE_DIR / "*ossWeaHis*.csv"))
    if not sys_files:
        raise FileNotFoundError(f"fine 目录下未找到 *ossSysHis*.csv: {FINE_DIR}")
    if not wea_files:
        raise FileNotFoundError(f"fine 目录下未找到 *ossWeaHis*.csv: {FINE_DIR}")
    return _latest(sys_files), _latest(wea_files)


def list_infer_dates():
    """解析预测时点（优先 预测时点.txt，其次 infer 下的 8 位日期目录）。"""
    dates = []
    txt = INFER_DIR / "预测时点.txt"
    if txt.is_file():
        dates = re.findall(r"(?m)^\s*(\d{8})\s*$", txt.read_text(encoding="utf-8", errors="ignore"))
    if not dates and INFER_DIR.is_dir():
        dates = [p.name for p in INFER_DIR.iterdir() if p.is_dir() and re.fullmatch(r"\d{8}", p.name)]
    return sorted(set(dates))


def find_infer_files(date):
    """返回某个预测时点的四份推理输入文件路径。"""
    date = str(date)
    d = INFER_DIR / date
    if not d.is_dir():
        raise FileNotFoundError(f"推理时点目录不存在: {d}")
    keys = ["sys_his", "sys_fut", "wea_his", "wea_fut"]
    paths = {}
    for i, key in enumerate(keys, 1):
        found = []
        for pattern in (f"*inferenceFile{i}_{date}_*.csv", f"*inferenceFile{i}_*.csv", f"*File{i}*.csv"):
            found = sorted(glob.glob(str(d / pattern)))
            if found:
                break
        if not found:
            raise FileNotFoundError(f"未找到 {date} 的 inferenceFile{i} 推理数据: {d}")
        paths[key] = found[0]
    return paths


def load_infer_data(date):
    """加载某个预测时点的 (sys_his, wea_his, sys_fut, wea_fut) DataFrame。"""
    files = find_infer_files(date)
    return (
        pd.read_csv(files["sys_his"], encoding="utf-8-sig"),
        pd.read_csv(files["wea_his"], encoding="utf-8-sig"),
        pd.read_csv(files["sys_fut"], encoding="utf-8-sig"),
        pd.read_csv(files["wea_fut"], encoding="utf-8-sig"),
    )


def latest_model_version(label="chronos2_full", model_root=None):
    """返回 save_model 下指定前缀的最新模型版本目录名，没有则返回 None。"""
    root = Path(model_root or modelFinetunePath)
    if not root.is_dir():
        return None
    cands = [p for p in root.iterdir() if p.is_dir() and p.name.startswith(f"{label}_")]
    if not cands:
        return None
    return sorted(cands, key=lambda p: (p.stat().st_mtime, p.name))[-1].name


try:
    ossSysFine, ossWeaFine = find_fine_files()
except Exception:
    ossSysFine, ossWeaFine = "", ""

_infer_dates = list_infer_dates()
if _infer_dates:
    try:
        _f = find_infer_files(_infer_dates[-1])
        ossSysHis, ossSysFut = _f["sys_his"], _f["sys_fut"]
        ossWeaHis, ossWeaFut = _f["wea_his"], _f["wea_fut"]
        preDate = _infer_dates[-1]
    except Exception:
        ossSysHis = ossSysFut = ossWeaHis = ossWeaFut = ""
        preDate = ""
else:
    ossSysHis = ossSysFut = ossWeaHis = ossWeaFut = ""
    preDate = ""
