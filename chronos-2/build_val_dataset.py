# -*- coding: utf-8 -*-
"""构建验证数据集：用 12 月份训练数据中的真实价格验证三路推理输出（基模 / 全参 / LoRA）。"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

import local_test as cfg

OUTPUT_LIST = [
    ("base", "chronos2_base"),
    ("full", "chronos2_full"),
    ("lora", "chronos2_lora"),
]

VAL_DIR = CURRENT_DIR / "validation_data"


def resolve_model_dirs():
    """定位三路推理输出目录。基模固定 chronos2_base，微调模型取最新版本。"""
    model_dirs = {}
    for key, prefix in OUTPUT_LIST:
        if key == "base":
            version = "chronos2_base"
        else:
            version = cfg.latest_model_version(prefix)
            if version is None:
                raise FileNotFoundError(f"save_model 下未找到 {prefix}_* 模型版本")
        d = Path(cfg.save_result_root_path) / version
        if not d.is_dir():
            cands = sorted(
                (p for p in Path(cfg.save_result_root_path).iterdir() if p.is_dir() and p.name.startswith(f"{prefix}_")),
                key=lambda p: (p.stat().st_mtime, p.name),
            )
            if not cands:
                raise FileNotFoundError(f"output_data 下未找到 {prefix} 推理结果目录")
            d = cands[-1]
        model_dirs[key] = d
    return model_dirs


def latest_result_csv(model_dir, date):
    """取某模型某预测时点最新的 result CSV（按文件名时间戳）。"""
    cands = sorted(model_dir.glob(f"result_*_{date}.csv"))
    if not cands:
        # 兼容不带日期后缀的结果（如早期 single-run 输出）
        cands = sorted(model_dir.glob("result_*.csv"))
    if not cands:
        raise FileNotFoundError(f"{model_dir} 下未找到 {date} 的推理结果 CSV")
    return cands[-1]


def load_actual_december():
    """读取训练数据（ossSysHis）中 12 月份的真实目标值。"""
    sys_fine, _ = cfg.find_fine_files()
    df = pd.read_csv(sys_fine, encoding="utf-8-sig")
    df[cfg.timeCol] = pd.to_datetime(df[cfg.timeCol])
    dec = df[df[cfg.timeCol] >= pd.Timestamp("2026-12-01")][[cfg.timeCol, cfg.targetCol]]
    dec = dec.dropna(subset=[cfg.targetCol]).sort_values(cfg.timeCol)
    return dec.rename(columns={cfg.targetCol: "actual"}), sys_fine


def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    abs_err = np.abs(err)
    ss_res = np.sum(err ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    nz = np.abs(y_true) > 1e-9
    return {
        "n": int(len(y_true)),
        "mae": float(abs_err.mean()),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "wape": float(abs_err.sum() / np.abs(y_true).sum()) if np.abs(y_true).sum() else float("nan"),
        "mape": float(np.mean(abs_err[nz] / np.abs(y_true[nz]))) if nz.any() else float("nan"),
        "r2": float(1 - ss_res / ss_tot) if ss_tot else float("nan"),
        "corr": float(np.corrcoef(y_true, y_pred)[0, 1]) if len(y_true) > 1 else float("nan"),
        "bias": float(err.mean()),
    }


def main():
    VAL_DIR.mkdir(parents=True, exist_ok=True)
    actual, sys_fine = load_actual_december()
    if actual.empty:
        raise RuntimeError(f"训练数据中未找到 12 月份数据: {sys_fine}")
    dates = cfg.list_infer_dates()
    if not dates:
        raise RuntimeError(f"未找到任何推理时点: {cfg.INFER_DIR}")

    model_dirs = resolve_model_dirs()
    print("模型目录:", {k: str(v) for k, v in model_dirs.items()})
    print("训练数据:", sys_fine)

    for date in dates:
        merged = actual.copy()
        for key, _ in OUTPUT_LIST:
            csv_path = latest_result_csv(model_dirs[key], date)
            pred = pd.read_csv(csv_path, encoding="utf-8-sig")
            pred[cfg.timeCol] = pd.to_datetime(pred[cfg.timeCol])
            merged = merged.merge(pred[[cfg.timeCol]], on=cfg.timeCol, how="inner")
            print(f"[{date}] {key}: {csv_path}")
        merged = merged.drop_duplicates(subset=[cfg.timeCol]).sort_values(cfg.timeCol)
        if merged.empty:
            raise RuntimeError(f"[{date}] 预测结果与 12 月真实值无重叠")
        merged[cfg.timeCol] = merged[cfg.timeCol].dt.strftime("%Y-%m-%d %H:%M:%S")
        merged = merged[[cfg.timeCol, "actual"]]
        merged.to_csv(VAL_DIR / f"val_dataset_{date}.csv", index=False, encoding="utf-8-sig")
        print(f"[{date}] 验证样本 {len(merged)} 条")

    # 清理旧版多余输出，仅保留三个验证数据文件
    for p in VAL_DIR.iterdir():
        if p.is_file() and p.name not in {f"val_dataset_{d}.csv" for d in dates}:
            p.unlink()
            print(f"已删除多余文件: {p}")


if __name__ == "__main__":
    main()
