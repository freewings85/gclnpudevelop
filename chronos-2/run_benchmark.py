"""单卡 A800 / 950DT 对比实验：基模评估、微调、重新加载本次权重并评估。"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import local_test as cfg
from build_val_dataset import VAL_DIR, compute_metrics
from selfconfig import RANDOM_SEED
from train_precision import PRECISIONS, expected_flags


def checked_series(frame, date, column):
    expected = pd.date_range(pd.to_datetime(date), periods=cfg.predLen,
                             freq=pd.Timedelta(minutes=cfg.freqTs), name=cfg.timeCol)
    times = pd.DatetimeIndex(pd.to_datetime(frame[cfg.timeCol]))
    if not times.sort_values().equals(expected):
        raise ValueError(f"{date} {column} 时间戳必须完整、唯一，覆盖全部 {cfg.predLen} 个点")
    values = pd.to_numeric(frame[column]).to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{date} {column} 含空值或非有限数值")
    return pd.Series(values, index=times, name=column).reindex(expected)


def score(version, date, frame):
    if not frame["actual"].abs().sum():
        raise ValueError(f"{date} 真实值全为零，无法计算 WAPE")
    metrics = compute_metrics(frame["actual"], frame["pre_value"])
    if not np.isfinite(metrics["wape"]):
        raise ValueError(f"{date} 无法计算 WAPE，请检查真实值绝对值之和")
    print(f"{version} {date} n={metrics['n']} WAPE={metrics['wape']:.6%}", flush=True)
    return dict(model_version=version, pre_date=date, n=metrics["n"],
                wape_pct=100 * metrics["wape"])


def evaluate(version, files, actuals, report_dir):
    rows, periods = [], []
    for date, actual in actuals.items():
        matches = [path for path in files if path.name.endswith(f"_{date}.csv")]
        if len(matches) != 1:
            raise ValueError(f"{version} {date} 本次预测文件数应为 1，实际为 {len(matches)}")
        pred = checked_series(pd.read_csv(matches[0]), date, "pre_value")
        frame = pd.concat([actual, pred], axis=1)
        frame.to_csv(report_dir / f"{version}_{date}.csv", encoding="utf-8-sig")
        rows.append(score(version, date, frame))
        periods.append(frame)
    rows.append(score(version, "ALL", pd.concat(periods, verify_integrity=True)))
    return rows


def execute(script, *args, zero_dropout=False, precision="default"):
    env = dict(os.environ, PYTHONHASHSEED=str(RANDOM_SEED), CHRONOS_BENCHMARK="1",
               CHRONOS_TRAIN_PRECISION=precision, CHRONOS_ZERO_DROPOUT="1" if zero_dropout else "0")
    # 由 Chronos 和 Trainer 决定混合精度，避免继承外部启动器的强制设置。
    env.pop("ACCELERATE_MIXED_PRECISION", None)
    subprocess.run([sys.executable, "-u", script, *args], cwd=cfg.CURRENT_DIR, env=env, check=True)


def run(modes, report_dir, *, zero_dropout=False, precision="default"):
    dates = cfg.list_infer_dates()
    if not dates:
        raise ValueError("未找到预测时点")
    actuals = {d: checked_series(pd.read_csv(VAL_DIR / f"val_dataset_{d}.csv"), d, "actual")
               for d in dates}
    rows = []
    # 补充实验仅微调，基模权重及其评估不受训练 Dropout 影响。
    for mode in (modes if zero_dropout else ["base", *modes]):
        if mode == "base":
            version = "chronos2_base"
            command = ["base_test.py"]
        else:
            prefix = {"lora": "ft", "full": "full"}[mode]
            root = Path(cfg.modelFinetunePath)
            pattern = f"chronos2_{mode}_*"
            before = set(root.glob(pattern))
            execute(f"{prefix}_test.py", zero_dropout=zero_dropout, precision=precision)
            created = [p for p in root.glob(pattern) if p.is_dir() and p not in before]
            if len(created) != 1:
                raise RuntimeError(f"无法唯一确定本次 {mode} 微调模型目录 {created}")
            version = created[0].name
            command = [f"{prefix}_infer_test.py", str(created[0])]

        output = Path(cfg.save_result_root_path) / version
        # 原始脚本的文件名精确到分钟，同一分钟再次推理会覆盖同名文件。
        previous = {p: p.stat().st_mtime_ns for p in output.glob("result_*.csv")}
        execute(*command)
        files = [p for p in output.glob("result_*.csv")
                 if previous.get(p) != p.stat().st_mtime_ns]
        rows.extend(evaluate(version, files, actuals, report_dir))
        pd.DataFrame(rows).to_csv(report_dir / "wape.csv", index=False, encoding="utf-8-sig")


def verify_base(base):
    # 两台机器上的预训练模型位于仓库外，配置与权重都必须一致。
    expected = {
        "config.json": "ef1143bfdc9c0376d9a056eefca46cb4b1ec3d0ffacd541ff56feb40fb708031",
        "model.safetensors": "ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42",
    }
    for name, digest in expected.items():
        sha = hashlib.sha256()
        with (base / name).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                sha.update(block)
        if sha.hexdigest() != digest:
            raise ValueError(f"基模 {name} 与对比实验基线不一致")
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["a800", "950dt"], required=True)
    parser.add_argument("--precision", choices=PRECISIONS, default="default",
                        help="训练精度：默认沿用各平台设置，可选 fp32 或 bf16 做同精度对照")
    parser.add_argument("--mode", choices=["base", "lora", "full", "all"], default="all",
                        help="每次先评估基模，默认再分别微调并评估 LoRA 和全参模型")
    parser.add_argument("--zero-dropout", action="store_true",
                        help="补充实验：仅运行指定微调和推理，关闭基模及 LoRA 的训练 Dropout")
    args = parser.parse_args()
    if args.zero_dropout and args.mode == "base":
        parser.error("--zero-dropout 需要选择 lora、full 或 all")
    import torch

    if args.device == "950dt":
        import torch_npu  # noqa: F401 注册 NPU 后端
        backend, target = torch.npu, "npu:0"
    else:
        backend, target = torch.cuda, "cuda:0"
    if not backend.is_available() or backend.device_count() != 1:
        raise SystemExit(f"请给实验容器分配一张 {args.device} 卡")
    device = backend.get_device_name(0)
    if args.device not in device.lower():
        raise SystemExit(f"设备不匹配，期望 {args.device}，当前为 {device}")
    os.environ["CHRONOS_DEVICE"] = target
    hashes = verify_base(Path(cfg.baseChronosPath))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    tag = args.precision + ("_dropout0_" if args.zero_dropout else "_")
    report_dir = cfg.CURRENT_DIR / "reports" / f"{args.device}_{tag}{stamp}"
    report_dir.mkdir(parents=True)
    settings = dict(device=device, base=hashes, seed=RANDOM_SEED, target=cfg.targetCol,
                    context_length=cfg.seqLen, prediction_length=cfg.predLen, freq=cfg.freqTs,
                    dates=cfg.list_infer_dates(), precision=args.precision,
                    expected_trainer=expected_flags(args.precision, target) if args.mode != "base" else None,
                    zero_dropout=args.zero_dropout)
    (report_dir / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(f"设备 {device} | 基模 {cfg.baseChronosPath} | 报告 {report_dir}", flush=True)
    modes = {"base": [], "lora": ["lora"], "full": ["full"], "all": ["lora", "full"]}
    run(modes[args.mode], report_dir, zero_dropout=args.zero_dropout, precision=args.precision)


if __name__ == "__main__":
    main()
