# -*- coding: utf-8 -*-
"""LoRA 微调推理测试：遍历 input_data/sx-daprice-v3/infer 下所有预测时点并保存预测结果。"""

import argparse
from datetime import datetime
import json
import sys
from pathlib import Path

import pandas as pd

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

import local_test as cfg


def save_local(result, suffix=None):
    """将预测结果按实际模型版本保存为本地 JSON 和 CSV。"""
    if not isinstance(result, dict):
        raise ValueError("接口返回结果不是字典格式")
    if result.get("code") != 1:
        raise ValueError(f"预测接口返回失败：{result.get('msg', '未知错误')}")

    data = result.get("data")
    if not isinstance(data, list) or not data:
        raise ValueError("接口返回结果中的 data 不是有效列表")

    result_df = pd.DataFrame(data)
    current_time = datetime.now().strftime("%Y%m%d%H%M")
    tag = f"_{suffix}" if suffix else ""
    csv_name = f"result_{current_time}{tag}.csv"
    json_name = f"result_{current_time}{tag}.json"

    version = str(result.get("modelVersion", cfg.modelVersion))
    if version == "base":
        version = "chronos2_base"
    result = dict(result, modelVersion=version)
    if version in (".", "..") or "/" in version or "\\" in version:
        raise ValueError("模型版本不能包含目录分隔符")
    output_dir = Path(cfg.save_result_root_path) / version
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / csv_name
    json_path = output_dir / json_name
    result_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    with json_path.open("w", encoding="utf-8") as json_file:
        json.dump(result, json_file, ensure_ascii=False, indent=2)
    return csv_path, json_path


def test_inference(ossSysHis, ossWeaHis, ossSysFut, ossWeaFut, preDate, modelVersion):
    import requests

    url = "http://127.0.0.1:8090/shanxi/sx-daprice-v2/inference"
    payload = {
        "ossSysHis": ossSysHis,
        "ossWeaHis": ossWeaHis,
        "ossSysFut": ossSysFut,
        "ossWeaFut": ossWeaFut,
        "preDate": preDate,
        "modelVersion": modelVersion,
        "seqLen": cfg.seqLen,
        "predLen": cfg.predLen,
        "freqTs": cfg.freqTs,
        "timeCol": cfg.timeCol,
        "targetCol": cfg.targetCol,
        "baseChronosPath": cfg.baseChronosPath,
        "modelFinetunePath": cfg.modelFinetunePath,
    }
    response = requests.post(url, json=payload, timeout=600)
    print(response.text)
    response.raise_for_status()
    result = response.json()
    save_local(result, suffix=preDate)
    return result


def resolve_model_version():
    parser = argparse.ArgumentParser(description="LoRA 微调模型推理测试")
    parser.add_argument(
        "modelVersion",
        help="必传：模型版本名（如 chronos2_lora_202612301510）或模型目录路径（如 save_model/chronos2_lora_202612301510）",
    )
    args = parser.parse_args()
    raw = str(args.modelVersion).strip()
    if not raw:
        raise SystemExit("必须指定模型版本或模型目录路径")
    as_path = Path(raw).expanduser()
    if as_path.is_dir():
        model_root = str(as_path.resolve().parent)
        model_version = as_path.resolve().name
    else:
        model_root = cfg.modelFinetunePath
        model_version = raw
    if not Path(model_root, model_version).is_dir():
        raise SystemExit(f"模型不存在: {Path(model_root, model_version)}")
    return model_version, model_root


def main():
    model_version, model_root = resolve_model_version()
    from model_service import model_predict

    dates = cfg.list_infer_dates()
    if not dates:
        raise RuntimeError(f"未找到任何推理时点: {cfg.INFER_DIR}")
    print(f"LoRA 微调模型推理: {model_version} | 推理时点: {dates}")
    for date in dates:
        sys_his, wea_his, sys_fut, wea_fut = cfg.load_infer_data(date)
        data, version_tags, model_name = model_predict(
            sys_his=sys_his,
            wea_his=wea_his,
            sys_fut=sys_fut,
            wea_fut=wea_fut,
            pre_date=date,
            seq_len=cfg.seqLen,
            pred_len=cfg.predLen,
            freq_ts=cfg.freqTs,
            time_col=cfg.timeCol,
            target_col=cfg.targetCol,
            model_version=model_version,
            model_path=model_root,
            base_model_path=cfg.baseChronosPath,
        )
        result = {
            "code": 1,
            "data": data,
            "modelVersion": version_tags,
            "modelName": model_name,
        }
        csv_path, json_path = save_local(result, suffix=date)
        print(f"[{date}] 推理完成：{len(data)} 条 | 模型版本：{version_tags} | 保存：{json_path}")


if __name__ == "__main__":
    main()
