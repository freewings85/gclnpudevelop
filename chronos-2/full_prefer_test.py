# -*- coding: utf-8 -*-

from datetime import datetime
import json
from pathlib import Path
import tempfile
import sys, os, traceback


CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

# 运行参数统一在这里指定，不从 selfconfig.py 读取。
current_dir = Path(__file__).resolve().parent
input_data_path = os.path.join(current_dir, 'input_data')
timeCol = 'ts'
targetCol = "day_ahead_clearing_price"
freqTs = 15 # 时间粒度
seqLen = 96 * 14    # 上下文
predLen = 96 * 7    # 预测长度
preDate =  "20261222"   # 预测时点
modelFineLabel = 'chronos2_full' # 微调模型类型 chronos2_lora/chronos2_full
modelVersion = "chronos2_full_202612230219"   # 读取微调后模型；新版本示例 chronos2_lora_202612220622/chronos2_full_202612220624
_candidate_base_paths = [os.environ.get("CHRONOS_BASE_MODEL_PATH", ""), "/data/hw-xyf/model/chronos-2", "/mnt/model/chronos-2"]
baseChronosPath = next((p for p in _candidate_base_paths if p and os.path.isdir(p)), "/data/hw-xyf/model/chronos-2") # chronos基础模型路径
modelFinetunePath = os.path.join(current_dir, 'save_model') # 微调模型保存路径
save_result_root_path = os.path.join(current_dir, 'output_data') # 预测结果保存路径
ossSysHis = os.path.join(input_data_path, '模型推理输入_sx-daprice-v2_inferenceFile1_20261222_WT20261221120748088.csv')
ossSysFut = os.path.join(input_data_path, '模型推理输入_sx-daprice-v2_inferenceFile2_20261222_WT20261221120751147.csv')
ossWeaHis = os.path.join(input_data_path, '模型推理输入_sx-daprice-v2_inferenceFile3_20261222_WT20261221120754210.csv')
ossWeaFut = os.path.join(input_data_path, '模型推理输入_sx-daprice-v2_inferenceFile4_20261222_WT20261221120757298.csv')
ossSysFine = os.path.join(input_data_path, '算法训练集_微调训练集_系统_20260101_20261130_WT20261222125758981.csv')
ossWeaFine = os.path.join(input_data_path, '算法训练集_微调训练集_气象_20260101_20261130_WT20261222125732721.csv')


# def upload_result_to_oss(result) -> dict[str, str]:
#     """将预测结果按实际模型版本保存为本地 JSON 和 CSV。"""

#     if not isinstance(result, dict):
#         raise ValueError("接口返回结果不是字典格式")
#     if result.get("code") != 1:
#         raise ValueError( f"预测接口返回失败：{result.get('msg', '未知错误')}")

#     data = result.get("data")
#     if not isinstance(data, list) or not data:
#         raise ValueError("接口返回结果中的 data 不是有效列表")

#     # 生成 CSV 数据
#     result_df = pd.DataFrame(data)

#     current_time = datetime.now().strftime("%Y%m%d%H%M")
#     csv_name = f"result_{current_time}.csv"
#     json_name = f"result_{current_time}.json"
#     csv_oss_path = save_result_root_path+csv_name
#     json_oss_path = save_result_root_path+json_name

#     # 写入临时文件并上传
#     with tempfile.TemporaryDirectory() as temp_dir:
#         temp_dir_path = Path(temp_dir)

#         local_csv_path = temp_dir_path / csv_name
#         local_json_path = temp_dir_path / json_name

#         result_df.to_csv(local_csv_path,index=False, encoding="utf-8-sig",)

#         # JSON：保存接口完整返回内容
#         with local_json_path.open("w",encoding="utf-8",) as json_file:
#             json.dump(result, json_file,ensure_ascii=False, indent=2,)

#         oss_client.upload_file(str(local_csv_path),csv_oss_path,)
#         oss_client.upload_file(str(local_json_path),json_oss_path,)

#     print(f"CSV 结果已上传：{csv_oss_path}")
#     print(f"JSON 结果已上传：{json_oss_path}")

#     return {"csv": csv_oss_path,"json": json_oss_path}


def save_local(result):
    """将预测结果按实际模型版本保存为本地 JSON 和 CSV。"""
    
    if not isinstance(result, dict):
        raise ValueError("接口返回结果不是字典格式")
    if result.get("code") != 1:
        raise ValueError( f"预测接口返回失败：{result.get('msg', '未知错误')}")

    data = result.get("data")
    if not isinstance(data, list) or not data:
        raise ValueError("接口返回结果中的 data 不是有效列表")

    # 生成 CSV 数据
    result_df = pd.DataFrame(data)

    current_time = datetime.now().strftime("%Y%m%d%H%M")
    csv_name = f"result_{current_time}.csv"
    json_name = f"result_{current_time}.json"
    # output_dir = Path(save_result_root_path)
    version = str(result.get("modelVersion", modelVersion))
    if version == "base":
        version = "chronos2_base"
    result = dict(result, modelVersion=version)
    if version in (".", "..") or "/" in version or "\\" in version:
        raise ValueError("模型版本不能包含目录分隔符")
    output_dir = Path(save_result_root_path) / version
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / csv_name
    json_path = output_dir / json_name

    result_df.to_csv(csv_path,index=False, encoding="utf-8-sig",)

    # JSON：保存接口完整返回内容
    with json_path.open("w",encoding="utf-8",) as json_file:
        json.dump(result, json_file,ensure_ascii=False, indent=2,)


import requests
def test_inference(ossSysHis,ossWeaHis,ossSysFut,ossWeaFut,preDate,modelVersion):
    url = "http://127.0.0.1:8090/shanxi/sx-daprice-v2/inference"
    payload = {
        "ossSysHis": ossSysHis,
        "ossWeaHis": ossWeaHis,
        "ossSysFut": ossSysFut,
        "ossWeaFut": ossWeaFut,
        "preDate": preDate,
        "modelVersion": modelVersion,
        "seqLen": seqLen,
        "predLen": predLen,
        "freqTs": freqTs,
        "timeCol": timeCol,
        "targetCol": targetCol,
        "baseChronosPath": baseChronosPath,
        "modelFinetunePath": modelFinetunePath,
    }

    response = requests.post(url, json=payload, timeout=600,)
    print(response.text)
    response.raise_for_status()
    result = response.json()

    save_local(result)
    return result


def test_finetune(ossSysHis, ossWeaHis):
    url = "http://127.0.0.1:8090/shanxi/sx-daprice-v2/finetune"
    payload = {
        "ossSysHis": ossSysHis,
        "ossWeaHis": ossWeaHis,
        "modelType": "test",
        "modelFineLabel": modelFineLabel,
        "seqLen": seqLen,
        "predLen": predLen,
        "freqTs": freqTs,
        "timeCol": timeCol,
        "targetCol": targetCol,
        "baseChronosPath": baseChronosPath,
        "modelFinetunePath": modelFinetunePath,
    }

    response = requests.post(url, json=payload, timeout=30000,)
    response.raise_for_status()
    result = response.json()
    if result.get("code") != 1:
        raise ValueError(f"模型微调失败：{result.get('msg', '未知错误')}")
    print(result)
    return result


if __name__ == "__main__":

    from model_service import model_predict

    # 直接加载全参微调后的模型并在 NPU 上执行推理（不依赖 8090 服务）
    data, version_tags, model_name = model_predict(
        sys_his=pd.read_csv(ossSysHis),
        wea_his=pd.read_csv(ossWeaHis),
        sys_fut=pd.read_csv(ossSysFut),
        wea_fut=pd.read_csv(ossWeaFut),
        pre_date=preDate,
        seq_len=seqLen,
        pred_len=predLen,
        freq_ts=freqTs,
        time_col=timeCol,
        target_col=targetCol,
        model_version=modelVersion,
        model_path=modelFinetunePath,
        base_model_path=baseChronosPath)
    save_local({
        "code": 1,
        "data": data,
        "modelVersion": version_tags,
        "modelName": model_name,
    })
    print(f"推理完成：{len(data)} 条")
    print(f"模型版本：{version_tags}")
    print(f"结果已保存到：{Path(save_result_root_path) / version_tags}")


